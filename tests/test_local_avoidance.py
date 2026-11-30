"""Local avoidance in a small simulation: a robot with five front distance sensors."""

import math

import pytest

from tymioplanet import config, control, local_avoidance

FOLLOW, TURN, WALL = 0, 1, 2  # local_avoidance.state

# Front sensors in the robot frame (x forward, y left, mm) and where they look, left to right
# (course LAB 4, src/local_occupancy.py: sensor_pos_from_center, sensor_angles).
_SENSORS = [(63, 49, 40), (75, 26, 20), (80, 0, 0), (75, -26, -20), (63, -49, -40)]
_RANGE_MM = 110.0
_BODY_HALF_WIDTH_MM = 55.0
_DT = 1 / 30


def _sensor_points(x, y, theta):
    cos, sin = math.cos(theta), math.sin(theta)
    return [(x + sx * cos - sy * sin, y + sx * sin + sy * cos, theta + math.radians(angle))
            for sx, sy, angle in _SENSORS]


def _reading(px, py, angle, discs):
    """Sensor value for the nearest disc along the ray: 4500 touching, 0 out of range."""
    nearest = _RANGE_MM
    dx, dy = math.cos(angle), math.sin(angle)
    for cx, cy, radius in discs:
        along = (cx - px) * dx + (cy - py) * dy
        across_sq = (cx - px) ** 2 + (cy - py) ** 2 - along ** 2
        if along > 0 and across_sq < radius ** 2:
            nearest = min(nearest, max(0.0, along - math.sqrt(radius ** 2 - across_sq)))
    return round(4500 * (1 - nearest / _RANGE_MM))


def _drive(path, discs, targets=(), start=(0.0, 0.0, 0.0), seconds=240):
    """Runs follower + avoidance on a simulated robot. Returns (reached, states seen)."""
    x, y, theta = start
    local_avoidance.reset()
    index, states = 0, set()
    for _ in range(round(seconds / _DT)):
        left, right, index, done = control.follow_path_step((x, y, theta), path, index)
        if done:
            return True, states
        prox = [_reading(*point, discs) for point in _sensor_points(x, y, theta)]
        left, right, index = local_avoidance.step(prox, (x, y, theta), path, index,
                                                  (left, right), _DT, targets)
        states.add(local_avoidance.state)
        v_left, v_right = left / config.THYMIO_UNITS_PER_MM_S, right / config.THYMIO_UNITS_PER_MM_S
        theta += (v_right - v_left) / config.WHEELBASE_MM * _DT
        x += (v_left + v_right) / 2 * math.cos(theta) * _DT
        y += (v_left + v_right) / 2 * math.sin(theta) * _DT
        for cx, cy, radius in discs:  # neither the body nor a sensor touches an obstacle
            assert math.hypot(x - cx, y - cy) > radius + _BODY_HALF_WIDTH_MM
            for px, py, _ in _sensor_points(x, y, theta):
                assert math.hypot(px - cx, py - cy) > radius
    return False, states


def test_without_obstacles_the_follower_is_left_alone():
    reached, states = _drive([(0, 0), (600, 0)], discs=[])
    assert reached and states == {FOLLOW}


@pytest.mark.parametrize("offset", [0, 25, -25, 60, -60])
def test_goes_around_a_balloon_on_the_path_and_reaches_the_goal(offset):
    reached, states = _drive([(0, 0), (700, 0)], discs=[(350, offset, 50)])
    assert reached and WALL in states


def test_goes_around_a_wall_across_the_path():
    wall = [(350, y, 20) for y in range(-100, 101, 20)]
    reached, states = _drive([(0, 0), (800, 0)], discs=wall)
    assert reached and WALL in states


def test_obstacle_on_an_in_between_waypoint_is_passed_on_the_next_segment():
    reached, states = _drive([(0, 0), (400, 0), (400, 500)], discs=[(400, 0, 50)])
    assert reached and WALL in states


def test_two_obstacles_one_after_the_other():
    reached, _ = _drive([(0, 0), (900, 0)], discs=[(300, 10, 45), (600, -10, 45)])
    assert reached


def test_no_avoidance_next_to_a_target():
    # A planet straight ahead reads like an obstacle, but the robot has to drive into it.
    prox, route = [0, 0, 4000, 0, 0, 0, 0], [(0, 0), (400, 0)]
    local_avoidance.reset()
    result = local_avoidance.step(prox, (300, 0, 0), route, 1, (120, 120), _DT,
                                  targets=[(400, 0, 40)])
    assert result == (120, 120, 1) and local_avoidance.state == FOLLOW
    left, right, _ = local_avoidance.step(prox, (300, 0, 0), route, 1, (120, 120), _DT)
    assert local_avoidance.state == TURN and left == -right  # the same reading elsewhere


def test_turns_away_from_the_side_that_reads_stronger():
    route = [(0, 0), (400, 0)]
    for prox, turns_left in [([0, 0, 0, 3000, 0], True), ([0, 3000, 0, 0, 0], False),
                             ([0, 0, 3000, 0, 0], False)]:
        local_avoidance.reset()
        left, right, _ = local_avoidance.step(prox, (100, 0, 0), route, 1, (100, 100), _DT)
        assert (right > left) == turns_left
    local_avoidance.reset()


def test_closest_point_on_path_projects_onto_the_segment():
    distance, progress, point, segment = local_avoidance.closest_point_on_path(
        50, 10, [(0, 0), (100, 0), (100, 100)])
    assert (distance, progress, point, segment) == (10.0, 50.0, (50.0, 0.0), 0)
