"""Local avoidance in a small simulation: a robot with five front distance sensors."""

import pytest

from tymioplanet import control, local_avoidance
from tymioplanet.simulation import SimRobot

FOLLOW, TURN, WALL = 0, 1, 2  # local_avoidance.state
_DT = 1 / 30


def _drive(path, discs, seconds=240):
    """Runs follower + avoidance on the simulated robot. Returns (reached, states seen)."""
    robot = SimRobot(0.0, 0.0, 0.0, discs)
    local_avoidance.reset()
    index, states = 0, set()
    for _ in range(round(seconds / _DT)):
        left, right, index, done = control.follow_path_step(robot.pose, path, index)
        if done:
            return True, states
        prox = robot.read_sensors()["prox_horizontal"]
        left, right, index = local_avoidance.step(prox, robot.pose, path, index,
                                                  (left, right), _DT)
        states.add(local_avoidance.state)
        robot.set_motors(left, right)
        robot.advance(_DT)
        assert robot.clearance() > 0  # neither the body nor a sensor touches an obstacle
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


def test_a_mapped_obstacle_is_ignored_on_the_route_but_not_while_going_round_something():
    prox, route, asteroid = [0, 0, 0, 0, 3000, 0, 0], [(0, 0), (400, 0)], [(180, -90, 40)]
    local_avoidance.reset()
    local_avoidance.step(prox, (100, 0, 0), route, 1, (120, 120), _DT, mapped=asteroid)
    assert local_avoidance.state == FOLLOW  # the right sensor looks at the mapped asteroid
    local_avoidance.step(prox, (100, 0, 0), route, 1, (120, 120), _DT)
    assert local_avoidance.state == TURN  # the same reading with nothing on the map there
    local_avoidance.step([0] * 7, (100, 0, 0), route, 1, (120, 120), _DT, mapped=asteroid)
    assert local_avoidance.state == WALL
    local_avoidance.step(prox, (100, 0, 0), route, 1, (120, 120), _DT, mapped=asteroid)
    assert local_avoidance.prox_horizontal[4] == 3000  # off the route: it counts again
    local_avoidance.reset()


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
