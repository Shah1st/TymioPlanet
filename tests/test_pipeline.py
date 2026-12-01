"""The parts together: camera frame -> map and pose -> route -> path follower."""

import math

from tymioplanet import config, control, grid, local_avoidance, main, planning, synthetic
from tymioplanet.datatypes import FREE, Pose
from tymioplanet.simulation import SimRobot
from tymioplanet.vision import VisionSystem


def _observe():
    return VisionSystem().update(synthetic.render(synthetic.demo_scene()))


def test_route_visits_every_planet_and_ends_on_earth():
    observation = _observe()
    world_map = observation.world_map
    route = planning.plan_route(world_map, observation.pose)

    for planet in world_map.waypoints:
        assert min(math.hypot(x - planet.x_mm, y - planet.y_mm) for x, y in route) < 20
    # Earth sits closer to the border than the robot may go: the route ends next to it.
    end_x, end_y = route[-1]
    assert math.hypot(end_x - world_map.home.x_mm, end_y - world_map.home.y_mm) < 60
    for x, y in route:
        assert world_map.grid[grid.world_to_cell(x, y)] == FREE


def test_follower_drives_the_route_without_touching_an_obstacle():
    observation = _observe()
    world_map = observation.world_map
    route = planning.plan_route(world_map, observation.pose)

    pose = observation.pose
    robot = SimRobot(pose.x_mm, pose.y_mm, pose.theta_rad)
    index, done = 0, False
    for _ in range(3000):
        left, right, index, done = control.follow_path_step(robot.pose, route, index)
        if done:
            break
        robot.set_motors(left, right)
        robot.advance(0.1)
        for blob in world_map.obstacles:  # the body (80 mm) never reaches an obstacle
            assert (math.hypot(robot.x - blob.x_mm, robot.y - blob.y_mm)
                    > blob.radius_mm + config.ROBOT_RADIUS_MM)
    assert done


_CLEAR = [0, 0, 0, 0, 0, 0, 0]  # proximity sensors seeing nothing


def test_drive_step_heads_for_the_waypoint_and_stands_still_without_pose_or_route():
    local_avoidance.reset()
    robot = SimRobot(0, 0, 0)
    route = [(0.0, 0.0), (500.0, 0.0)]
    assert main.drive(robot, Pose(0, 0, 0), route, 0, _CLEAR, 0.03) == 1
    assert robot.left > 0 and robot.left == robot.right  # straight ahead
    main.drive(robot, None, route, 1, _CLEAR, 0.03)
    assert (robot.left, robot.right) == (0, 0)
    robot.set_motors(50, 50)
    main.drive(robot, Pose(0, 0, 0), [], 0, _CLEAR, 0.03)
    assert (robot.left, robot.right) == (0, 0)
    robot.set_motors(50, 50)
    main.drive(robot, Pose(500, 0, 0), route, 1, _CLEAR, 0.03)  # on the last waypoint
    assert (robot.left, robot.right) == (0, 0)


def test_drive_step_turns_away_when_a_sensor_sees_an_obstacle():
    local_avoidance.reset()
    robot = SimRobot(0, 0, 0)
    route = [(0.0, 0.0), (500.0, 0.0)]
    main.drive(robot, Pose(100, 0, 0), route, 1, [0, 0, 4000, 0, 0, 0, 0], 0.03)
    assert robot.left == -robot.right != 0  # obstacle ahead: turning on the spot
    assert local_avoidance.state == 1
    local_avoidance.reset()
