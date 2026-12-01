"""Runs the whole project: vision, pose filter, route planning and driving the route.

    python -m tymioplanet.main --source synthetic     no hardware needed
    python -m tymioplanet.main --source 0             webcam number 0, robot not moved
    python -m tymioplanet.main --source 0 --robot     the same, and the Thymio drives the route

The map is made once, from the first frame showing the four corner tags.
Keys in the window: q quit, m retake the map.
Synthetic source only: h cover / uncover the camera.
"""

import argparse
import time

import cv2

from . import camera, control, filtering, local_avoidance, planning, visualize
from .vision import VisionSystem

_WINDOW = "TymioPlanet"
_STATES = ["follow", "turn", "wall", "wait", "blocked"]  # local_avoidance.state


def run(source="synthetic", robot=False, frames=0):
    """The main loop, until q is pressed (or for a number of frames).

    source: 'synthetic', a camera index such as '0', or a picture / video path.
    robot: connect to the Thymio and drive the route.
    """
    if robot and source == "synthetic":
        raise ValueError("the robot needs a real camera: the synthetic robot never moves")
    source = camera.open_source(source)
    vision_system = VisionSystem()
    pose_filter = filtering.PoseFilter()
    local_avoidance.reset()
    # A webcam already paces the loop (read waits for the next frame); the others need a pause.
    key_wait_ms = 1 if isinstance(source, camera.LiveCamera) else 30
    thymio = None
    path = None
    index = 0
    count = 0
    last_time = time.monotonic()
    try:
        if robot:
            thymio = control.Thymio()
            thymio.connect()
        while not frames or count < frames:
            frame = source.read()
            observation = vision_system.update(frame)

            now = time.monotonic()
            dt, last_time = now - last_time, now
            if thymio is not None:  # odometry: the only pose source while the camera is covered
                sensors = thymio.read_sensors()
                pose_filter.predict(sensors["left_speed"], sensors["right_speed"], dt)
            pose = pose_filter.update(observation.pose)
            if path is None and observation.world_map is not None and pose is not None:
                path = plan(observation.world_map, pose)
                index = 0
            note = ""
            if thymio is not None:
                index = drive(thymio, pose, path, index, sensors["prox_horizontal"], dt,
                              targets(observation.world_map), obstacles(observation.world_map))
                note = f"avoidance: {_STATES[local_avoidance.state]}"

            count += 1
            if frame is None:
                continue
            cv2.imshow(_WINDOW, visualize.render_view(frame, vision_system, observation, path, note))
            key = cv2.waitKey(key_wait_ms) & 0xFF
            if key == ord("q"):
                break
            if key == ord("m") and vision_system.snap(frame) is not None:
                path = None  # new map: plan again
            if key == ord("h") and isinstance(source, camera.SyntheticCamera):
                source.covered = not source.covered
    finally:
        if thymio is not None:
            thymio.close()  # also stops the wheels
        source.release()
        cv2.destroyAllWindows()


def drive(robot, pose, path, index, prox, dt, targets=(), mapped=()):
    """One control step. Returns the new waypoint index.

    The path follower gives the wheel speeds towards the current waypoint; local avoidance
    overrides them while the proximity sensors (prox) see something that is not on the map
    (targets: planets and Earth, mapped: obstacles). The robot stands still while there is
    no pose or no route, and at the end of the route.
    """
    if pose is None or not path:
        robot.set_motors(0, 0)
        return index
    pose = (pose.x_mm, pose.y_mm, pose.theta_rad)
    left, right, index, done = control.follow_path_step(pose, path, index)
    if not done:
        left, right, index = local_avoidance.step(prox, pose, path, index, (left, right), dt,
                                                  targets, mapped)
    robot.set_motors(left, right)  # both 0 once the last waypoint is reached
    return index


def targets(world_map):
    """The objects the robot must drive into: [(x_mm, y_mm, radius_mm), ...]."""
    if world_map is None:
        return []
    blobs = world_map.waypoints + ([world_map.home] if world_map.home else [])
    return [(blob.x_mm, blob.y_mm, blob.radius_mm) for blob in blobs]


def obstacles(world_map):
    """The obstacles of the map, as discs: [(x_mm, y_mm, radius_mm), ...]."""
    if world_map is None:
        return []
    return [(blob.x_mm, blob.y_mm, blob.radius_mm) for blob in world_map.obstacles]


def plan(world_map, pose):
    """The route, or an empty list (so it is not tried again every frame) when there is none."""
    try:
        return planning.plan_route(world_map, pose)
    except RuntimeError as error:
        print("no route:", error)
        return []


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="synthetic",
                        help="'synthetic', a camera index, or a picture / video path")
    parser.add_argument("--robot", action="store_true",
                        help="connect to the Thymio and drive the route (needs a real camera)")
    parser.add_argument("--frames", type=int, default=0, help="stop after this many frames")
    args = parser.parse_args()
    run(args.source, args.robot, args.frames)
