"""Records a calibration drive with the camera and fits the wheel odometry to it.

    python -m tymioplanet.record_odometry --source 0       drive, record, fit, compare
    python -m tymioplanet.record_odometry --fit-only       fit again from the saved recording

Put the robot in the middle of the field, facing along the long side, with the four corner
tags and the robot tag in view. The robot stands still for a few seconds, then drives short
moves, each followed by its reverse, so it stays near where it started: straight lines,
turns on the spot and arcs. Press q in the window to stop early.

Files written to the folder (default "calibration"):
    odom.csv     t, ul, ur           measured wheel speeds, Thymio units
    cam.csv      t, x, y, theta      camera pose, mm and radians
    compare.csv  camera pose against odometry at every camera frame, before and after the fit
    calib.json   the fitted values

The fit itself is calibrate_odometry.py; this file makes its two input files and reports
the result in terms of config.py.
"""

import argparse
import csv
import json
import math
import os
import time

import cv2
import numpy as np

from . import calibrate_odometry, camera, config, control, visualize
from .vision import VisionSystem

STILL_S = 3.0  # standing still at the start, to measure the noise of the camera pose
PAUSE_S = 0.5  # standing still between two moves, so the wheels do not slip
EDGE_MARGIN_MM = 60.0  # the drive stops when the robot gets this close to the field border
# One cycle of moves: (seconds, left, right) in Thymio units. Every move is followed by its
# reverse. The speeds are those of the path follower (about 250) and slower ones.
CYCLE = [(2.0, 250, 250), (2.0, -250, -250),
         (2.0, 150, -150), (2.0, -150, 150),
         (3.0, 150, 150), (3.0, -150, -150),
         (3.0, 220, 120), (3.0, -220, -120),
         (3.0, 120, 220), (3.0, -120, -220),
         (2.0, 100, -100), (2.0, -100, 100)]


def schedule(cycles):
    """[(end time, left, right), ...] for the whole drive."""
    steps, t = [(STILL_S, 0, 0)], STILL_S
    for seconds, left, right in CYCLE * cycles:
        steps += [(t + seconds, left, right), (t + seconds + PAUSE_S, 0, 0)]
        t += seconds + PAUSE_S
    return steps


def record(source, vision_system, robot, steps, show=True):
    """Drives the steps and returns (odom rows, camera rows, why it ended)."""
    odom, cam = [], []
    start = None
    while True:
        frame = source.read()
        observation = vision_system.update(frame)
        sensors = robot.read_sensors()
        now = time.monotonic()
        pose = observation.pose
        if start is None:
            if pose is None:  # the clock starts at the first frame that shows the robot
                if _quit_pressed(frame, vision_system, observation, "waiting for the robot tag", show):
                    return odom, cam, "stopped before the start"
                continue
            start = now
        t = now - start
        odom.append((t, sensors["left_speed"], sensors["right_speed"]))
        if pose is not None:
            cam.append((t, pose.x_mm, pose.y_mm, pose.theta_rad))
            if not _inside(pose):
                return odom, cam, "stopped: the robot got too close to the border of the field"
        step = next((step for step in steps if t < step[0]), None)
        if step is None:
            return odom, cam, "finished"
        robot.set_motors(step[1], step[2])
        note = f"calibration drive: {t:.0f} / {steps[-1][0]:.0f} s"
        if _quit_pressed(frame, vision_system, observation, note, show):
            return odom, cam, "stopped with q"


def _inside(pose):
    return (EDGE_MARGIN_MM < pose.x_mm < config.FIELD_WIDTH_MM - EDGE_MARGIN_MM
            and EDGE_MARGIN_MM < pose.y_mm < config.FIELD_HEIGHT_MM - EDGE_MARGIN_MM)


def _quit_pressed(frame, vision_system, observation, note, show):
    if not show or frame is None:
        return False
    cv2.imshow("TymioPlanet calibration",
               visualize.render_view(frame, vision_system, observation, None, note))
    return cv2.waitKey(1) & 0xFF == ord("q")


def save_csv(path, header, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def dead_reckoning(odom, start_pose, start_time, times, kl, kr, wheelbase_mm):
    """Odometry alone from the start pose: the pose (x, y, theta) at each of the times."""
    t, dt = odom["t"], np.diff(odom["t"])
    v_left, v_right = kl * odom["ul"][:-1], kr * odom["ur"][:-1]
    turn = (v_right - v_left) / wheelbase_mm * dt
    theta = np.concatenate(([0.0], np.cumsum(turn)))
    middle = theta[:-1] + turn / 2
    forward = (v_left + v_right) / 2 * dt
    x = np.concatenate(([0.0], np.cumsum(forward * np.cos(middle))))
    y = np.concatenate(([0.0], np.cumsum(forward * np.sin(middle))))
    # So far in the frame of the first odometry sample; move it onto the start pose.
    x0, y0, theta0 = (np.interp(start_time, t, values) for values in (x, y, theta))
    turn_by = start_pose[2] - theta0
    cos, sin = math.cos(turn_by), math.sin(turn_by)
    xs, ys, thetas = (np.interp(times, t, values) for values in (x, y, theta))
    return np.column_stack([start_pose[0] + cos * (xs - x0) - sin * (ys - y0),
                            start_pose[1] + sin * (xs - x0) + cos * (ys - y0),
                            thetas + turn_by])


def compare(odom, cam, before, after, path):
    """Writes compare.csv and prints how far odometry alone ends up from the camera."""
    start_pose = (cam["x"][0], cam["y"][0], cam["th"][0])
    rows = [cam["t"], cam["x"], cam["y"], cam["th"]]
    header = ["t", "cam_x", "cam_y", "cam_theta"]
    print("\nOdometry alone from the first camera pose, against the camera:")
    for name, (kl, kr, wheelbase) in (("before", before), ("after", after)):
        pose = dead_reckoning(odom, start_pose, cam["t"][0], cam["t"], kl, kr, wheelbase)
        distance = np.hypot(pose[:, 0] - cam["x"], pose[:, 1] - cam["y"])
        heading = np.degrees(calibrate_odometry.wrap(pose[:, 2] - cam["th"]))
        rows += [pose[:, 0], pose[:, 1], pose[:, 2], distance, heading]
        header += [f"odom_{name}_{column}" for column in ("x", "y", "theta")]
        header += [f"diff_{name}_mm", f"diff_{name}_deg"]
        print(f"  {name + ' the fit:':15s} mean {distance.mean():6.1f} mm, largest {distance.max():6.1f} mm, "
              f"at the end {distance[-1]:6.1f} mm and {heading[-1]:+6.1f} deg")
    save_csv(path, header, np.column_stack(rows).round(4))
    print(f"  ({cam['t'][-1] - cam['t'][0]:.0f} s of driving; every camera frame is in {path})")


def camera_noise(cam):
    """Standard deviation of the camera pose while the robot stood still, or None."""
    still = cam["t"] < STILL_S - 0.5
    if still.sum() < 10:
        return None
    theta = np.unwrap(cam["th"][still])
    return float(np.std(cam["x"][still])), float(np.std(cam["y"][still])), float(np.std(theta))


def fit_and_report(folder):
    odom = calibrate_odometry.load_csv(os.path.join(folder, "odom.csv"), ["t", "ul", "ur"])
    loaded = calibrate_odometry.load_csv(os.path.join(folder, "cam.csv"), ["t", "x", "y", "theta"])
    cam = {"t": loaded["t"], "x": loaded["x"], "y": loaded["y"], "th": loaded["theta"]}
    print(f"\n{len(odom['t'])} wheel-speed samples, {len(cam['t'])} camera poses")

    windows = calibrate_odometry.build_windows(odom, cam)
    if len(windows) < 20:
        print(f"only {len(windows)} usable windows of 1 s: the recording is too short, or the "
              "robot tag was lost too often")
        return
    per_unit = 1.0 / config.THYMIO_UNITS_PER_MM_S
    before = (per_unit, per_unit, config.WHEELBASE_MM)  # what config.py says now
    print("\nFit (\"before\" is config.py as it is now):")
    after, errors, r0, r, sigma, inliers = calibrate_odometry.fit(windows, x0=before)
    poor = calibrate_odometry.report(after, errors, r0, r, sigma, len(windows), inliers)
    compare(odom, cam, before, after, os.path.join(folder, "compare.csv"))

    kl, kr, wheelbase = (float(value) for value in after)
    units_per_mm_s = 2.0 / (kl + kr)
    with open(os.path.join(folder, "calib.json"), "w") as handle:
        json.dump({"kl": kl, "kr": kr, "wheelbase_mm": wheelbase,
                   "units_per_mm_s": units_per_mm_s, "se": [float(e) for e in errors]},
                  handle, indent=2)

    print("\nTo put in tymioplanet/config.py:")
    print(f"    WHEELBASE_MM = {wheelbase:.1f}            (now {config.WHEELBASE_MM})")
    print(f"    THYMIO_UNITS_PER_MM_S = {units_per_mm_s:.2f}    (now {config.THYMIO_UNITS_PER_MM_S})")
    noise = camera_noise(cam)
    if noise is not None:
        print(f"    camera pose noise standing still: ({noise[0]:.1f} mm, {noise[1]:.1f} mm, "
              f"{noise[2]:.4f} rad). Do not put values this small\n"
              "    in CAMERA_POSE_STD: a moving robot is seen late and blurred, and                      the filter "
              "then rejects\n    the camera. Keep at least (3.0, 3.0, 0.02).")
    difference = 100 * (kl - kr) / ((kl + kr) / 2)
    print(f"\nLeft wheel against right wheel: {difference:+.1f} %. config.py has one value for both "
          "wheels;\nabove about 2 % the robot drifts sideways on odometry alone.")
    if poor:
        print("The fit gave a warning (above): do not copy these values, record again.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="0", help="camera index, as for tymioplanet.main")
    parser.add_argument("--folder", default="calibration", help="where the files are written")
    parser.add_argument("--cycles", type=int, default=3, help="how many times the moves are driven")
    parser.add_argument("--fit-only", action="store_true", help="no drive: use the saved recording")
    args = parser.parse_args()

    os.makedirs(args.folder, exist_ok=True)
    if not args.fit_only:
        source = camera.open_source(args.source)
        robot = control.Thymio()
        try:
            robot.connect()
            odom_rows, cam_rows, ending = record(source, VisionSystem(), robot, schedule(args.cycles))
        finally:
            robot.close()  # also stops the wheels
            source.release()
            cv2.destroyAllWindows()
        print(ending)
        save_csv(os.path.join(args.folder, "odom.csv"), ["t", "ul", "ur"], odom_rows)
        save_csv(os.path.join(args.folder, "cam.csv"), ["t", "x", "y", "theta"], cam_rows)
    fit_and_report(args.folder)
