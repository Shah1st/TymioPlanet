"""Saves one run of the robot to a folder, for the report: runs/<date>_<time>/.

    run.csv      one row per control step (columns below)
    route.csv    the planned route, x and y in mm
    frame.png    the camera picture the map was made from
    start.png    the camera picture the route was planned on (the robot is in it)
    view_*.png   the window: at the plan, every VIEW_EVERY_S seconds, on key s, at the end

Lengths are in mm, angles in radians, wheel speeds and proximity readings in Thymio units.
The cam_ columns are empty while the camera does not see the robot.
"""

import csv
import os
import time

import cv2

VIEW_EVERY_S = 5.0
COLUMNS = ["t", "dt", "camera_ok", "cam_x", "cam_y", "cam_theta", "x", "y", "theta",
           "left_speed", "right_speed", "prox0", "prox1", "prox2", "prox3", "prox4",
           "avoidance_state", "waypoint_index"]


class RunLog:
    def __init__(self, parent="runs"):
        self.folder = os.path.join(parent, time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.folder)
        self._file = open(os.path.join(self.folder, "run.csv"), "w", newline="")
        self._rows = csv.writer(self._file)
        self._rows.writerow(COLUMNS)
        self._start = time.monotonic()
        self._next_view = 0.0
        print("this run is saved in", self.folder)

    def step(self, dt, observation, pose, sensors, state, index):
        """One row. pose is the filtered pose; both poses may be None."""
        self._rows.writerow([round(time.monotonic() - self._start, 3), round(dt, 3),
                             int(observation.camera_ok), *_columns(observation.pose),
                             *_columns(pose), sensors["left_speed"], sensors["right_speed"],
                             *sensors["prox_horizontal"][:5], state, index])

    def route(self, path, map_frame, frame):
        with open(os.path.join(self.folder, "route.csv"), "w", newline="") as handle:
            csv.writer(handle).writerows([("x", "y"), *path])
        self.picture("frame.png", map_frame)
        self.picture("start.png", frame)
        self._next_view = 0.0  # and a picture of the window with the route on it

    def view(self, image, name=None):
        """Saves the window under the name, or without a name when VIEW_EVERY_S has passed."""
        t = time.monotonic() - self._start
        if name is None:
            if t < self._next_view:
                return
            self._next_view = t + VIEW_EVERY_S
        self.picture(f"view_{t:05.1f}s{'_' + name if name else ''}.png", image)

    def picture(self, name, image):
        if image is not None:
            cv2.imwrite(os.path.join(self.folder, name), image)

    def close(self):
        self._file.close()


def _columns(pose):
    if pose is None:
        return ["", "", ""]
    return [round(pose.x_mm, 1), round(pose.y_mm, 1), round(pose.theta_rad, 4)]
