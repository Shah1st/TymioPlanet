"""A simulated Thymio, to try the control code without the robot.

It answers the same two calls as control.Thymio (read_sensors, set_motors), so the code that
drives the real robot drives this one unchanged. Obstacles are discs (x_mm, y_mm, radius_mm).
"""

import math

import numpy as np

from . import config

# Reading of a proximity sensor for an object at 0, 1, ... 20 cm: the table of the course
# (course LAB 4, src/local_occupancy.py: sensor_distances, sensor_measurements).
SENSOR_READINGS = [5120, 4996, 4964, 4935, 4554, 4018, 3624, 3292, 2987, 2800, 2580, 2307, 2039,
                   1575, 1127, 833, 512, 358, 157, 52, 0]
SENSOR_RANGE_MM = 200.0
BODY_HALF_WIDTH_MM = 55.0


class SimRobot:
    def __init__(self, x_mm, y_mm, theta_rad, discs=(), wheel_error=(1.0, 1.0)):
        """wheel_error: the wheels really turn this much faster than the robot reports, so
        that odometry drifts as on a real robot."""
        self.x, self.y, self.theta = x_mm, y_mm, theta_rad
        self.discs = list(discs)
        self.wheel_error = wheel_error
        self.left = self.right = 0  # motor targets, Thymio units

    @property
    def pose(self):
        return self.x, self.y, self.theta

    def set_motors(self, left, right):
        self.left, self.right = left, right

    def read_sensors(self):
        prox = [self._reading(*point) for point in self._sensor_points()]
        return {"prox_horizontal": prox + [0, 0],  # the two rear sensors see nothing
                "left_speed": self.left, "right_speed": self.right}

    def advance(self, dt):
        """Moves the robot for dt seconds at its motor targets."""
        v_left = self.left / config.THYMIO_UNITS_PER_MM_S * self.wheel_error[0]
        v_right = self.right / config.THYMIO_UNITS_PER_MM_S * self.wheel_error[1]
        self.theta += (v_right - v_left) / config.WHEELBASE_MM * dt
        self.x += (v_left + v_right) / 2 * math.cos(self.theta) * dt
        self.y += (v_left + v_right) / 2 * math.sin(self.theta) * dt

    def clearance(self):
        """Smallest gap (mm) between the robot and a disc; negative means a collision."""
        gaps = [math.inf]
        for cx, cy, radius in self.discs:
            gaps.append(math.hypot(self.x - cx, self.y - cy) - radius - BODY_HALF_WIDTH_MM)
            gaps += [math.hypot(px - cx, py - cy) - radius for px, py, _ in self._sensor_points()]
        return min(gaps)

    def _sensor_points(self):
        cos, sin = math.cos(self.theta), math.sin(self.theta)
        return [(self.x + sx * cos - sy * sin, self.y + sx * sin + sy * cos,
                 self.theta + math.radians(angle)) for sx, sy, angle in config.PROX_SENSORS]

    def _reading(self, px, py, angle):
        """The measured sensor curve at the distance of the nearest disc along the ray."""
        nearest = SENSOR_RANGE_MM
        dx, dy = math.cos(angle), math.sin(angle)
        for cx, cy, radius in self.discs:
            along = (cx - px) * dx + (cy - py) * dy
            across_sq = (cx - px) ** 2 + (cy - py) ** 2 - along ** 2
            if along > 0 and across_sq < radius ** 2:
                nearest = min(nearest, max(0.0, along - math.sqrt(radius ** 2 - across_sq)))
        return round(float(np.interp(nearest / 10.0, range(21), SENSOR_READINGS)))
