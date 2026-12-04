"""Renders camera frames of a made-up scene, so the vision code can be tested without hardware.

The scene is drawn flat in world coordinates, then projected into a camera image through a
homography, which is exactly what a real camera does to a flat floor.
"""

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config
from .datatypes import Pose

# BGR colours
RED = (40, 40, 220)
GREEN = (60, 180, 60)
BLUE = (220, 90, 30)
BLACK = (30, 30, 30)
FLOOR_WHITE = (245, 245, 245)
TABLE_GREY = (70, 70, 70)
ROBOT_BODY = (232, 232, 232)

_DRAW_SCALE = 2.0  # pixels per mm of the flat drawing, finer than the camera sees
TAG_SIDE_MM = 60.0
ROBOT_SIDE_MM = 110.0
_BORDER_MM = 100.0  # white floor drawn around the field, where the corner tags sit


@dataclass(frozen=True)
class Shape:
    kind: str  # "circle" or "square"
    x_mm: float
    y_mm: float
    size_mm: float  # radius of a circle, side of a square
    color: tuple


@dataclass
class Scene:
    shapes: list[Shape] = field(default_factory=list)
    robot: Pose | None = None
    width_mm: float = config.FIELD_WIDTH_MM
    height_mm: float = config.FIELD_HEIGHT_MM


def default_field_corners(image_size=(1280, 720)):
    """Image corners of the field for a camera that is almost, but not exactly, overhead.

    Order: world (0, 0), (W, 0), (W, H), (0, H).
    """
    w, h = image_size
    return np.array(
        [[0.12 * w, 0.86 * h], [0.89 * w, 0.84 * h], [0.87 * w, 0.13 * h], [0.14 * w, 0.15 * h]],
        dtype=np.float32,
    )


def demo_scene():
    """Earth, three planets, two asteroids with a gap too narrow for the robot, a black box.

    Laid out for an A1 field (841 x 594 mm), which leaves little room: the robot centre has
    to stay about 10 cm away from every obstacle and from the border.
    """
    shapes = [
        Shape("circle", 100, 110, 40, BLUE),
        Shape("circle", 720, 130, 40, GREEN),
        Shape("circle", 700, 450, 40, GREEN),
        Shape("circle", 300, 440, 40, GREEN),
        Shape("circle", 420, 120, 40, RED),
        Shape("circle", 420, 250, 40, RED),  # 50 mm gap to the one below: a trap
        Shape("square", 110, 480, 60, BLACK),
    ]
    return Scene(shapes=shapes, robot=Pose(250, 140, math.radians(20)))


def render(scene, image_size=(1280, 720), field_corners=None, noise_std=0.0, seed=0,
           corner_tags=config.CORNER_TAG_IDS):
    """Returns the BGR camera frame of the scene.

    field_corners: image position of the field's corners. corner_tags: ids of the tags drawn
    at world (0,0), (W,0), (W,H), (0,H); None in place of an id leaves that tag out.
    """
    if field_corners is None:
        field_corners = default_field_corners(image_size)
    flat = _draw_flat(scene, corner_tags, _seen_position(scene, image_size, field_corners))
    # flat-drawing position of world (0,0), (W,0), (W,H), (0,H); the drawing has y pointing down
    flat_corners = np.array([_to_flat(scene, x, y) for x, y in _world_corners(scene)],
                            dtype=np.float32)
    to_image = cv2.getPerspectiveTransform(flat_corners, np.asarray(field_corners, np.float32))
    frame = cv2.warpPerspective(
        flat, to_image, image_size, flags=cv2.INTER_AREA,
        borderMode=cv2.BORDER_CONSTANT, borderValue=TABLE_GREY,
    )
    if noise_std > 0:
        noise = np.random.default_rng(seed).normal(0.0, noise_std, frame.shape)
        frame = np.clip(frame.astype(np.float64) + noise, 0, 255).astype(np.uint8)
    return frame


def _world_corners(scene):
    return [(0, 0), (scene.width_mm, 0), (scene.width_mm, scene.height_mm), (0, scene.height_mm)]


def _to_flat(scene, x_mm, y_mm):
    return (x_mm + _BORDER_MM) * _DRAW_SCALE, (scene.height_mm + _BORDER_MM - y_mm) * _DRAW_SCALE


def _seen_position(scene, image_size, field_corners):
    """Where the camera sees the robot tag on the floor plane, or None without a robot.

    The tag is above the floor, so a camera at CAMERA_HEIGHT_MM sees it further from the
    point under the camera than the robot is. This is the shift that markers.pose_from_tag
    removes again; without a camera height in the config there is none.
    """
    if scene.robot is None:
        return None
    position = np.array([scene.robot.x_mm, scene.robot.y_mm])
    if not config.CAMERA_HEIGHT_MM:
        return position
    to_world = cv2.getPerspectiveTransform(np.asarray(field_corners, np.float32),
                                           np.array(_world_corners(scene), np.float32))
    centre = np.array([[[image_size[0] / 2, image_size[1] / 2]]], dtype=np.float64)
    below_camera = cv2.perspectiveTransform(centre, to_world)[0, 0]
    stretch = config.CAMERA_HEIGHT_MM / (config.CAMERA_HEIGHT_MM - config.TAG_HEIGHT_MM)
    return below_camera + (position - below_camera) * stretch


def _draw_flat(scene, corner_tags, robot_seen_at):
    size = (round((scene.width_mm + 2 * _BORDER_MM) * _DRAW_SCALE),
            round((scene.height_mm + 2 * _BORDER_MM) * _DRAW_SCALE))
    flat = np.full((size[1], size[0], 3), FLOOR_WHITE, dtype=np.uint8)
    _draw_corner_tags(flat, scene, corner_tags)
    for shape in scene.shapes:
        u, v = _to_flat(scene, shape.x_mm, shape.y_mm)
        if shape.kind == "circle":
            cv2.circle(flat, (round(u), round(v)), round(shape.size_mm * _DRAW_SCALE),
                       shape.color, -1, cv2.LINE_AA)
        else:
            half = shape.size_mm * _DRAW_SCALE / 2
            cv2.rectangle(flat, (round(u - half), round(v - half)),
                          (round(u + half), round(v + half)), shape.color, -1)
    if scene.robot is not None:
        _draw_robot(flat, scene, robot_seen_at)
    return flat


def _tag_image(tag_id, side_px):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config.ARUCO_DICTIONARY))
    return cv2.cvtColor(cv2.aruco.generateImageMarker(dictionary, tag_id, side_px),
                        cv2.COLOR_GRAY2BGR)


def _draw_corner_tags(flat, scene, corner_tags):
    """Each tag lies outside the field, one of its corners on the field corner."""
    side = round(TAG_SIDE_MM * _DRAW_SCALE)
    outward = [(-1, -1), (1, -1), (1, 1), (-1, 1)]  # world direction away from the field
    for tag_id, (x, y), (dx, dy) in zip(corner_tags, _world_corners(scene), outward):
        if tag_id is None:
            continue
        u, v = _to_flat(scene, x + dx * TAG_SIDE_MM / 2, y + dy * TAG_SIDE_MM / 2)
        left, top = round(u - side / 2), round(v - side / 2)
        flat[top:top + side, left:left + side] = _tag_image(tag_id, side)


def _draw_robot(flat, scene, seen_at):
    """A light square body with the ArUco tag on top, tag's top edge towards the front."""
    pose = scene.robot
    u, v = _to_flat(scene, seen_at[0], seen_at[1])
    # The tag image has its top edge up, which is heading 90 degrees; rotate by the difference.
    angle_deg = math.degrees(pose.theta_rad) - 90.0

    def paste(patch):
        side = patch.shape[0]
        matrix = cv2.getRotationMatrix2D((side / 2, side / 2), angle_deg, 1.0)
        matrix[:, 2] += (u - side / 2, v - side / 2)
        size = (flat.shape[1], flat.shape[0])
        layer = cv2.warpAffine(patch, matrix, size, flags=cv2.INTER_LINEAR)
        mask = cv2.warpAffine(np.full(patch.shape[:2], 255, np.uint8), matrix, size)
        flat[mask > 127] = layer[mask > 127]

    body_px = round(ROBOT_SIDE_MM * _DRAW_SCALE)
    paste(np.full((body_px, body_px, 3), ROBOT_BODY, dtype=np.uint8))

    tag_px = round(TAG_SIDE_MM * _DRAW_SCALE)
    border = tag_px // 6  # white quiet zone the detector needs around the black frame
    paste(cv2.copyMakeBorder(_tag_image(config.ROBOT_TAG_ID, tag_px), border, border, border,
                             border, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
