# Modified for GenFusion360. See licenses/.
"""Cube face cutting + yaw augmentation utilities for equirectangular panoramas.

Conventions match the model's OpenCV camera frame:
    x = right, y = down, z = forward.

Equirectangular layout matches the project's depth processing code:
    iy = 0       -> top (yaw = -pi/2)
    iy = H - 1   -> bottom (yaw = +pi/2, looking down)
    ix = 0       -> left wrap (pitch = -pi)
    ix = W / 2   -> image center (pitch = 0, +Z forward)
    ix = W - 1   -> right wrap (pitch ~= +pi)

Spherical -> Cartesian (pano camera frame):
    x = dist * cos(yaw) * sin(pitch)   # +X right
    y = dist * sin(yaw)                # +Y down
    z = dist * cos(yaw) * cos(pitch)   # +Z forward
"""

from __future__ import annotations

import math

import numpy as np

CUBE_FACE_NAMES = ("front", "right", "back", "left", "up", "down")


def _rotation_from_forward_up(forward: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Build a 3x3 camera->pano rotation given forward and up vectors in pano frame.

    Output convention: columns are [x_right, y_down, z_forward] of the face
    camera, expressed in the pano frame. So R @ v_face_cam = v_pano_cam.
    """
    forward = forward / np.linalg.norm(forward)
    up = up / np.linalg.norm(up)
    y_down = -up
    x_right = np.cross(y_down, forward)
    x_right /= np.linalg.norm(x_right)
    y_down = np.cross(forward, x_right)
    y_down /= np.linalg.norm(y_down)
    return np.stack([x_right, y_down, forward], axis=1).astype(np.float64)


def cube_face_local_rotations() -> dict[str, np.ndarray]:
    """Return the 6 cube face local rotations (face camera frame -> pano frame).

    Each rotation is a 3x3 matrix such that ``R_face_local @ ray_face_cam``
    gives the ray in the pano camera frame.
    """
    return {
        "front": _rotation_from_forward_up(np.array([0, 0, 1]), np.array([0, -1, 0])),
        "right": _rotation_from_forward_up(np.array([1, 0, 0]), np.array([0, -1, 0])),
        "back": _rotation_from_forward_up(np.array([0, 0, -1]), np.array([0, -1, 0])),
        "left": _rotation_from_forward_up(np.array([-1, 0, 0]), np.array([0, -1, 0])),
        "up": _rotation_from_forward_up(np.array([0, -1, 0]), np.array([0, 0, -1])),
        "down": _rotation_from_forward_up(np.array([0, 1, 0]), np.array([0, 0, 1])),
    }


def face_intrinsics(face_size: int, fov_deg: float = 90.0) -> np.ndarray:
    """K matrix for a single cube face. Default FOV=90deg => fx = fy = face_size/2."""
    fx = fy = face_size / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    cx = cy = face_size / 2.0
    K = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return K
