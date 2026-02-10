# Copyright (c) 2024, Industrial Crane Control Project
# SPDX-License-Identifier: MIT

"""Utility functions for crane control."""

import numpy as np
from typing import Tuple


def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """
    Convert quaternion to rotation matrix.

    Args:
        q: Quaternion as [w, x, y, z] (scalar-first convention)

    Returns:
        3x3 rotation matrix
    """
    w, x, y, z = q

    # Normalize quaternion
    norm = np.sqrt(w*w + x*x + y*y + z*z)
    if norm < 1e-10:
        return np.eye(3)
    w, x, y, z = w/norm, x/norm, y/norm, z/norm

    # Build rotation matrix
    R = np.array([
        [1 - 2*y*y - 2*z*z,     2*x*y - 2*z*w,     2*x*z + 2*y*w],
        [    2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z,     2*y*z - 2*x*w],
        [    2*x*z - 2*y*w,     2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y],
    ])

    return R


def compute_swing_angle(orientation: np.ndarray, axis: str = "x") -> float:
    """
    Compute the swing angle of a cable from its orientation quaternion.

    When the cable is vertical (hanging straight down), its local -Z axis
    points in the world -Z direction. The swing angle is the deviation
    from this vertical orientation projected onto a specific plane.

    Args:
        orientation: Quaternion as [w, x, y, z] (scalar-first)
        axis: Projection axis - "x" for XZ plane, "y" for YZ plane

    Returns:
        Swing angle in radians (positive = tilted in +X or +Y direction)
    """
    # Get rotation matrix
    R = quaternion_to_rotation_matrix(orientation)

    # Local -Z axis in world frame
    # The cable's down direction is its local -Z axis
    local_down = np.array([0, 0, -1])
    world_down = R @ local_down

    # Project onto the specified plane and compute angle
    if axis == "x":
        # Project onto XZ plane: angle from -Z towards +X
        angle = np.arctan2(world_down[0], -world_down[2])
    elif axis == "y":
        # Project onto YZ plane: angle from -Z towards +Y
        angle = np.arctan2(world_down[1], -world_down[2])
    else:
        raise ValueError(f"Unknown axis: {axis}")

    return angle


def quaternion_to_swing_angles(orientation: np.ndarray) -> Tuple[float, float]:
    """
    Compute swing angles in both X and Y directions from orientation.

    Args:
        orientation: Quaternion as [w, x, y, z] (scalar-first)

    Returns:
        Tuple of (swing_x, swing_y) in radians
    """
    swing_x = compute_swing_angle(orientation, "x")
    swing_y = compute_swing_angle(orientation, "y")
    return swing_x, swing_y


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp a value to a range."""
    return max(min_val, min(max_val, value))


def normalize_angle(angle: float) -> float:
    """Normalize angle to [-pi, pi] range."""
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle < -np.pi:
        angle += 2 * np.pi
    return angle


def degrees_to_radians(degrees: float) -> float:
    """Convert degrees to radians."""
    return degrees * np.pi / 180.0


def radians_to_degrees(radians: float) -> float:
    """Convert radians to degrees."""
    return radians * 180.0 / np.pi
