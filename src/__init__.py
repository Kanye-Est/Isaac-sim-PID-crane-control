# Copyright (c) 2024, Industrial Crane Control Project
# SPDX-License-Identifier: MIT

"""
Industrial Crane PID Control and Anti-Swing System

This package provides a standalone control system for an industrial overhead crane
with PID position control and anti-swing compensation for the cable/load system.
"""

from .pid_controller import PIDController
from .anti_swing import AntiSwingController
from .crane_utils import compute_swing_angle, quaternion_to_swing_angles

__all__ = [
    "PIDController",
    "AntiSwingController",
    "compute_swing_angle",
    "quaternion_to_swing_angles",
]
