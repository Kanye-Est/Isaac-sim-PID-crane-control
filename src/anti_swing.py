# Copyright (c) 2024, Industrial Crane Control Project
# SPDX-License-Identifier: MIT

"""Anti-swing controller for crane cable/load system."""

import numpy as np


class AntiSwingController:
    """
    Anti-swing controller for a double-pendulum crane system.

    The controller computes velocity compensation to reduce cable swing.
    When the cable swings in one direction, the cart moves in the same
    direction to reduce the relative swing angle.

    Compensation formula:
        v_comp = K1 * θ_upper + K2 * ω_upper + K3 * θ_lower + K4 * ω_lower

    Where:
        - θ_upper: Upper cable swing angle (rad)
        - ω_upper: Upper cable angular velocity (rad/s)
        - θ_lower: Lower cable swing angle (rad)
        - ω_lower: Lower cable angular velocity (rad/s)

    Args:
        k1: Upper cable angle gain
        k2: Upper cable angular velocity gain
        k3: Lower cable angle gain
        k4: Lower cable angular velocity gain
        output_limit: Maximum compensation velocity (m/s)
    """

    def __init__(
        self,
        k1: float = 1.0,
        k2: float = 0.3,
        k3: float = 1.5,
        k4: float = 0.5,
        output_limit: float = 1.0,
    ):
        self.k1 = k1
        self.k2 = k2
        self.k3 = k3
        self.k4 = k4
        self.output_limit = output_limit

        # State for angular velocity estimation
        self._prev_theta_upper = None
        self._prev_theta_lower = None
        self._omega_upper = 0.0
        self._omega_lower = 0.0

    def reset(self):
        """Reset the controller state."""
        self._prev_theta_upper = None
        self._prev_theta_lower = None
        self._omega_upper = 0.0
        self._omega_lower = 0.0

    def compute(
        self,
        theta_upper: float,
        theta_lower: float,
        dt: float,
        omega_upper: float = None,
        omega_lower: float = None,
    ) -> float:
        """
        Compute the anti-swing velocity compensation.

        Args:
            theta_upper: Upper cable swing angle in X direction (rad)
            theta_lower: Lower cable swing angle in X direction (rad)
            dt: Time step in seconds
            omega_upper: Upper cable angular velocity (rad/s), estimated if None
            omega_lower: Lower cable angular velocity (rad/s), estimated if None

        Returns:
            Velocity compensation (m/s)
        """
        if dt <= 0:
            return 0.0

        # Estimate angular velocities if not provided
        if omega_upper is None:
            if self._prev_theta_upper is not None:
                self._omega_upper = (theta_upper - self._prev_theta_upper) / dt
            omega_upper = self._omega_upper
        self._prev_theta_upper = theta_upper

        if omega_lower is None:
            if self._prev_theta_lower is not None:
                self._omega_lower = (theta_lower - self._prev_theta_lower) / dt
            omega_lower = self._omega_lower
        self._prev_theta_lower = theta_lower

        # Compute compensation
        compensation = (
            self.k1 * theta_upper
            + self.k2 * omega_upper
            + self.k3 * theta_lower
            + self.k4 * omega_lower
        )

        # Clamp output
        compensation = np.clip(compensation, -self.output_limit, self.output_limit)

        return compensation

    def get_state(self) -> dict:
        """Get the controller state for debugging."""
        return {
            "omega_upper": self._omega_upper,
            "omega_lower": self._omega_lower,
        }
