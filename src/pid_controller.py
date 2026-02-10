# Copyright (c) 2024, Industrial Crane Control Project
# SPDX-License-Identifier: MIT

"""PID Controller implementation for crane position control."""

import numpy as np


class PIDController:
    """
    PID Controller with anti-windup and derivative filtering.

    Features:
    - Integral anti-windup (clamping)
    - Derivative low-pass filtering to reduce noise
    - Output saturation

    Args:
        kp: Proportional gain
        ki: Integral gain
        kd: Derivative gain
        output_limit: Maximum absolute value of output (symmetric limits)
        integral_limit: Maximum absolute value of integral term
        derivative_filter_tau: Time constant for derivative low-pass filter (0 = no filter)
    """

    def __init__(
        self,
        kp: float = 0.5,
        ki: float = 0.01,
        kd: float = 0.3,
        output_limit: float = 2.0,
        integral_limit: float = 5.0,
        derivative_filter_tau: float = 0.1,
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limit = output_limit
        self.integral_limit = integral_limit
        self.derivative_filter_tau = derivative_filter_tau

        # Internal state
        self._integral = 0.0
        self._prev_error = None
        self._filtered_derivative = 0.0

    def reset(self):
        """Reset the controller state."""
        self._integral = 0.0
        self._prev_error = None
        self._filtered_derivative = 0.0

    def compute(self, error: float, dt: float) -> float:
        """
        Compute the PID control output.

        Args:
            error: Current error (setpoint - measurement)
            dt: Time step in seconds

        Returns:
            Control output (clamped to output_limit)
        """
        if dt <= 0:
            return 0.0

        # Proportional term
        p_term = self.kp * error

        # Integral term with anti-windup
        self._integral += error * dt
        self._integral = np.clip(self._integral, -self.integral_limit, self.integral_limit)
        i_term = self.ki * self._integral

        # Derivative term with low-pass filtering
        if self._prev_error is not None:
            raw_derivative = (error - self._prev_error) / dt

            # Apply low-pass filter if tau > 0
            if self.derivative_filter_tau > 0:
                alpha = dt / (self.derivative_filter_tau + dt)
                self._filtered_derivative = (
                    alpha * raw_derivative + (1 - alpha) * self._filtered_derivative
                )
            else:
                self._filtered_derivative = raw_derivative
        else:
            self._filtered_derivative = 0.0

        d_term = self.kd * self._filtered_derivative
        self._prev_error = error

        # Compute total output with saturation
        output = p_term + i_term + d_term
        output = np.clip(output, -self.output_limit, self.output_limit)

        return output

    def get_terms(self) -> dict:
        """Get the individual PID terms for debugging."""
        return {
            "integral": self._integral,
            "filtered_derivative": self._filtered_derivative,
        }
