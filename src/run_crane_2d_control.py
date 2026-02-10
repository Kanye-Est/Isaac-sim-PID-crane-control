#!/usr/bin/env python3
# Copyright (c) 2024, Industrial Crane Control Project
# SPDX-License-Identifier: MIT

"""
Industrial Crane 2D PID Control and Anti-Swing System

This script implements coordinated position control with anti-swing compensation for
an industrial overhead crane with both main cart and trolley control.

Physical Structure:
    - Main cart (vehicle) moves along X-axis on slide track
    - Trolley (vehicle_small) moves along Y-axis relative to main cart
    - Double-pendulum cable system (cable_upper, cable_lower)
    - Heavy load (1000kg) at the bottom

Control Strategy:
    - Two independent PID controllers for position tracking (X and Y)
    - 2D Anti-swing compensation based on cable angles in both directions
    - Combined outputs control main cart and trolley velocities
    - Uses Dynamic Control for accurate physics state reading

Usage:
    ./isaaclab.sh -p source/industrial_crane_control/run_crane_2d_control.py
    ./isaaclab.sh -p source/industrial_crane_control/run_crane_2d_control.py --main_cart_pos 50 --trolley_pos 5
    ./isaaclab.sh -p source/industrial_crane_control/run_crane_2d_control.py --headless
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import sys

# Add parent directory to path for local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isaaclab.app import AppLauncher

# Create argparser
parser = argparse.ArgumentParser(description="Industrial Crane 2D PID Control and Anti-Swing System")
parser.add_argument(
    "--main_cart_pos",
    type=float,
    default=0.0,
    help="Main cart target X position in meters (default: 0.0)",
)
parser.add_argument(
    "--trolley_pos",
    type=float,
    default=0.0,
    help="Trolley target Y position in meters, relative to main cart (default: 0.0)",
)
parser.add_argument(
    "--max_time",
    type=float,
    default=60.0,
    help="Maximum simulation time in seconds (default: 60.0)",
)
parser.add_argument(
    "--sim_dt",
    type=float,
    default=1.0 / 60.0,
    help="Simulation time step (default: 1/60)",
)

# Append AppLauncher CLI args
AppLauncher.add_app_launcher_args(parser)

# Parse the arguments
args_cli = parser.parse_args()

# Launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import numpy as np
import torch
from pxr import Usd, UsdGeom, UsdPhysics, Gf
import omni.usd

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationContext
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

# Try to import dynamic control for physics state reading
try:
    import omni.isaac.dynamic_control._dynamic_control as dc
    HAS_DYNAMIC_CONTROL = True
except ImportError:
    HAS_DYNAMIC_CONTROL = False
    dc = None

# Import our controllers
from pid_controller import PIDController
from anti_swing import AntiSwingController
from crane_utils import quaternion_to_swing_angles, radians_to_degrees


# ==============================================================================
# Path Constants
# ==============================================================================

# USD model path (relative to project root)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
USD_PATH = os.path.join(_PROJECT_ROOT, "model", "silicon_steel5", "111.usda")

# Prim paths in the USD scene
SLIDE_PATH = "/World/QF9/unControl/slide"
VEHICLE_PATH = "/World/QF9/control/vehicle_01/vehicle"
VEHICLE_SMALL_PATH = "/World/QF9/control/vehicle_01/vehicle_small"
CABLE_UPPER_PATH = "/World/QF9/control/vehicle_01/cable_upper"
CABLE_LOWER_PATH = "/World/QF9/control/vehicle_01/cable_lower"
HEAVY_LOAD_PATH = "/World/QF9/control/vehicle_01/heavy_load"

# Joint paths
# Main cart joint (moves along track X-axis)
MAIN_CART_JOINT_PATH = "/World/QF9/unControl/slide/PrismaticJoint"
# Trolley joint (moves along main cart Y-axis)
# Note: The joint is defined under vehicle_small, connecting vehicle (body0) to vehicle_small (body1)
TROLLEY_JOINT_PATH = "/World/QF9/control/vehicle_01/vehicle_small/PrismaticJoint"

# Convergence parameters
STABLE_THRESHOLD = 600  # Number of consecutive stable frames required for convergence (~10 seconds at 60fps)


# ==============================================================================
# 2D Anti-Swing Controller Class
# ==============================================================================

class AntiSwingController2D:
    """
    2D Anti-swing controller for a double-pendulum crane system.

    Extends the 1D anti-swing controller to handle both X and Y directions
    independently for coordinated main cart and trolley control.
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

        # State for angular velocity estimation (X direction)
        self._prev_theta_upper_x = None
        self._prev_theta_lower_x = None
        self._omega_upper_x = 0.0
        self._omega_lower_x = 0.0

        # State for angular velocity estimation (Y direction)
        self._prev_theta_upper_y = None
        self._prev_theta_lower_y = None
        self._omega_upper_y = 0.0
        self._omega_lower_y = 0.0

    def reset(self):
        """Reset the controller state."""
        self._prev_theta_upper_x = None
        self._prev_theta_lower_x = None
        self._omega_upper_x = 0.0
        self._omega_lower_x = 0.0
        self._prev_theta_upper_y = None
        self._prev_theta_lower_y = None
        self._omega_upper_y = 0.0
        self._omega_lower_y = 0.0

    def compute_x(
        self,
        theta_upper_x: float,
        theta_lower_x: float,
        dt: float,
    ) -> float:
        """
        Compute the anti-swing velocity compensation for X direction (main cart).

        Args:
            theta_upper_x: Upper cable swing angle in X direction (rad)
            theta_lower_x: Lower cable swing angle in X direction (rad)
            dt: Time step in seconds

        Returns:
            Velocity compensation for main cart (m/s)
        """
        if dt <= 0:
            return 0.0

        # Estimate angular velocities
        if self._prev_theta_upper_x is not None:
            self._omega_upper_x = (theta_upper_x - self._prev_theta_upper_x) / dt
        self._prev_theta_upper_x = theta_upper_x

        if self._prev_theta_lower_x is not None:
            self._omega_lower_x = (theta_lower_x - self._prev_theta_lower_x) / dt
        self._prev_theta_lower_x = theta_lower_x

        # Compute compensation
        compensation = (
            self.k1 * theta_upper_x
            + self.k2 * self._omega_upper_x
            + self.k3 * theta_lower_x
            + self.k4 * self._omega_lower_x
        )

        # Clamp output
        compensation = np.clip(compensation, -self.output_limit, self.output_limit)

        return compensation

    def compute_y(
        self,
        theta_upper_y: float,
        theta_lower_y: float,
        dt: float,
    ) -> float:
        """
        Compute the anti-swing velocity compensation for Y direction (trolley).

        Args:
            theta_upper_y: Upper cable swing angle in Y direction (rad)
            theta_lower_y: Lower cable swing angle in Y direction (rad)
            dt: Time step in seconds

        Returns:
            Velocity compensation for trolley (m/s)
        """
        if dt <= 0:
            return 0.0

        # Estimate angular velocities
        if self._prev_theta_upper_y is not None:
            self._omega_upper_y = (theta_upper_y - self._prev_theta_upper_y) / dt
        self._prev_theta_upper_y = theta_upper_y

        if self._prev_theta_lower_y is not None:
            self._omega_lower_y = (theta_lower_y - self._prev_theta_lower_y) / dt
        self._prev_theta_lower_y = theta_lower_y

        # Compute compensation
        compensation = (
            self.k1 * theta_upper_y
            + self.k2 * self._omega_upper_y
            + self.k3 * theta_lower_y
            + self.k4 * self._omega_lower_y
        )

        # Clamp output
        compensation = np.clip(compensation, -self.output_limit, self.output_limit)

        return compensation

    def get_state(self) -> dict:
        """Get the controller state for debugging."""
        return {
            "omega_upper_x": self._omega_upper_x,
            "omega_lower_x": self._omega_lower_x,
            "omega_upper_y": self._omega_upper_y,
            "omega_lower_y": self._omega_lower_y,
        }


# ==============================================================================
# Crane State Reader Class (uses Dynamic Control for accurate physics state)
# ==============================================================================

class CraneStateReader2D:
    """
    Reads crane state from the physics simulation using Dynamic Control interface.

    Extended to support reading trolley position for 2D control.
    """

    def __init__(self):
        """Initialize dynamic control interface for all crane components."""
        if not HAS_DYNAMIC_CONTROL:
            raise RuntimeError(
                "Dynamic Control interface not available. "
                "Make sure you're running within Isaac Sim environment."
            )

        self._dc = dc.acquire_dynamic_control_interface()

        # Get rigid body handles (will be initialized on first use after sim starts)
        self._vehicle_handle = None
        self._vehicle_small_handle = None
        self._cable_upper_handle = None
        self._cable_lower_handle = None

    def _ensure_handles(self):
        """Ensure rigid body handles are initialized."""
        if self._vehicle_handle is None:
            self._vehicle_handle = self._dc.get_rigid_body(VEHICLE_PATH)
            self._vehicle_small_handle = self._dc.get_rigid_body(VEHICLE_SMALL_PATH)
            self._cable_upper_handle = self._dc.get_rigid_body(CABLE_UPPER_PATH)
            self._cable_lower_handle = self._dc.get_rigid_body(CABLE_LOWER_PATH)

            if self._vehicle_handle == dc.INVALID_HANDLE:
                raise RuntimeError(f"Failed to get rigid body handle for {VEHICLE_PATH}")
            if self._vehicle_small_handle == dc.INVALID_HANDLE:
                raise RuntimeError(f"Failed to get rigid body handle for {VEHICLE_SMALL_PATH}")

    def get_vehicle_position(self) -> np.ndarray:
        """Get the current world position of the main cart (vehicle)."""
        self._ensure_handles()
        pose = self._dc.get_rigid_body_pose(self._vehicle_handle)
        return np.array([pose.p.x, pose.p.y, pose.p.z])

    def get_trolley_position(self) -> np.ndarray:
        """Get the current world position of the trolley (vehicle_small)."""
        self._ensure_handles()
        pose = self._dc.get_rigid_body_pose(self._vehicle_small_handle)
        return np.array([pose.p.x, pose.p.y, pose.p.z])

    def get_trolley_relative_position(self) -> float:
        """
        Get the trolley's Y position relative to the main cart.

        Returns:
            Y-direction offset from main cart to trolley (meters)
        """
        vehicle_pos = self.get_vehicle_position()
        trolley_pos = self.get_trolley_position()
        return trolley_pos[1] - vehicle_pos[1]

    def get_cable_orientations(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Get the current world orientations of both cables.

        Returns:
            Tuple of (upper_cable_quaternion, lower_cable_quaternion)
            Each quaternion is [w, x, y, z] format as numpy array.
        """
        self._ensure_handles()

        pose_upper = self._dc.get_rigid_body_pose(self._cable_upper_handle)
        pose_lower = self._dc.get_rigid_body_pose(self._cable_lower_handle)

        # Dynamic control returns quaternion as (x, y, z, w), convert to (w, x, y, z)
        upper_quat = np.array([pose_upper.r.w, pose_upper.r.x,
                               pose_upper.r.y, pose_upper.r.z])
        lower_quat = np.array([pose_lower.r.w, pose_lower.r.x,
                               pose_lower.r.y, pose_lower.r.z])

        return upper_quat, lower_quat


# ==============================================================================
# Helper Functions
# ==============================================================================

def set_joint_target_velocity(stage: Usd.Stage, joint_path: str, velocity: float):
    """Set the target velocity of a prismatic joint drive."""
    prim = stage.GetPrimAtPath(joint_path)
    if not prim.IsValid():
        raise ValueError(f"Joint not found: {joint_path}")

    # Set the linear drive target velocity
    drive_attr = prim.GetAttribute("drive:linear:physics:targetVelocity")
    if drive_attr:
        drive_attr.Set(float(velocity))
    else:
        raise ValueError(f"Could not find drive:linear:physics:targetVelocity on joint: {joint_path}")


def create_target_markers(main_cart_target_x: float, trolley_target_y: float) -> tuple:
    """
    Create visual markers at the target positions.

    Args:
        main_cart_target_x: Target X position for main cart (meters)
        trolley_target_y: Target Y position for trolley relative to main cart (meters)

    Returns:
        Tuple of (main_cart_marker, trolley_marker) VisualizationMarkers instances
    """
    # Main cart target marker (red sphere)
    main_cart_marker_cfg = VisualizationMarkersCfg(
        prim_path="/World/Visuals/main_cart_target",
        markers={
            "target": sim_utils.SphereCfg(
                radius=0.5,
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(1.0, 0.0, 0.0),  # Red color
                ),
            ),
        }
    )
    main_cart_marker = VisualizationMarkers(main_cart_marker_cfg)

    # Trolley target marker (green sphere)
    trolley_marker_cfg = VisualizationMarkersCfg(
        prim_path="/World/Visuals/trolley_target",
        markers={
            "target": sim_utils.SphereCfg(
                radius=0.4,
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.0, 1.0, 0.0),  # Green color
                ),
            ),
        }
    )
    trolley_marker = VisualizationMarkers(trolley_marker_cfg)

    return main_cart_marker, trolley_marker


# ==============================================================================
# Main Control Loop
# ==============================================================================

def run_simulator(sim: SimulationContext, stage: Usd.Stage, crane_state: CraneStateReader2D,
                  main_cart_marker: VisualizationMarkers, trolley_marker: VisualizationMarkers):
    """Run the simulation loop with 2D crane control."""
    print("\n" + "=" * 80)
    print("Industrial Crane 2D PID Control and Anti-Swing System")
    print("=" * 80)
    print(f"Main Cart Target (X): {args_cli.main_cart_pos} m")
    print(f"Trolley Target (Y, relative): {args_cli.trolley_pos} m")
    print(f"Time Step: {args_cli.sim_dt} s")
    print(f"Convergence requires {STABLE_THRESHOLD} consecutive stable frames")
    print("=" * 80)

    # Get initial positions
    initial_vehicle_pos = crane_state.get_vehicle_position()
    initial_trolley_pos = crane_state.get_trolley_position()
    initial_trolley_rel = crane_state.get_trolley_relative_position()
    print(f"\nInitial main cart position: {initial_vehicle_pos}")
    print(f"Initial trolley position: {initial_trolley_pos}")
    print(f"Initial trolley relative Y: {initial_trolley_rel:.3f} m")

    # Set main cart target marker position
    main_cart_target_positions = torch.tensor(
        [[args_cli.main_cart_pos, 14.05, 10.0]], device="cuda:0"
    )
    main_cart_marker.visualize(translations=main_cart_target_positions)

    # Set trolley target marker position (at main cart target X + trolley Y offset)
    trolley_target_positions = torch.tensor(
        [[args_cli.main_cart_pos, 14.05 + args_cli.trolley_pos, 10.0]], device="cuda:0"
    )
    trolley_marker.visualize(translations=trolley_target_positions)

    print(f"Main cart target marker placed at X={args_cli.main_cart_pos}, Y=14.05, Z=10.0 (red)")
    print(f"Trolley target marker placed at X={args_cli.main_cart_pos}, Y={14.05 + args_cli.trolley_pos}, Z=10.0 (green)")

    # Initialize controllers
    # Main cart PID controller (X direction)
    main_cart_pid = PIDController(
        kp=0.5,
        ki=0.01,
        kd=0.3,
        output_limit=2.0,
        integral_limit=5.0,
        derivative_filter_tau=0.1,
    )

    # Trolley PID controller (Y direction)
    trolley_pid = PIDController(
        kp=0.5,
        ki=0.01,
        kd=0.3,
        output_limit=2.0,
        integral_limit=5.0,
        derivative_filter_tau=0.1,
    )

    # 2D Anti-swing controller
    anti_swing = AntiSwingController2D(
        k1=1.0,
        k2=0.3,
        k3=1.5,
        k4=0.5,
        output_limit=1.0,
    )

    print("\nControllers initialized:")
    print(f"  Main Cart PID: Kp={main_cart_pid.kp}, Ki={main_cart_pid.ki}, Kd={main_cart_pid.kd}")
    print(f"  Trolley PID: Kp={trolley_pid.kp}, Ki={trolley_pid.ki}, Kd={trolley_pid.kd}")
    print(f"  2D Anti-Swing: K1={anti_swing.k1}, K2={anti_swing.k2}, K3={anti_swing.k3}, K4={anti_swing.k4}")

    # Control loop variables
    dt = args_cli.sim_dt
    sim_time = 0.0
    main_cart_target = args_cli.main_cart_pos
    trolley_target = args_cli.trolley_pos
    print_interval = 0.5  # Print status every 0.5 seconds
    last_print_time = 0.0
    stable_count = 0  # Counter for convergence detection

    print("\n" + "=" * 100)
    print("Starting 2D control loop...")
    print("=" * 100)
    print(f"{'Time':>6} | {'Cart_X':>7} | {'Err_X':>7} | {'Trol_Y':>7} | {'Err_Y':>7} | "
          f"{'Sw_U_X':>7} | {'Sw_U_Y':>7} | {'V_Cart':>7} | {'V_Trol':>7}")
    print("-" * 100)

    # Main control loop - runs until convergence (no time limit)
    while simulation_app.is_running():
        # Get current state from physics simulation
        vehicle_pos = crane_state.get_vehicle_position()
        cart_x = vehicle_pos[0]
        trolley_rel_y = crane_state.get_trolley_relative_position()

        # Get cable orientations from physics simulation
        cable_upper_orient, cable_lower_orient = crane_state.get_cable_orientations()

        # Compute swing angles in both X and Y directions
        swing_upper_x, swing_upper_y = quaternion_to_swing_angles(cable_upper_orient)
        swing_lower_x, swing_lower_y = quaternion_to_swing_angles(cable_lower_orient)

        # Compute position errors
        main_cart_error = main_cart_target - cart_x
        trolley_error = trolley_target - trolley_rel_y

        # Compute PID outputs
        main_cart_pid_output = main_cart_pid.compute(main_cart_error, dt)
        trolley_pid_output = trolley_pid.compute(trolley_error, dt)

        # Compute anti-swing compensations
        swing_comp_x = anti_swing.compute_x(swing_upper_x, swing_lower_x, dt)
        swing_comp_y = anti_swing.compute_y(swing_upper_y, swing_lower_y, dt)

        # Combined velocity commands
        main_cart_velocity = main_cart_pid_output + swing_comp_x
        trolley_velocity = trolley_pid_output + swing_comp_y

        # Clamp total velocities
        main_cart_velocity = np.clip(main_cart_velocity, -2.0, 2.0)
        trolley_velocity = np.clip(trolley_velocity, -2.0, 2.0)

        # Apply velocities to joints
        # Main cart: negated because joint axis is opposite to world X
        set_joint_target_velocity(stage, MAIN_CART_JOINT_PATH, -main_cart_velocity)
        # Trolley: may need sign adjustment based on joint axis direction
        set_joint_target_velocity(stage, TROLLEY_JOINT_PATH, trolley_velocity)

        # Step simulation
        sim.step()

        # Update time
        sim_time += dt

        # Print status periodically
        if sim_time - last_print_time >= print_interval:
            swing_upper_x_deg = radians_to_degrees(swing_upper_x)
            swing_upper_y_deg = radians_to_degrees(swing_upper_y)
            print(
                f"{sim_time:6.1f} | {cart_x:7.2f} | {main_cart_error:7.2f} | "
                f"{trolley_rel_y:7.2f} | {trolley_error:7.2f} | "
                f"{swing_upper_x_deg:6.1f}° | {swing_upper_y_deg:6.1f}° | "
                f"{main_cart_velocity:7.2f} | {trolley_velocity:7.2f}"
            )
            last_print_time = sim_time

        # Convergence detection with stable counter
        # Both positions must be within tolerance and all swing angles must be small
        position_converged = (
            abs(main_cart_error) < 0.1 and
            abs(trolley_error) < 0.1
        )
        swing_converged = (
            abs(swing_upper_x) < 0.05 and
            abs(swing_lower_x) < 0.05 and
            abs(swing_upper_y) < 0.05 and
            abs(swing_lower_y) < 0.05
        )

        if position_converged and swing_converged:
            stable_count += 1
            if stable_count >= STABLE_THRESHOLD:
                print("\n" + "=" * 80)
                print("CONVERGED! Both targets reached with minimal swing.")
                print(f"Final main cart position (X): {cart_x:.3f} m")
                print(f"Final trolley relative position (Y): {trolley_rel_y:.3f} m")
                print(f"Main cart position error: {main_cart_error:.3f} m")
                print(f"Trolley position error: {trolley_error:.3f} m")
                print(f"Upper swing X: {radians_to_degrees(swing_upper_x):.1f}°")
                print(f"Upper swing Y: {radians_to_degrees(swing_upper_y):.1f}°")
                print(f"Lower swing X: {radians_to_degrees(swing_lower_x):.1f}°")
                print(f"Lower swing Y: {radians_to_degrees(swing_lower_y):.1f}°")
                print(f"Stable for {stable_count} consecutive frames")
                print("=" * 80)
                break
        else:
            stable_count = 0  # Reset counter if not stable

    # Final status
    print("\n" + "=" * 80)
    print("Simulation Complete")
    print("=" * 80)

    final_vehicle_pos = crane_state.get_vehicle_position()
    final_trolley_rel = crane_state.get_trolley_relative_position()
    final_main_cart_error = main_cart_target - final_vehicle_pos[0]
    final_trolley_error = trolley_target - final_trolley_rel

    print(f"Final main cart position: {final_vehicle_pos}")
    print(f"Final trolley relative Y: {final_trolley_rel:.3f} m")
    print(f"Final main cart error: {final_main_cart_error:.3f} m")
    print(f"Final trolley error: {final_trolley_error:.3f} m")
    print(f"Total simulation time: {sim_time:.2f} s")


def main():
    """Main function."""
    # Initialize the simulation context
    sim_cfg = sim_utils.SimulationCfg(dt=args_cli.sim_dt, device=args_cli.device)
    sim = SimulationContext(sim_cfg)

    # Set main camera view
    sim.set_camera_view([50.0, 30.0, 20.0], [30.0, 14.0, 5.0])

    # Load the USD scene
    print(f"\nLoading USD scene: {USD_PATH}")

    # Open the USD stage
    stage = Usd.Stage.Open(USD_PATH)
    if stage is None:
        print("ERROR: Failed to load stage!")
        return

    # Add the stage contents to the simulation
    omni.usd.get_context().open_stage(USD_PATH)
    stage = omni.usd.get_context().get_stage()

    print("Scene loaded successfully!")

    # Verify critical prims exist
    critical_prims = [
        SLIDE_PATH,
        VEHICLE_PATH,
        VEHICLE_SMALL_PATH,
        CABLE_UPPER_PATH,
        CABLE_LOWER_PATH,
        HEAVY_LOAD_PATH,
        MAIN_CART_JOINT_PATH,
        TROLLEY_JOINT_PATH,
    ]

    for prim_path in critical_prims:
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            print(f"ERROR: Required prim not found: {prim_path}")
            return

    print("All required prims verified!")

    # Create target position markers (before reset so they're part of the scene)
    main_cart_marker, trolley_marker = create_target_markers(
        args_cli.main_cart_pos, args_cli.trolley_pos
    )
    print(f"Target markers created:")
    print(f"  Main cart target (red): X={args_cli.main_cart_pos}")
    print(f"  Trolley target (green): Y offset={args_cli.trolley_pos}")

    # Play the simulator
    sim.reset()
    print("[INFO]: Setup complete...")

    # Initialize crane state reader AFTER sim.reset()
    # This ensures the physics simulation is ready and Dynamic Control can connect
    crane_state = CraneStateReader2D()
    print("[INFO]: 2D Crane state reader initialized (using Dynamic Control for physics state)")

    # Run the simulator with 2D crane control
    run_simulator(sim, stage, crane_state, main_cart_marker, trolley_marker)


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
    print("\nSimulation app closed.")
