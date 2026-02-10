#!/usr/bin/env python3
# Copyright (c) 2024, Industrial Crane Control Project
# SPDX-License-Identifier: MIT

"""
Industrial Crane PID Control and Anti-Swing System

This script implements position control with anti-swing compensation for
an industrial overhead crane modeled in 111.usda.

Physical Structure:
    - Main cart (vehicle) moves along X-axis on slide track
    - Sub-cart (vehicle_small) attached to main cart
    - Double-pendulum cable system (cable_upper, cable_lower)
    - Heavy load (1000kg) at the bottom

Control Strategy:
    - PID controller for position tracking
    - Anti-swing compensation based on cable angles and angular velocities
    - Combined output controls cart velocity
    - Uses XFormPrimView for accurate physics state reading (not USD attributes)

Usage:
    ./isaaclab.sh -p source/industrial_crane_control/run_crane_control.py
    ./isaaclab.sh -p source/industrial_crane_control/run_crane_control.py --target_pos 50.0
    ./isaaclab.sh -p source/industrial_crane_control/run_crane_control.py --headless
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import sys

# Add parent directory to path for local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isaaclab.app import AppLauncher

# Create argparser
parser = argparse.ArgumentParser(description="Industrial Crane PID Control and Anti-Swing System")
parser.add_argument(
    "--target_pos",
    type=float,
    default=0.0,
    help="Target X position in meters (default: 0.0)",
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
SLIDE_JOINT_PATH = "/World/QF9/unControl/slide/PrismaticJoint"

# Convergence parameters
STABLE_THRESHOLD = 600  # Number of consecutive stable frames required for convergence (~10 seconds at 60fps)


# ==============================================================================
# Crane State Reader Class (uses Dynamic Control for accurate physics state)
# ==============================================================================

class CraneStateReader:
    """
    Reads crane state from the physics simulation using Dynamic Control interface.

    This is critical because when Fabric is enabled, physics updates are NOT
    propagated back to USD attributes. The Dynamic Control interface correctly
    reads the actual physics state from the simulation.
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
        self._cable_upper_handle = None
        self._cable_lower_handle = None

    def _ensure_handles(self):
        """Ensure rigid body handles are initialized."""
        if self._vehicle_handle is None:
            self._vehicle_handle = self._dc.get_rigid_body(VEHICLE_PATH)
            self._cable_upper_handle = self._dc.get_rigid_body(CABLE_UPPER_PATH)
            self._cable_lower_handle = self._dc.get_rigid_body(CABLE_LOWER_PATH)

            if self._vehicle_handle == dc.INVALID_HANDLE:
                raise RuntimeError(f"Failed to get rigid body handle for {VEHICLE_PATH}")

    def get_vehicle_position(self) -> np.ndarray:
        """Get the current world position of the vehicle."""
        self._ensure_handles()
        pose = self._dc.get_rigid_body_pose(self._vehicle_handle)
        return np.array([pose.p.x, pose.p.y, pose.p.z])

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


def create_target_marker(target_x: float) -> VisualizationMarkers:
    """
    Create a visual marker at the target position.

    Args:
        target_x: Target X position in meters.

    Returns:
        VisualizationMarkers instance.
    """
    target_marker_cfg = VisualizationMarkersCfg(
        prim_path="/World/Visuals/target_marker",
        markers={
            "target": sim_utils.SphereCfg(
                radius=0.5,
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(1.0, 0.0, 0.0),  # Red color
                ),
            ),
        }
    )
    return VisualizationMarkers(target_marker_cfg)


# ==============================================================================
# Main Control Loop
# ==============================================================================

def run_simulator(sim: SimulationContext, stage: Usd.Stage, crane_state: CraneStateReader, target_marker: VisualizationMarkers):
    """Run the simulation loop with crane control."""
    print("\n" + "=" * 60)
    print("Industrial Crane PID Control and Anti-Swing System")
    print("=" * 60)
    print(f"Target Position: {args_cli.target_pos} m")
    print(f"Time Step: {args_cli.sim_dt} s")
    print(f"Convergence requires {STABLE_THRESHOLD} consecutive stable frames")
    print("=" * 60)

    # Get initial positions
    initial_vehicle_pos = crane_state.get_vehicle_position()
    print(f"\nInitial vehicle position: {initial_vehicle_pos}")

    # Set target marker position (Y and Z aligned with crane track)
    target_positions = torch.tensor([[args_cli.target_pos, 14.05, 10.0]], device="cuda:0")
    target_marker.visualize(translations=target_positions)
    print(f"Target marker placed at X={args_cli.target_pos}, Y=14.05, Z=10.0")

    # Initialize controllers
    pid_controller = PIDController(
        kp=0.5,
        ki=0.01,
        kd=0.3,
        output_limit=2.0,
        integral_limit=5.0,
        derivative_filter_tau=0.1,
    )

    anti_swing = AntiSwingController(
        k1=1.0,
        k2=0.3,
        k3=1.5,
        k4=0.5,
        output_limit=1.0,
    )

    print("\nControllers initialized:")
    print(f"  PID: Kp={pid_controller.kp}, Ki={pid_controller.ki}, Kd={pid_controller.kd}")
    print(f"  Anti-Swing: K1={anti_swing.k1}, K2={anti_swing.k2}, K3={anti_swing.k3}, K4={anti_swing.k4}")

    # Control loop variables
    dt = args_cli.sim_dt
    sim_time = 0.0
    target_pos = args_cli.target_pos
    print_interval = 0.5  # Print status every 0.5 seconds
    last_print_time = 0.0
    stable_count = 0  # Counter for convergence detection

    print("\n" + "=" * 60)
    print("Starting control loop...")
    print("=" * 60)
    print(f"{'Time':>8} | {'Pos':>8} | {'Error':>8} | {'Swing_U':>8} | {'Swing_L':>8} | {'Vel_Cmd':>8}")
    print("-" * 60)

    # Main control loop - runs until convergence (no time limit)
    while simulation_app.is_running():
        # Get current state from physics simulation (not USD!)
        vehicle_pos = crane_state.get_vehicle_position()
        cart_x = vehicle_pos[0]

        # Get cable orientations from physics simulation
        cable_upper_orient, cable_lower_orient = crane_state.get_cable_orientations()

        # Compute swing angles (only X direction for 1D control)
        swing_upper_x, _ = quaternion_to_swing_angles(cable_upper_orient)
        swing_lower_x, _ = quaternion_to_swing_angles(cable_lower_orient)

        # Compute position error
        position_error = target_pos - cart_x

        # Compute PID output
        pid_output = pid_controller.compute(position_error, dt)

        # Compute anti-swing compensation
        swing_compensation = anti_swing.compute(swing_upper_x, swing_lower_x, dt)

        # Combined velocity command
        velocity_cmd = pid_output + swing_compensation

        # Clamp total velocity
        velocity_cmd = np.clip(velocity_cmd, -2.0, 2.0)

        # Apply velocity to joint (negated because joint axis is opposite to world X)
        set_joint_target_velocity(stage, SLIDE_JOINT_PATH, -velocity_cmd)

        # Step simulation
        sim.step()

        # Update time
        sim_time += dt

        # Print status periodically
        if sim_time - last_print_time >= print_interval:
            swing_upper_deg = radians_to_degrees(swing_upper_x)
            swing_lower_deg = radians_to_degrees(swing_lower_x)
            print(
                f"{sim_time:8.2f} | {cart_x:8.2f} | {position_error:8.2f} | "
                f"{swing_upper_deg:8.1f}° | {swing_lower_deg:8.1f}° | {velocity_cmd:8.2f}"
            )
            last_print_time = sim_time

        # Convergence detection with stable counter
        if abs(position_error) < 0.1 and abs(swing_upper_x) < 0.05 and abs(swing_lower_x) < 0.05:
            stable_count += 1
            if stable_count >= STABLE_THRESHOLD:
                print("\n" + "=" * 60)
                print("CONVERGED! Target reached with minimal swing.")
                print(f"Final position: {cart_x:.3f} m")
                print(f"Position error: {position_error:.3f} m")
                print(f"Upper swing: {radians_to_degrees(swing_upper_x):.1f}°")
                print(f"Lower swing: {radians_to_degrees(swing_lower_x):.1f}°")
                print(f"Stable for {stable_count} consecutive frames")
                print("=" * 60)
                break
        else:
            stable_count = 0  # Reset counter if not stable

    # Final status
    print("\n" + "=" * 60)
    print("Simulation Complete")
    print("=" * 60)

    final_pos = crane_state.get_vehicle_position()
    final_error = target_pos - final_pos[0]
    print(f"Final vehicle position: {final_pos}")
    print(f"Final position error: {final_error:.3f} m")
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
        CABLE_UPPER_PATH,
        CABLE_LOWER_PATH,
        HEAVY_LOAD_PATH,
        SLIDE_JOINT_PATH,
    ]

    for prim_path in critical_prims:
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            print(f"ERROR: Required prim not found: {prim_path}")
            return

    print("All required prims verified!")

    # Create target position marker (before reset so it's part of the scene)
    target_marker = create_target_marker(args_cli.target_pos)
    print(f"Target marker created for position X={args_cli.target_pos}")

    # Play the simulator
    sim.reset()
    print("[INFO]: Setup complete...")

    # Initialize crane state reader AFTER sim.reset()
    # This ensures the physics simulation is ready and Dynamic Control can connect
    crane_state = CraneStateReader()
    print("[INFO]: Crane state reader initialized (using Dynamic Control for physics state)")

    # Run the simulator with crane control
    run_simulator(sim, stage, crane_state, target_marker)


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
    print("\nSimulation app closed.")
