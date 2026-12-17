"""Robot model loading, command conversion and state readout (PROJECT.md section 2.2)."""

import math
from pathlib import Path

import mujoco

ROBOT_XML = Path(__file__).with_name("robot.xml")

WHEEL_RADIUS = 0.05  # r, m
WHEEL_SEPARATION = 0.30  # L, m
V_MAX = 0.6  # m/s, forward only
W_MAX = 2.0  # rad/s, both directions


def load_model():
    """Compile robot.xml into a MuJoCo model."""
    return mujoco.MjModel.from_xml_path(str(ROBOT_XML))


def cmd_to_wheels(v, w):
    """Convert a body command (v in m/s, w in rad/s) to (left, right) wheel speeds in rad/s.

    v is clipped to [0, V_MAX] and w to [-W_MAX, W_MAX], so every controller
    gets the same limits. w > 0 turns left: the right wheel runs faster.
    """
    v = min(max(v, 0.0), V_MAX)
    w = min(max(w, -W_MAX), W_MAX)
    w_left = (v - w * WHEEL_SEPARATION / 2) / WHEEL_RADIUS
    w_right = (v + w * WHEEL_SEPARATION / 2) / WHEEL_RADIUS
    return w_left, w_right


def drive(model, data, v, w, seconds):
    """Hold the command (v, w) for the given time, stepping physics every timestep."""
    data.ctrl[:] = cmd_to_wheels(v, w)
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)


def yaw(data):
    """Heading of the chassis in radians, from its quaternion (w, x, y, z)."""
    qw, qx, qy, qz = data.qpos[3:7]
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def forward_speed(data):
    """Chassis velocity along its own heading, in m/s.

    For a free joint, qvel[0:3] is the linear velocity in the world frame.
    """
    vx, vy = data.qvel[0], data.qvel[1]
    return vx * math.cos(yaw(data)) + vy * math.sin(yaw(data))
