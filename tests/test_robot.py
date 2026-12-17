"""Tests for the robot model and the (v, w) -> wheel speed conversion (PROJECT.md 2.2)."""

import math

import mujoco
import pytest

from robustnav.envs.robot import cmd_to_wheels, load_model

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def drive(model, data, v, w, seconds):
    """Hold the command (v, w) for the given time, stepping physics every 0.005 s."""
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


@pytest.fixture
def sim():
    """A fresh model and data, settled for 0.5 s with command (0, 0) (PROJECT.md 2.3)."""
    model = load_model()
    data = mujoco.MjData(model)
    drive(model, data, 0.0, 0.0, 0.5)
    return model, data


# ---------------------------------------------------------------------------
# cmd_to_wheels: pure math, no physics
# ---------------------------------------------------------------------------


def test_cmd_straight():
    # v / r = 0.6 / 0.05 = 12 rad/s on both wheels
    assert cmd_to_wheels(0.6, 0.0) == pytest.approx((12.0, 12.0))


def test_cmd_zero():
    assert cmd_to_wheels(0.0, 0.0) == pytest.approx((0.0, 0.0))


def test_cmd_turn_in_place_left():
    # w * L / 2 / r = 2.0 * 0.15 / 0.05 = 6 rad/s; left wheel backward, right forward
    assert cmd_to_wheels(0.0, 2.0) == pytest.approx((-6.0, 6.0))


def test_cmd_forward_and_turn():
    # Fastest wheel the limits allow: (0.6 + 2.0 * 0.15) / 0.05 = 18 rad/s
    assert cmd_to_wheels(0.6, 2.0) == pytest.approx((6.0, 18.0))


def test_cmd_clips_to_limits():
    # v is limited to [0, 0.6] (no reversing), w to [-2, 2]
    assert cmd_to_wheels(1.0, 0.0) == pytest.approx((12.0, 12.0))
    assert cmd_to_wheels(-0.5, 0.0) == pytest.approx((0.0, 0.0))
    assert cmd_to_wheels(0.0, -5.0) == pytest.approx((6.0, -6.0))


# ---------------------------------------------------------------------------
# Model matches the spec table
# ---------------------------------------------------------------------------


def test_model_matches_spec():
    model = load_model()
    assert model.opt.timestep == pytest.approx(0.005)
    assert model.body("chassis").mass[0] == pytest.approx(4.7)
    assert sum(model.body_mass) == pytest.approx(5.0)
    # ctrl[0] drives the left wheel, ctrl[1] the right wheel
    assert [model.actuator(i).name for i in range(model.nu)] == ["left", "right"]
    for i in range(model.nu):
        assert model.actuator_forcerange[i] == pytest.approx((-0.4, 0.4))
        assert model.actuator_ctrlrange[i] == pytest.approx((-18.0, 18.0))


# ---------------------------------------------------------------------------
# Driving: forward, stop, turn left, turn right
# ---------------------------------------------------------------------------


def test_forward(sim):
    model, data = sim
    x0, y0, yaw0 = data.qpos[0], data.qpos[1], yaw(data)
    drive(model, data, 0.6, 0.0, 2.0)
    # Reaches 90% of commanded speed (trend test in PROJECT.md 2.3)
    assert forward_speed(data) >= 0.54
    # Moves forward along +x and stays straight
    assert data.qpos[0] - x0 > 0.8
    assert abs(data.qpos[1] - y0) < 0.02
    assert abs(yaw(data) - yaw0) < 0.02


def test_stop(sim):
    model, data = sim
    drive(model, data, 0.6, 0.0, 2.0)
    drive(model, data, 0.0, 0.0, 1.0)
    # Below the 5 mm/s threshold used for stopping distance in PROJECT.md 2.3
    assert abs(forward_speed(data)) < 0.005
    # And it stays put: no creeping over the next second
    x_stopped = data.qpos[0]
    drive(model, data, 0.0, 0.0, 1.0)
    assert abs(data.qpos[0] - x_stopped) < 0.001


@pytest.mark.parametrize("w, sign", [(2.0, +1), (-2.0, -1)], ids=["left", "right"])
def test_turn_in_place(sim, w, sign):
    model, data = sim
    x0, y0 = data.qpos[0], data.qpos[1]
    # Skip the first 1 s so the robot reaches a steady turn
    drive(model, data, 0.0, w, 1.0)
    # Average yaw rate over the next 2 s, sampled every physics step.
    # For a free joint, qvel[5] is the angular velocity about the chassis z axis;
    # on a flat floor that is the yaw rate.
    rates = []
    for _ in range(round(2.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        rates.append(data.qvel[5])
    mean_rate = sum(rates) / len(rates)
    # w > 0 turns left (counter-clockwise seen from above): yaw rate positive
    assert sign * mean_rate >= 1.0, f"mean yaw rate {mean_rate:.3f} rad/s for w = {w}"
    # Turning in place: the center barely moves
    assert math.hypot(data.qpos[0] - x0, data.qpos[1] - y0) < 0.03


def test_no_wheel_chassis_contacts_at_rest(sim):
    model, data = sim
    chassis = model.body("chassis").id
    wheels = {model.body("wheel_left").id, model.body("wheel_right").id}
    assert data.ncon > 0  # the robot rests on the floor, so the loop below is not empty
    for contact in data.contact[: data.ncon]:
        bodies = {model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2]}
        assert not (chassis in bodies and bodies & wheels), "wheel touches chassis"


def test_casters_without_priority_block_driving():
    """Regression test for the pitfall in PROJECT.md 7: without priority, the floor's
    0.8 friction applies to the casters and the robot cannot reach 0.54 m/s."""
    model = load_model()
    for name in ("caster_front", "caster_back"):
        geom_id = model.geom(name).id
        assert model.geom_priority[geom_id] == 1  # robot.xml sets it
        model.geom_priority[geom_id] = 0  # remove it in memory only
    data = mujoco.MjData(model)
    drive(model, data, 0.0, 0.0, 0.5)
    drive(model, data, 0.6, 0.0, 2.0)
    assert forward_speed(data) < 0.54
