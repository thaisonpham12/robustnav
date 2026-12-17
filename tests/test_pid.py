"""PID on the heading error (PROJECT.md sections 4.1 and 8)."""

import math

import pytest

from robustnav.control.pid import PID, wrap_angle


def make_pid(kp=0.0, ki=0.0, kd=0.0, output_limit=10.0, integral_limit=10.0):
    return PID(kp, ki, kd, dt=0.1, output_limit=output_limit, integral_limit=integral_limit)


@pytest.mark.parametrize(
    "angle, wrapped",
    [
        (0.0, 0.0),
        (1.0, 1.0),
        (-1.0, -1.0),
        (math.pi, -math.pi),  # the range is [-pi, pi)
        (-math.pi, -math.pi),
        (3 * math.pi / 2, -math.pi / 2),
        (-3 * math.pi / 2, math.pi / 2),
        (2 * math.pi + 0.5, 0.5),
        (-10 * math.pi + 0.5, 0.5),
    ],
)
def test_wrap_angle(angle, wrapped):
    assert wrap_angle(angle) == pytest.approx(wrapped)


def test_wrap_angle_range():
    for i in range(-100, 101):
        a = wrap_angle(i * 0.37)
        assert -math.pi <= a < math.pi


def test_proportional():
    pid = make_pid(kp=2.0)
    assert pid.update(0.5) == pytest.approx(1.0)
    assert pid.update(-0.25) == pytest.approx(-0.5)


def test_integral_accumulates_error_times_dt():
    pid = make_pid(ki=1.0)
    pid.update(0.5)
    assert pid.update(0.5) == pytest.approx(0.5 * 0.1 * 2)


def test_derivative():
    pid = make_pid(kd=1.0)
    assert pid.update(0.2) == 0.0  # no previous error yet
    assert pid.update(0.3) == pytest.approx((0.3 - 0.2) / 0.1)


def test_error_is_wrapped():
    pid = make_pid(kp=1.0)
    assert pid.update(2 * math.pi + 0.1) == pytest.approx(0.1)


def test_derivative_across_plus_minus_pi_is_small():
    # The error crosses from just below +pi to just above -pi: a change of
    # 0.2 rad, not -2 * pi + 0.2
    pid = make_pid(kd=1.0)
    pid.update(math.pi - 0.1)
    assert pid.update(-math.pi + 0.1) == pytest.approx(0.2 / 0.1)


def test_integral_never_exceeds_its_limit():
    pid = make_pid(ki=1.0, integral_limit=0.3)
    for _ in range(100):
        pid.update(1.0)
    assert pid.integral == pytest.approx(0.3)
    for _ in range(100):
        pid.update(-1.0)
    assert pid.integral == pytest.approx(-0.3)


def test_anti_windup_recovers_quickly():
    # After a long saturated error, the integral is capped, so one step of
    # opposite error is enough to change the sign of the output.
    pid = make_pid(kp=1.0, ki=1.0, integral_limit=0.3)
    for _ in range(1000):
        pid.update(1.0)
    assert pid.update(-0.5) < 0.0


def test_output_stays_within_limits():
    pid = make_pid(kp=100.0, ki=10.0, kd=10.0, output_limit=2.0)
    for error in [3.0, -3.0, 1.0, -0.5, 2.5, -2.9]:
        assert -2.0 <= pid.update(error) <= 2.0
    assert make_pid(kp=100.0, output_limit=2.0).update(1.0) == 2.0
    assert make_pid(kp=100.0, output_limit=2.0).update(-1.0) == -2.0


def test_reset_clears_state():
    pid = make_pid(ki=1.0, kd=1.0)
    pid.update(1.0)
    pid.update(0.5)
    pid.reset()
    assert pid.integral == 0.0
    assert pid.update(0.2) == pytest.approx(1.0 * 0.2 * 0.1)  # no derivative kick


@pytest.mark.parametrize(
    "kwargs",
    [dict(dt=0.0), dict(output_limit=-1.0), dict(integral_limit=-1.0)],
)
def test_invalid_settings_raise(kwargs):
    settings = dict(kp=1.0, ki=0.0, kd=0.0, dt=0.1, output_limit=1.0, integral_limit=1.0)
    settings.update(kwargs)
    with pytest.raises(ValueError):
        PID(**settings)
