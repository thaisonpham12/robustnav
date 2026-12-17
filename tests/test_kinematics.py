"""Trend tests from PROJECT.md 2.3. They check directions, not the reference numbers."""

import math

from kinematics_check import measure_stop_distance, measure_t90


def test_low_friction_at_least_doubles_stopping_distance():
    assert measure_stop_distance(friction_scale=0.2) >= 2 * measure_stop_distance()


def test_payload_lengthens_t90():
    assert measure_t90(payload_frac=0.4) > measure_t90()


def test_nominal_reaches_90_percent_speed():
    # measure_t90 returns nan if 0.54 m/s is never reached
    assert not math.isnan(measure_t90())
