"""Tests for friction and payload perturbations (PROJECT.md 2.2, section 8)."""

import numpy as np
import pytest

from robustnav.envs.perturb import Perturbation
from robustnav.envs.robot import load_model

SCALED_GEOMS = ("floor", "wheel_left", "wheel_right")
CASTERS = ("caster_front", "caster_back")


def ids(model, names):
    return [model.geom(name).id for name in names]


@pytest.fixture
def model():
    return load_model()


def test_friction_scales_only_sliding_of_floor_and_wheels(model):
    nominal = model.geom_friction.copy()
    Perturbation(model).apply(friction_scale=0.4)
    scaled = ids(model, SCALED_GEOMS)
    # Sliding friction of floor and wheels: 0.8 * 0.4
    assert model.geom_friction[scaled, 0] == pytest.approx(0.32)
    # Torsional and rolling components of those geoms are unchanged
    assert np.array_equal(model.geom_friction[scaled, 1:], nominal[scaled, 1:])
    # Every other geom is unchanged
    others = [i for i in range(model.ngeom) if i not in scaled]
    assert np.array_equal(model.geom_friction[others], nominal[others])


def test_casters_never_change(model):
    casters = ids(model, CASTERS)
    friction = model.geom_friction[casters].copy()
    priority = model.geom_priority[casters].copy()
    condim = model.geom_condim[casters].copy()
    perturbation = Perturbation(model)
    for friction_scale, payload_frac in [(0.2, 0.4), (1.6, 0.0), (0.7, 0.2)]:
        perturbation.apply(friction_scale, payload_frac)
        assert np.array_equal(model.geom_friction[casters], friction)
        assert np.array_equal(model.geom_priority[casters], priority)
        assert np.array_equal(model.geom_condim[casters], condim)


def test_payload_adds_mass_to_chassis_only(model):
    chassis = model.body("chassis").id
    wheels = [model.body("wheel_left").id, model.body("wheel_right").id]
    mass0, inertia0 = model.body_mass.copy(), model.body_inertia.copy()

    Perturbation(model).apply(payload_frac=0.4)

    # 5 kg robot + 40% of 5 kg = 7 kg
    assert sum(model.body_mass) == pytest.approx(7.0)
    # Chassis mass and all three inertia components scale by the same factor
    factor = 1 + 0.4 * 5.0 / 4.7
    assert model.body_mass[chassis] / mass0[chassis] == pytest.approx(factor)
    assert model.body_inertia[chassis] / inertia0[chassis] == pytest.approx([factor] * 3)
    # Wheels are not scaled
    assert np.array_equal(model.body_mass[wheels], mass0[wheels])
    assert np.array_equal(model.body_inertia[wheels], inertia0[wheels])
    # mj_setConst ran: derived constants such as subtree mass are updated
    assert model.body_subtreemass[chassis] == pytest.approx(7.0)


def test_repeated_calls_do_not_accumulate(model):
    perturbation = Perturbation(model)
    perturbation.apply(0.4, 0.4)
    friction_once = model.geom_friction.copy()
    mass_once = model.body_mass.copy()
    perturbation.apply(0.4, 0.4)
    assert np.array_equal(model.geom_friction, friction_once)
    assert np.array_equal(model.body_mass, mass_once)


def test_later_call_ignores_earlier_one(model):
    # (0.2, 0.2) then (0.7, 0.1) gives the same model as (0.7, 0.1) on a fresh model
    perturbation = Perturbation(model)
    perturbation.apply(0.2, 0.2)
    perturbation.apply(0.7, 0.1)
    fresh = load_model()
    Perturbation(fresh).apply(0.7, 0.1)
    assert np.array_equal(model.geom_friction, fresh.geom_friction)
    assert np.array_equal(model.body_mass, fresh.body_mass)
    assert np.array_equal(model.body_inertia, fresh.body_inertia)


def test_nominal_values_restore_exactly(model):
    friction0 = model.geom_friction.copy()
    mass0, inertia0 = model.body_mass.copy(), model.body_inertia.copy()
    subtree0 = model.body_subtreemass.copy()
    perturbation = Perturbation(model)
    perturbation.apply(0.2, 0.4)
    perturbation.apply(1.0, 0.0)
    assert np.array_equal(model.geom_friction, friction0)
    assert np.array_equal(model.body_mass, mass0)
    assert np.array_equal(model.body_inertia, inertia0)
    assert model.body_subtreemass == pytest.approx(subtree0)


@pytest.mark.parametrize("friction_scale, payload_frac", [(0.0, 0.0), (-1.0, 0.0), (1.0, -0.1)])
def test_invalid_values_raise(model, friction_scale, payload_frac):
    with pytest.raises(ValueError):
        Perturbation(model).apply(friction_scale, payload_frac)
