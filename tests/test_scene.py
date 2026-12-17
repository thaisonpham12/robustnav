"""Scene builder: a NavMap turned into a MuJoCo model (PROJECT.md sections 2.2, 2.4)."""

import math

import mujoco
import numpy as np
import pytest

from robustnav.envs.maps import TRAIN_SEEDS, clearance, generate_map
from robustnav.envs.robot import yaw
from robustnav.envs.scene import OBSTACLE_GROUP, OBSTACLE_HEIGHT, build_scene, scene_spec

SEEDS = list(TRAIN_SEEDS[:5])
PROBE_RADIUS = 0.001  # m


def scene_geoms(model):
    """Ids of the wall and obstacle geoms."""
    return [g for g in range(model.ngeom) if model.geom_group[g] == OBSTACLE_GROUP]


@pytest.mark.parametrize("seed", SEEDS)
def test_robot_starts_at_map_start_and_heading(seed):
    nav_map = generate_map(seed)
    model = build_scene(nav_map)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.qpos[0] == pytest.approx(nav_map.start[0], abs=1e-12)
    assert data.qpos[1] == pytest.approx(nav_map.start[1], abs=1e-12)
    assert data.qpos[2] == pytest.approx(0.09, abs=1e-12)  # chassis height from robot.xml
    assert yaw(data) == pytest.approx(nav_map.start_yaw, abs=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_robot_touches_only_the_floor_at_start(seed):
    model = build_scene(generate_map(seed))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    floor = model.geom("floor").id
    assert data.ncon > 0
    for contact in data.contact[: data.ncon]:
        assert floor in (contact.geom1, contact.geom2)


@pytest.mark.parametrize("seed", SEEDS)
def test_four_walls_and_one_geom_per_obstacle(seed):
    nav_map = generate_map(seed)
    model = build_scene(nav_map)
    assert len(scene_geoms(model)) == 4 + len(nav_map.obstacles)


@pytest.mark.parametrize("seed", SEEDS)
def test_walls_and_obstacles_stand_on_the_floor_half_a_metre_tall(seed):
    model = build_scene(generate_map(seed))
    for g in scene_geoms(model):
        # The half-height is size[1] for a cylinder and size[2] for a box
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            half_height = model.geom_size[g, 1]
        else:
            half_height = model.geom_size[g, 2]
        z = model.geom_pos[g, 2]
        assert z - half_height == pytest.approx(0.0, abs=1e-12)
        assert z + half_height == pytest.approx(OBSTACLE_HEIGHT, abs=1e-12)


def test_robot_geoms_are_not_in_the_obstacle_group():
    model = build_scene(generate_map(0))
    for name in ("floor", "chassis", "caster_front", "caster_back", "wheel_left", "wheel_right"):
        assert model.geom(name).group[0] != OBSTACLE_GROUP


@pytest.mark.parametrize("seed", SEEDS)
def test_geometry_matches_clearance(seed):
    """MuJoCo's distance from a tiny probe sphere to the nearest wall or obstacle
    equals clearance() at sample points, so the scene has the map's shapes."""
    nav_map = generate_map(seed)
    spec = scene_spec(nav_map)
    # A mocap body can be moved by setting data.mocap_pos, without recompiling
    probe_body = spec.worldbody.add_body(name="probe", mocap=True)
    probe_body.add_geom(
        name="probe",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[PROBE_RADIUS, 0, 0],
        contype=0,
        conaffinity=0,
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    probe = model.geom("probe").id
    targets = scene_geoms(model)

    points = np.arange(-3.9, 3.95, 0.2)  # 40 x 40 grid over the room
    for x in points:
        for y in points:
            data.mocap_pos[0] = [x, y, OBSTACLE_HEIGHT / 2]
            mujoco.mj_kinematics(model, data)
            nearest = min(
                mujoco.mj_geomDistance(model, data, probe, g, 10.0, None) for g in targets
            )
            # Distance to the probe center; points inside an obstacle count as 0
            mujoco_clearance = max(nearest + PROBE_RADIUS, 0.0)
            assert mujoco_clearance == pytest.approx(
                float(clearance(nav_map.obstacles, x, y)), abs=1e-6
            ), (x, y)


def test_heading_rotates_about_vertical_axis():
    nav_map = generate_map(0)
    model = build_scene(nav_map)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # The chassis x axis (forward) is the first column of its rotation matrix
    forward = data.xmat[model.body("chassis").id].reshape(3, 3)[:, 0]
    assert forward[0] == pytest.approx(math.cos(nav_map.start_yaw), abs=1e-9)
    assert forward[1] == pytest.approx(math.sin(nav_map.start_yaw), abs=1e-9)
    assert forward[2] == pytest.approx(0.0, abs=1e-9)
