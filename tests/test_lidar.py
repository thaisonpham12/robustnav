"""Lidar: 36 horizontal rays and Gaussian noise (PROJECT.md section 3.1)."""

import math

import mujoco
import numpy as np
import pytest

from robustnav.envs.lidar import MAX_RANGE, N_RAYS, RAY_ANGLES, add_noise, ray_distance, scan
from robustnav.envs.maps import ROOM_HALF, TRAIN_SEEDS, NavMap, Obstacle, clearance, generate_map
from robustnav.envs.robot import yaw
from robustnav.envs.scene import build_scene


def make_scene(x, y, heading, obstacles=()):
    """Scene with the robot at (x, y, heading); kinematics computed."""
    nav_map = NavMap(
        seed=0, obstacles=tuple(obstacles), start=(x, y), start_yaw=heading, goal=(0, 0)
    )
    model = build_scene(nav_map)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def wall_distance(x, y, angle):
    """Distance from (x, y) along angle to the room walls, by hand, capped at MAX_RANGE."""
    dx, dy = math.cos(angle), math.sin(angle)
    hits = []
    if dx > 1e-12:
        hits.append((ROOM_HALF - x) / dx)
    if dx < -1e-12:
        hits.append((-ROOM_HALF - x) / dx)
    if dy > 1e-12:
        hits.append((ROOM_HALF - y) / dy)
    if dy < -1e-12:
        hits.append((-ROOM_HALF - y) / dy)
    return min(min(hits), MAX_RANGE)


def test_ray_angles():
    assert N_RAYS == 36
    assert len(RAY_ANGLES) == N_RAYS
    assert RAY_ANGLES[0] == 0.0  # ray 0 points forward
    assert RAY_ANGLES[9] == pytest.approx(math.pi / 2)  # counter-clockwise: ray 9 points left
    assert np.diff(RAY_ANGLES) == pytest.approx(np.full(N_RAYS - 1, math.radians(10)))


@pytest.mark.parametrize(
    "x, y, heading",
    [(3.0, 3.5, 0.0), (-2.5, 1.0, 2.0), (3.5, -3.2, -2.5), (-3.6, -3.7, 0.8)],
)
def test_known_wall_distances(x, y, heading):
    model, data = make_scene(x, y, heading)
    expected = [wall_distance(x, y, heading + a) for a in RAY_ANGLES]
    assert scan(model, data) == pytest.approx(expected, abs=1e-9)


def test_known_obstacle_distances():
    obstacles = [Obstacle("circle", 2.0, 0.0, 0.5), Obstacle("box", 0.0, -2.0, 0.3)]
    model, data = make_scene(0.0, 0.0, 0.0, obstacles)
    ranges = scan(model, data)
    assert ranges[0] == pytest.approx(1.5, abs=1e-9)  # forward: circle surface at x = 1.5
    assert ranges[27] == pytest.approx(1.7, abs=1e-9)  # right (-90 deg): box face at y = -1.7
    assert ranges[9] == MAX_RANGE  # left: wall 4 m away, beyond range
    assert ranges[18] == MAX_RANGE  # behind


def test_robot_rotation():
    # Robot 0.5 m from the east wall (x = 4)
    model, data = make_scene(3.5, 0.0, 0.0)
    assert scan(model, data)[0] == pytest.approx(0.5, abs=1e-9)  # facing the wall
    model, data = make_scene(3.5, 0.0, math.pi / 2)
    ranges = scan(model, data)
    assert ranges[0] == MAX_RANGE  # facing north: wall 4 m away
    assert ranges[27] == pytest.approx(0.5, abs=1e-9)  # the wall is now on the right


@pytest.mark.parametrize("seed", TRAIN_SEEDS[:5])
def test_turning_left_90_degrees_shifts_the_scan_by_9_rays(seed):
    nav_map = generate_map(seed)
    x, y = nav_map.start
    before = scan(*make_scene(x, y, nav_map.start_yaw, nav_map.obstacles))
    after = scan(*make_scene(x, y, nav_map.start_yaw + math.pi / 2, nav_map.obstacles))
    # After a left turn, ray i points where ray i + 9 pointed before
    assert after == pytest.approx(np.roll(before, -9), abs=1e-9)


def test_no_hit_returns_max_range():
    # Walls are 4 m away in every direction: farther than the 3 m range
    model, data = make_scene(0.0, 0.0, 0.3)
    assert np.array_equal(scan(model, data), np.full(N_RAYS, MAX_RANGE))
    # A ray straight up hits nothing at all
    assert ray_distance(model, data, np.array([0.0, 0.0, 0.09]), np.array([0.0, 0.0, 1.0])) == 3.0


@pytest.mark.parametrize(
    "name, origin, direction",
    [
        ("chassis", (0.3, 0.0, 0.09), (-1.0, 0.0, 0.0)),
        ("wheel_left", (0.0, 0.3, 0.03), (0.0, -1.0, 0.0)),
        ("wheel_right", (0.0, -0.3, 0.03), (0.0, 1.0, 0.0)),
        ("caster_front", (0.3, 0.0, 0.02), (-1.0, 0.0, 0.0)),
        ("caster_back", (-0.3, 0.0, 0.02), (1.0, 0.0, 0.0)),
    ],
)
def test_rays_ignore_every_robot_part(name, origin, direction):
    """A ray aimed straight at a robot part passes through it.

    The wheel rays run at z = 0.03, below the chassis bottom (z = 0.05), because
    the chassis is wider than the wheel track and would be hit first.
    """
    model, data = make_scene(0.0, 0.0, 0.0)
    origin, direction = np.array(origin), np.array(direction)
    # Without the lidar's filter, this ray does hit the part
    geomid = np.zeros(1, dtype=np.int32)
    mujoco.mj_ray(model, data, origin, direction, None, True, -1, geomid)
    assert geomid[0] == model.geom(name).id
    # With the filter, it hits nothing within range (the walls are over 3 m away)
    assert ray_distance(model, data, origin, direction) == MAX_RANGE


@pytest.mark.parametrize("seed", TRAIN_SEEDS[:10])
def test_hits_lie_on_obstacle_surfaces(seed):
    """Every hit point has clearance 0, and the ray is clear before it."""
    nav_map = generate_map(seed)
    model = build_scene(nav_map)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    x, y = nav_map.start
    ranges = scan(model, data)
    assert ranges.min() < MAX_RANGE  # at least one ray hits something
    for r, angle in zip(ranges, nav_map.start_yaw + RAY_ANGLES, strict=True):
        dx, dy = math.cos(angle), math.sin(angle)
        if r < MAX_RANGE:
            assert clearance(nav_map.obstacles, x + r * dx, y + r * dy) == pytest.approx(
                0.0, abs=1e-9
            )
        before = r - 0.01  # stop 1 cm short of the hit
        ts = np.linspace(0.0, before, 300)
        assert clearance(nav_map.obstacles, x + ts * dx, y + ts * dy).min() > 0.0


def test_scan_uses_current_pose_after_stepping():
    model, data = make_scene(3.0, 0.0, 0.0)
    data.ctrl[:] = [10.0, 10.0]  # drive forward toward the east wall
    for _ in range(100):
        mujoco.mj_step(model, data)
    # The robot keeps a straight line, so ray 0 sees the wall 4 - x ahead
    expected = wall_distance(data.qpos[0], data.qpos[1], yaw(data))
    assert data.qpos[0] > 3.05  # it has moved
    assert scan(model, data)[0] == pytest.approx(expected, abs=1e-9)


# --- Noise ---


def test_noise_is_seeded():
    ranges = np.linspace(0.5, 2.5, N_RAYS)
    a = add_noise(ranges, 0.05, np.random.default_rng(1))
    b = add_noise(ranges, 0.05, np.random.default_rng(1))
    c = add_noise(ranges, 0.05, np.random.default_rng(2))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_noise_ignores_global_random_state():
    ranges = np.full(N_RAYS, 1.5)
    np.random.seed(0)
    a = add_noise(ranges, 0.05, np.random.default_rng(7))
    np.random.seed(123)
    b = add_noise(ranges, 0.05, np.random.default_rng(7))
    assert np.array_equal(a, b)


def test_zero_noise_returns_ranges_unchanged():
    ranges = np.linspace(0.0, 3.0, N_RAYS)
    assert np.array_equal(add_noise(ranges, 0.0, np.random.default_rng(0)), ranges)


def test_noise_has_requested_std_in_metres():
    ranges = np.full(100_000, 1.5)  # far from both clip limits
    noisy = add_noise(ranges, 0.05, np.random.default_rng(0))
    assert np.mean(noisy - ranges) == pytest.approx(0.0, abs=0.001)
    assert np.std(noisy - ranges) == pytest.approx(0.05, rel=0.02)


def test_noisy_ranges_are_clipped_to_0_and_max_range():
    ranges = np.array([0.0, 0.01, 1.5, 2.99, 3.0] * 1000)
    noisy = add_noise(ranges, 0.5, np.random.default_rng(0))
    assert noisy.min() == 0.0
    assert noisy.max() == MAX_RANGE


def test_no_hit_rays_also_get_noise():
    # Rays that hit nothing read 3.0; noise is added before clipping, so some
    # read slightly below 3.0 and none above it.
    ranges = np.full(1000, MAX_RANGE)
    noisy = add_noise(ranges, 0.05, np.random.default_rng(0))
    assert (noisy < MAX_RANGE).any()
    assert noisy.max() == MAX_RANGE


def test_noise_does_not_modify_input():
    ranges = np.full(N_RAYS, 1.0)
    add_noise(ranges, 0.05, np.random.default_rng(0))
    assert np.array_equal(ranges, np.full(N_RAYS, 1.0))


def test_negative_std_raises():
    with pytest.raises(ValueError):
        add_noise(np.ones(N_RAYS), -0.01, np.random.default_rng(0))
