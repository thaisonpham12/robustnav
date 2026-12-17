"""NavEnv (PROJECT.md sections 3, 5.1 and 8)."""

import math

import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from robustnav.envs import nav_env
from robustnav.envs.lidar import N_RAYS
from robustnav.envs.maps import (
    TEST_SEEDS,
    TRAIN_SEEDS,
    VALIDATION_SEEDS,
    NavMap,
    Obstacle,
    clearance,
    generate_map,
)
from robustnav.envs.nav_env import (
    GOAL_RADIUS,
    MAX_STEPS,
    PHYSICS_STEPS,
    ROOM_DIAGONAL,
    NavEnv,
    action_to_cmd,
    cmd_to_action,
)
from robustnav.envs.robot import cmd_to_wheels, yaw

FORWARD = np.array([1.0, 0.0], dtype=np.float32)  # v = 0.6 m/s, w = 0
STOP = np.array([-1.0, 0.0], dtype=np.float32)  # v = 0, w = 0


def use_map(monkeypatch, start, start_yaw, goal, obstacles=()):
    """Make the env load this hand-made map, whatever map_seed it picks."""

    def fake_generate_map(seed):
        return NavMap(seed, tuple(obstacles), start, start_yaw, goal)

    monkeypatch.setattr(nav_env, "generate_map", fake_generate_map)


def run_until_done(env, action, max_steps=MAX_STEPS):
    """Repeat one action until the episode ends; return the last step's results."""
    for _ in range(max_steps):
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return obs, reward, terminated, truncated, info
    raise AssertionError("episode did not end")


# --- Spaces and API ---


def test_spaces():
    env = NavEnv()
    assert env.observation_space.shape == (43,)
    assert env.action_space.shape == (2,)
    assert np.all(env.action_space.low == -1.0) and np.all(env.action_space.high == 1.0)
    low = env.observation_space.low
    assert np.all(low[: N_RAYS + 1] == 0.0)  # lidar and distance are never negative
    assert np.all(low[N_RAYS + 1 :] == -1.0)
    assert np.all(env.observation_space.high == 1.0)


def test_gymnasium_check_env():
    check_env(NavEnv(), skip_render_check=True)


@pytest.mark.parametrize("action, v, w", [((-1, 0), 0.0, 0.0), ((1, 0), 0.6, 0.0),
                                          ((0, 1), 0.3, 2.0), ((0, -1), 0.3, -2.0)])  # fmt: skip
def test_action_to_cmd(action, v, w):
    assert action_to_cmd(np.array(action, dtype=np.float32)) == pytest.approx((v, w))


def test_step_sets_wheel_speeds():
    env = NavEnv()
    env.reset(seed=0)
    env.step(FORWARD)
    assert env.data.ctrl == pytest.approx(cmd_to_wheels(0.6, 0.0))


def test_action_is_clipped_and_stored_as_previous_action():
    env = NavEnv()
    env.reset(seed=0)
    obs, *_ = env.step(np.array([2.0, -3.0], dtype=np.float32))
    assert obs[41:43] == pytest.approx([1.0, -1.0])


# --- Reset and map selection ---


def test_reset_with_map_seed_selects_that_map():
    env = NavEnv()
    _, info = env.reset(seed=0, options={"map_seed": 7})
    assert env.nav_map == generate_map(7)
    assert info["map_seed"] == 7
    assert env.data.qpos[:2] == pytest.approx(env.nav_map.start, abs=1e-12)
    assert yaw(env.data) == pytest.approx(env.nav_map.start_yaw, abs=1e-9)


def test_map_seed_outside_the_range_raises():
    env = NavEnv(map_seeds=TRAIN_SEEDS)
    with pytest.raises(ValueError):
        env.reset(seed=0, options={"map_seed": TEST_SEEDS[0]})


def test_reset_picks_maps_from_the_range_with_np_random():
    env = NavEnv(map_seeds=VALIDATION_SEEDS)
    picked = [env.reset(seed=s)[1]["map_seed"] for s in range(20)]
    assert all(seed in VALIDATION_SEEDS for seed in picked)
    assert len(set(picked)) > 1
    # The same reset seed picks the same map, whatever happened in between
    assert env.reset(seed=3)[1]["map_seed"] == picked[3]


def test_reset_starts_a_fresh_episode():
    env = NavEnv()
    env.reset(seed=0)
    for _ in range(5):
        env.step(FORWARD)
    obs, info = env.reset(seed=1)
    assert env.steps == 0
    assert info["outcome"] is None
    assert obs[41:43] == pytest.approx([-1.0, 0.0])


# --- Observation ---


@pytest.mark.parametrize("map_seed", TRAIN_SEEDS[:5])
def test_first_lidar_reading_is_correct(map_seed):
    """The reset observation already sees the walls and obstacles: every hit
    lies on a surface and the ray is clear before it (needs mj_forward)."""
    env = NavEnv()
    obs, _ = env.reset(seed=0, options={"map_seed": map_seed})
    nav_map = env.nav_map
    x, y = nav_map.start
    ranges = obs[:N_RAYS].astype(float) * 3.0
    assert ranges.min() < 3.0  # at least one ray hits something
    for i, r in enumerate(ranges):
        angle = nav_map.start_yaw + math.radians(10 * i)
        dx, dy = math.cos(angle), math.sin(angle)
        if r < 3.0:
            # float32 observations keep about 7 digits
            assert clearance(nav_map.obstacles, x + r * dx, y + r * dy) == pytest.approx(
                0.0, abs=1e-5
            )
        ts = np.linspace(0.0, r - 0.01, 300)
        assert clearance(nav_map.obstacles, x + ts * dx, y + ts * dy).min() > 0.0


@pytest.mark.parametrize("map_seed", TRAIN_SEEDS[:5])
def test_observation_at_reset(map_seed):
    env = NavEnv()
    obs, _ = env.reset(seed=0, options={"map_seed": map_seed})
    nav_map = env.nav_map
    (x, y), (gx, gy) = nav_map.start, nav_map.goal
    error = math.atan2(gy - y, gx - x) - nav_map.start_yaw
    assert obs.dtype == np.float32
    assert obs.shape == (43,)
    assert obs[36] == pytest.approx(math.dist((x, y), (gx, gy)) / ROOM_DIAGONAL, abs=1e-6)
    assert obs[37] == pytest.approx(math.sin(error), abs=1e-6)
    assert obs[38] == pytest.approx(math.cos(error), abs=1e-6)
    assert obs[39:41] == pytest.approx([0.0, 0.0], abs=1e-6)  # at rest
    assert obs[41:43] == pytest.approx([-1.0, 0.0])  # "previous action" = stand still


def test_goal_to_the_left_gives_positive_sin(monkeypatch):
    use_map(monkeypatch, start=(0.0, 0.0), start_yaw=0.0, goal=(0.0, 3.0))
    obs, _ = NavEnv().reset(seed=0)
    assert obs[37] == pytest.approx(1.0)  # sin(+90 deg)
    assert obs[38] == pytest.approx(0.0, abs=1e-6)


def test_speed_observation_after_driving(monkeypatch):
    use_map(monkeypatch, start=(-3.0, 0.0), start_yaw=0.0, goal=(3.0, 0.0))
    env = NavEnv()
    env.reset(seed=0)
    for _ in range(10):  # 1 s at full speed: well past t90 = 0.18 s
        obs, *_ = env.step(FORWARD)
    assert obs[39] == pytest.approx(1.0, abs=0.05)  # v / 0.6
    assert obs[40] == pytest.approx(0.0, abs=0.05)  # w / 2.0


def test_lidar_noise_comes_from_np_random():
    def lidar(std, seed):
        env = NavEnv(lidar_std_m=std)
        obs, _ = env.reset(seed=seed, options={"map_seed": 0})
        return obs[:N_RAYS]

    assert np.array_equal(lidar(0.05, seed=1), lidar(0.05, seed=1))
    assert not np.array_equal(lidar(0.05, seed=1), lidar(0.05, seed=2))
    assert not np.array_equal(lidar(0.05, seed=1), lidar(0.0, seed=1))
    assert np.array_equal(lidar(0.0, seed=1), lidar(0.0, seed=2))


# --- Perturbations and info ---


def test_perturbation_is_applied_and_reported():
    env = NavEnv(friction_scale=0.4, payload_frac=0.4, lidar_std_m=0.05)
    _, info = env.reset(seed=0)
    model = env.model
    for name in ("floor", "wheel_left", "wheel_right"):
        assert model.geom(name).friction[0] == pytest.approx(0.8 * 0.4)
    assert mujoco.mj_getTotalmass(model) == pytest.approx(7.0)
    assert info["friction_scale"] == 0.4
    assert info["payload_frac"] == 0.4
    assert info["lidar_std_m"] == 0.05


def test_info_contents():
    env = NavEnv()
    _, info = env.reset(seed=0)
    for key in ("outcome", "map_seed", "friction_scale", "payload_frac", "lidar_std_m", "steps"):
        assert key in info
    _, reward, _, _, info = env.step(FORWARD)
    assert info["steps"] == 1
    assert set(info["reward_terms"]) == {"progress", "goal", "collision", "step"}
    assert reward == pytest.approx(sum(info["reward_terms"].values()))


def test_progress_term_matches_distance_change(monkeypatch):
    use_map(monkeypatch, start=(-3.0, 0.0), start_yaw=0.0, goal=(3.0, 0.0))
    env = NavEnv()
    env.reset(seed=0)
    for _ in range(5):
        before = math.dist(env.data.qpos[:2], (3.0, 0.0))
        _, _, _, _, info = env.step(FORWARD)
        after = math.dist(env.data.qpos[:2], (3.0, 0.0))
        assert info["reward_terms"]["progress"] == pytest.approx(before - after, abs=1e-12)
    assert after < 5.9  # it moved toward the goal


# --- Collision ---


def test_robot_parts_and_obstacles_are_told_apart():
    env = NavEnv()
    env.reset(seed=0)
    model = env.model
    for name in ("chassis", "caster_front", "caster_back", "wheel_left", "wheel_right"):
        assert env.robot_geoms[model.geom(name).id]
        assert not env.obstacle_geoms[model.geom(name).id]
    assert not env.robot_geoms[model.geom("floor").id]
    assert not env.obstacle_geoms[model.geom("floor").id]
    for name in ("wall_east", "obstacle_0"):
        assert env.obstacle_geoms[model.geom(name).id]
        assert not env.robot_geoms[model.geom(name).id]


def test_driving_into_a_wall_is_a_collision(monkeypatch):
    use_map(monkeypatch, start=(3.4, 0.0), start_yaw=0.0, goal=(-3.0, 0.0))
    env = NavEnv()
    env.reset(seed=0)
    _, reward, terminated, truncated, info = run_until_done(env, FORWARD, max_steps=30)
    assert terminated and not truncated
    assert info["outcome"] == "collision"
    assert info["reward_terms"]["collision"] == -10.0
    assert info["reward_terms"]["goal"] == 0.0


def test_driving_into_an_obstacle_is_a_collision(monkeypatch):
    box = Obstacle("box", 1.0, 0.0, 0.3)
    use_map(monkeypatch, start=(0.0, 0.0), start_yaw=0.0, goal=(-3.0, 0.0), obstacles=[box])
    env = NavEnv()
    env.reset(seed=0)
    _, _, terminated, _, info = run_until_done(env, FORWARD, max_steps=30)
    assert terminated
    assert info["outcome"] == "collision"
    assert env.data.qpos[0] < 1.0 - 0.3  # stopped at the box, not through it


def test_floor_contact_is_not_a_collision(monkeypatch):
    use_map(monkeypatch, start=(0.0, 0.0), start_yaw=0.0, goal=(3.0, 0.0))
    env = NavEnv()
    env.reset(seed=0)
    for _ in range(20):
        _, _, terminated, truncated, info = env.step(STOP)
        assert not terminated and not truncated
        assert info["outcome"] is None
    assert env.data.ncon > 0  # wheels and casters do touch the floor


def test_collision_is_checked_at_every_physics_step(monkeypatch):
    calls = []

    def collided_on_tenth_call(data, robot_geoms, obstacle_geoms):
        calls.append(data.time)
        return len(calls) == 10

    env = NavEnv()
    env.reset(seed=0)
    monkeypatch.setattr(nav_env, "robot_collided", collided_on_tenth_call)
    _, _, terminated, _, info = env.step(STOP)
    assert terminated
    assert info["outcome"] == "collision"
    assert len(calls) == 10  # the step stops at the first collision
    assert env.data.time == pytest.approx(10 * env.model.opt.timestep)


def test_one_step_checks_every_physics_step_and_the_end_state(monkeypatch):
    calls = []

    def never(data, robot_geoms, obstacle_geoms):
        calls.append(data.time)
        return False

    env = NavEnv()
    env.reset(seed=0)
    monkeypatch.setattr(nav_env, "robot_collided", never)
    env.step(STOP)
    # After each of the 20 physics steps, plus once more after mj_forward on the end state
    assert len(calls) == PHYSICS_STEPS + 1


# --- Goal, collision winning, truncation ---


def test_reaching_the_goal(monkeypatch):
    use_map(monkeypatch, start=(0.0, 0.0), start_yaw=0.0, goal=(1.0, 0.0))
    env = NavEnv()
    env.reset(seed=0)
    _, _, terminated, truncated, info = run_until_done(env, FORWARD, max_steps=30)
    assert terminated and not truncated
    assert info["outcome"] == "goal"
    assert info["reward_terms"]["goal"] == 10.0
    assert math.dist(env.data.qpos[:2], (1.0, 0.0)) < GOAL_RADIUS


def test_collision_wins_when_goal_is_reached_in_the_same_step(monkeypatch):
    use_map(monkeypatch, start=(0.0, 0.0), start_yaw=0.0, goal=(0.0, 0.0))  # already at goal
    monkeypatch.setattr(nav_env, "robot_collided", lambda data, robot, obstacles: True)
    env = NavEnv()
    env.reset(seed=0)
    _, reward, terminated, truncated, info = env.step(STOP)
    assert terminated and not truncated
    assert info["outcome"] == "collision"
    assert info["reward_terms"]["goal"] == 0.0
    assert info["reward_terms"]["collision"] == -10.0


def test_truncated_after_400_steps(monkeypatch):
    use_map(monkeypatch, start=(0.0, 0.0), start_yaw=0.0, goal=(3.0, 0.0))
    env = NavEnv()
    env.reset(seed=0)
    for step in range(1, MAX_STEPS + 1):
        _, _, terminated, truncated, info = env.step(STOP)
        assert not terminated
        assert truncated == (step == MAX_STEPS)
    assert info["outcome"] == "timeout"
    assert info["steps"] == 400


def test_terminating_on_step_400_is_not_truncated(monkeypatch):
    use_map(monkeypatch, start=(0.0, 0.0), start_yaw=0.0, goal=(3.0, 0.0))
    env = NavEnv()
    env.reset(seed=0)
    # Collide only during the 400th step (env.steps counts finished steps)
    monkeypatch.setattr(
        nav_env, "robot_collided", lambda data, robot, obstacles: env.steps == MAX_STEPS - 1
    )
    for _ in range(MAX_STEPS - 1):
        env.step(STOP)
    _, _, terminated, truncated, info = env.step(STOP)
    assert terminated and not truncated
    assert info["outcome"] == "collision"


# --- Determinism ---


def test_same_seed_and_actions_give_the_same_trajectory():
    def rollout(seed):
        env = NavEnv(friction_scale=0.7, payload_frac=0.1, lidar_std_m=0.02)
        env.action_space.seed(123)
        obs, _ = env.reset(seed=seed)
        observations, rewards = [obs], []
        for _ in range(50):
            obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
            observations.append(obs)
            rewards.append(reward)
            if terminated or truncated:
                break
        return np.array(observations), rewards

    obs_a, rewards_a = rollout(seed=5)
    obs_b, rewards_b = rollout(seed=5)
    obs_c, _ = rollout(seed=6)
    assert np.array_equal(obs_a, obs_b)
    assert rewards_a == rewards_b
    assert not np.array_equal(obs_a[0], obs_c[0])


# --- Command to action and privileged information ---


@pytest.mark.parametrize("v, w", [(0.0, 0.0), (0.6, 0.0), (0.3, 2.0), (0.15, -1.2)])
def test_cmd_to_action_inverts_action_to_cmd(v, w):
    action = cmd_to_action(v, w)
    assert action.dtype == np.float32
    assert action_to_cmd(action) == pytest.approx((v, w), abs=1e-6)


def test_cmd_to_action_clips_to_the_action_space():
    assert cmd_to_action(1.0, 5.0) == pytest.approx([1.0, 1.0])
    assert cmd_to_action(-0.1, -5.0) == pytest.approx([-1.0, -1.0])


def test_privileged_info_gives_the_true_pose_and_the_map():
    env = NavEnv()
    obs, _ = env.reset(seed=0, options={"map_seed": 3})
    for _ in range(5):
        obs, *_ = env.step(FORWARD)
    (x, y, heading), nav_map = env.privileged_info()
    assert (x, y) == (env.data.qpos[0], env.data.qpos[1])
    assert heading == yaw(env.data)
    assert nav_map == generate_map(3)
    # Plain numbers, not views into the simulation state
    assert all(type(value) is float for value in (x, y, heading))
    # Asking for it changes nothing, and the observation does not contain it
    assert obs.shape == (43,)
    assert np.array_equal(env.privileged_info()[0], (x, y, heading))
