"""Path follower for A* + PID (PROJECT.md section 4.1)."""

import math

import numpy as np
import pytest

from robustnav.control.follower import DT, LOOKAHEAD, SLOW_RADIUS, Follower
from robustnav.envs import nav_env
from robustnav.envs.maps import TRAIN_SEEDS, NavMap, Obstacle, clearance, generate_map
from robustnav.envs.nav_env import PHYSICS_STEPS, NavEnv, action_to_cmd

Y = 0.05  # a row of cell centers, so the planned path is exactly straight


def straight_map(goal=(3.0, Y), obstacles=()):
    """Start (-3, Y) facing +x; the path runs along y = Y."""
    return NavMap(0, tuple(obstacles), (-3.0, Y), 0.0, goal)


def test_dt_matches_the_env_control_period():
    env = NavEnv()
    env.reset(seed=0)
    assert env.model.opt.timestep * PHYSICS_STEPS == pytest.approx(DT)


# --- Planning ---


@pytest.mark.parametrize("seed", TRAIN_SEEDS[:5])
def test_plan_runs_from_start_to_goal_through_clear_cells(seed):
    nav_map = generate_map(seed)
    path = Follower().plan(nav_map)
    assert tuple(path[0]) == nav_map.start
    assert tuple(path[-1]) == nav_map.goal
    # Every point between the ends is a free cell center on the inflated grid
    assert clearance(nav_map.obstacles, path[1:-1, 0], path[1:-1, 1]).min() >= 0.25
    steps = np.hypot(*np.diff(path, axis=0).T)
    assert steps.max() < 0.25  # points are close together


def test_plan_returns_none_without_a_path():
    wall = [Obstacle("box", 0.0, y, 0.5) for y in (-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5)]
    assert Follower().plan(straight_map(obstacles=wall)) is None


# --- Lookahead target ---


def test_target_is_about_lookahead_ahead_on_a_straight_path():
    follower = Follower()
    follower.plan(straight_map())
    tx, ty = follower.target(-3.0, Y)
    distance = math.dist((tx, ty), (-3.0, Y))
    assert LOOKAHEAD <= distance < LOOKAHEAD + 0.1
    assert ty == pytest.approx(Y)  # on the path


def test_target_is_the_goal_near_the_end():
    follower = Follower()
    follower.plan(straight_map())
    assert tuple(follower.target(2.8, Y)) == (3.0, Y)


def test_target_never_moves_back_along_the_path():
    follower = Follower()
    follower.plan(straight_map())
    follower.target(1.0, Y)  # the robot has passed x = 1
    tx, _ = follower.target(-3.0, Y)  # pose jumps back to the start
    # The target stays at the point that was closest at x = 1 (cell center
    # 0.95), not near the start
    assert tx == pytest.approx(0.95)


# --- Command ---


def test_full_speed_when_heading_at_the_target():
    follower = Follower()
    follower.plan(straight_map())
    action = follower.act(-3.0, Y, 0.0)
    v, w = action_to_cmd(action)
    assert v == pytest.approx(0.6, abs=1e-6)
    assert w == pytest.approx(0.0, abs=1e-6)


def test_turns_in_place_when_the_target_is_behind():
    follower = Follower()
    follower.plan(straight_map())
    v, w = action_to_cmd(follower.act(-3.0, Y, math.pi))  # facing away
    assert v == pytest.approx(0.0, abs=1e-6)  # cos(error) < 0
    assert w != 0.0


def test_speed_follows_cos_of_heading_error():
    follower = Follower()
    follower.plan(straight_map())
    error = 0.6  # rad: heading 0.6 rad to the right of the target, which lies along +x
    v, w = action_to_cmd(follower.act(-3.0, Y, -error))
    assert v == pytest.approx(0.6 * math.cos(error), abs=1e-6)
    assert w > 0.0  # target is to the left: turn left


def test_slows_down_near_the_goal():
    follower = Follower()
    follower.plan(straight_map())
    distance = SLOW_RADIUS / 2
    v, _ = action_to_cmd(follower.act(3.0 - distance, Y, 0.0))
    assert v == pytest.approx(0.6 * distance / SLOW_RADIUS, abs=1e-6)


def test_action_is_in_range_and_float32():
    follower = Follower()
    follower.plan(generate_map(0))
    for x, y, heading in [(0.0, 0.0, 0.0), (1.0, -2.0, 3.0), (-3.0, 3.0, -2.0)]:
        action = follower.act(x, y, heading)
        assert action.dtype == np.float32
        assert np.all(action >= -1.0) and np.all(action <= 1.0)


# --- Closed loop in NavEnv ---


def drive(monkeypatch, nav_map):
    monkeypatch.setattr(nav_env, "generate_map", lambda seed: nav_map)
    env = NavEnv()
    env.reset(seed=0)
    pose, privileged_map = env.privileged_info()
    follower = Follower()
    follower.plan(privileged_map)
    while True:
        _, _, terminated, truncated, info = env.step(follower.act(*pose))
        pose, _ = env.privileged_info()
        if terminated or truncated:
            return info


def test_reaches_the_goal_in_an_empty_room(monkeypatch):
    assert drive(monkeypatch, straight_map())["outcome"] == "goal"


def test_reaches_a_goal_behind_the_robot(monkeypatch):
    nav_map = NavMap(0, (), (2.0, Y), 0.0, (-2.0, 1.0))
    assert drive(monkeypatch, nav_map)["outcome"] == "goal"


def test_drives_around_a_box(monkeypatch):
    box = Obstacle("box", 0.0, Y, 0.5)
    assert drive(monkeypatch, straight_map(obstacles=[box]))["outcome"] == "goal"
