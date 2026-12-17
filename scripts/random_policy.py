"""Run a random policy on a few training maps and record every episode.

Writes:
- results/random_policy.csv: one row per episode with the outcome and the sum
  of each reward term over the episode.
- results/random_policy/map_<seed>.svg: the path seen from above.

Also prints the mean reset time and the env steps per second. Actions come
from the action space seeded with ACTION_SEED, so the run repeats exactly.
Uses training maps only.

Usage: python scripts/random_policy.py
"""

import csv
import math
import time
from pathlib import Path

import topdown_svg as svg
from kinematics_check import git_commit

from robustnav.envs.maps import TRAIN_SEEDS
from robustnav.envs.nav_env import GOAL_RADIUS, PHYSICS_STEPS, NavEnv

RESULTS = Path(__file__).resolve().parent.parent / "results"
MAP_SEEDS = list(TRAIN_SEEDS[:5])
ACTION_SEED = 0
TERMS = ("progress", "goal", "collision", "step")
OUTCOME_COLOR = {"goal": "green", "collision": "red", "timeout": "#666666"}


def draw_episode(path_file, nav_map, path, row):
    """Top-down SVG of one episode: start pose, path, end point and goal."""
    parts = svg.room_and_obstacles(nav_map)
    gx, gy = svg.px(*nav_map.goal)
    parts.append(
        f'<circle cx="{gx}" cy="{gy}" r="{GOAL_RADIUS * svg.SCALE}" fill="none" '
        f'stroke="green" stroke-dasharray="4 3"/>'
    )
    parts.append(f'<circle cx="{gx}" cy="{gy}" r="4" fill="green"/>')
    # Start: robot outline and a heading line
    x0, y0 = nav_map.start
    sx, sy = svg.px(x0, y0)
    hx, hy = svg.px(
        x0 + 2 * svg.ROBOT_RADIUS * math.cos(nav_map.start_yaw),
        y0 + 2 * svg.ROBOT_RADIUS * math.sin(nav_map.start_yaw),
    )
    parts.append(
        f'<circle cx="{sx}" cy="{sy}" r="{svg.ROBOT_RADIUS * svg.SCALE}" fill="none" '
        f'stroke="black"/>'
    )
    parts.append(f'<line x1="{sx}" y1="{sy}" x2="{hx}" y2="{hy}" stroke="black"/>')
    # Path of the chassis center, one point per env step
    points = " ".join(f"{cx:.1f},{cy:.1f}" for cx, cy in (svg.px(x, y) for x, y in path))
    color = OUTCOME_COLOR[row["outcome"]]
    parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
    ex, ey = svg.px(*path[-1])
    parts.append(f'<circle cx="{ex}" cy="{ey}" r="4" fill="{color}"/>')
    parts.append(
        svg.caption(
            f"train map {row['map_seed']}, random policy: {row['outcome']} after "
            f"{row['steps']} steps, return {row['return']:.2f}. Green = goal."
        )
    )
    svg.write(path_file, parts)


def main():
    env = NavEnv(map_seeds=TRAIN_SEEDS)
    env.action_space.seed(ACTION_SEED)
    commit = git_commit()
    rows = []
    reset_times = []
    step_seconds = 0.0
    n_steps = 0

    for episode, map_seed in enumerate(MAP_SEEDS):
        start = time.perf_counter()
        env.reset(seed=episode, options={"map_seed": map_seed})
        reset_times.append(time.perf_counter() - start)

        path = [(float(env.data.qpos[0]), float(env.data.qpos[1]))]
        totals = dict.fromkeys(TERMS, 0.0)
        episode_return = 0.0
        while True:
            action = env.action_space.sample()
            start = time.perf_counter()
            _, reward, terminated, truncated, info = env.step(action)
            step_seconds += time.perf_counter() - start
            n_steps += 1
            episode_return += reward
            for term in TERMS:
                totals[term] += info["reward_terms"][term]
            path.append((float(env.data.qpos[0]), float(env.data.qpos[1])))
            if terminated or truncated:
                break

        row = {
            "episode": episode,
            "map_seed": map_seed,
            "action_seed": ACTION_SEED,
            "outcome": info["outcome"],
            "steps": info["steps"],
            "return": episode_return,
            **totals,
            "git_commit": commit,
        }
        rows.append(row)
        draw_episode(RESULTS / "random_policy" / f"map_{map_seed}.svg", env.nav_map, path, row)

    with open(RESULTS / "random_policy.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in row.items()})

    print(
        f"{'map':>4} {'outcome':>9} {'steps':>5} {'return':>8} "
        + " ".join(f"{t:>9}" for t in TERMS)
    )
    for row in rows:
        terms = " ".join(f"{row[t]:9.3f}" for t in TERMS)
        print(
            f"{row['map_seed']:4d} {row['outcome']:>9} {row['steps']:5d} {row['return']:8.3f} "
            + terms
        )
    mean_reset_ms = 1000 * sum(reset_times) / len(reset_times)
    print(
        f"\nreset: mean {mean_reset_ms:.1f} ms over {len(reset_times)} resets "
        f"(min {1000 * min(reset_times):.1f}, max {1000 * max(reset_times):.1f})"
    )
    print(
        f"step: {n_steps / step_seconds:.0f} env steps/s over {n_steps} steps "
        f"({PHYSICS_STEPS} physics steps each), resets excluded"
    )
    print(f"commit: {commit}")


if __name__ == "__main__":
    main()
