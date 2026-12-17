"""Run A* + PID on training maps 0-9 in nominal conditions (C0).

Writes:
- results/classical_train.csv: one row per episode, with the columns of
  PROJECT.md section 6 plus planned_length_m and min_clearance_m (smallest
  distance from the chassis center to a wall or obstacle along the driven path;
  the chassis radius is 0.18 m).
- results/classical_train/map_<seed>.svg: planned path (blue, dashed) and
  driven path (coloured by outcome), seen from above.

The controller uses the default gains in follower.py; nothing is tuned here.
Uses training maps only.

Usage: python scripts/run_classical.py
"""

import csv
import math
from pathlib import Path

import numpy as np
import topdown_svg as svg
from kinematics_check import git_commit

from robustnav.control.follower import Follower
from robustnav.envs.maps import TRAIN_SEEDS, clearance
from robustnav.envs.nav_env import GOAL_RADIUS, NavEnv

RESULTS = Path(__file__).resolve().parent.parent / "results"
MAP_SEEDS = list(TRAIN_SEEDS[:10])
DT = 0.1  # s per env step
OUTCOME_COLOR = {"goal": "green", "collision": "red", "timeout": "#666666"}


def polyline(points, color, extra=""):
    coords = " ".join(f"{cx:.1f},{cy:.1f}" for cx, cy in (svg.px(x, y) for x, y in points))
    return f'<polyline points="{coords}" fill="none" stroke="{color}" {extra}/>'


def draw_episode(path_file, nav_map, planned, driven, row):
    parts = svg.room_and_obstacles(nav_map)
    gx, gy = svg.px(*nav_map.goal)
    parts.append(
        f'<circle cx="{gx}" cy="{gy}" r="{GOAL_RADIUS * svg.SCALE}" fill="none" '
        f'stroke="green" stroke-dasharray="4 3"/>'
    )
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
    parts.append(polyline(planned, "blue", 'stroke-width="1.5" stroke-dasharray="6 4"'))
    color = OUTCOME_COLOR[row["outcome"]]
    parts.append(polyline(driven, color, 'stroke-width="2"'))
    ex, ey = svg.px(*driven[-1])
    parts.append(
        f'<circle cx="{ex}" cy="{ey}" r="{svg.ROBOT_RADIUS * svg.SCALE}" fill="none" '
        f'stroke="{color}" stroke-width="2"/>'
    )
    parts.append(
        svg.caption(
            f"train map {row['map_seed']}, A* + PID, C0: {row['outcome']} after "
            f"{row['steps']} steps. Blue dashed = plan; robot outline at the end."
        )
    )
    svg.write(path_file, parts)


def main():
    env = NavEnv(map_seeds=TRAIN_SEEDS)
    follower = Follower()
    commit = git_commit()
    rows = []
    for map_seed in MAP_SEEDS:
        env.reset(seed=map_seed, options={"map_seed": map_seed})
        pose, nav_map = env.privileged_info()
        planned = follower.plan(nav_map)
        driven = [pose[:2]]
        while True:
            _, _, terminated, truncated, info = env.step(follower.act(*pose))
            pose, _ = env.privileged_info()
            driven.append(pose[:2])
            if terminated or truncated:
                break

        driven_xy = np.array(driven)
        row = {
            "method": "astar_pid",
            "train_seed": "",
            "condition": "C0",
            "friction_scale": info["friction_scale"],
            "payload_frac": info["payload_frac"],
            "lidar_std_m": info["lidar_std_m"],
            "map_seed": map_seed,
            "outcome": info["outcome"],
            "steps": info["steps"],
            "time_s": round(info["steps"] * DT, 1),
            "path_length_m": float(np.hypot(*np.diff(driven_xy, axis=0).T).sum()),
            "git_commit": commit,
            "planned_length_m": float(np.hypot(*np.diff(planned, axis=0).T).sum()),
            "min_clearance_m": float(
                clearance(nav_map.obstacles, driven_xy[:, 0], driven_xy[:, 1]).min()
            ),
        }
        rows.append(row)
        draw_episode(
            RESULTS / "classical_train" / f"map_{map_seed}.svg", nav_map, planned, driven, row
        )

    with open(RESULTS / "classical_train.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in row.items()})

    print(
        f"{'map':>4} {'outcome':>9} {'steps':>5} {'driven_m':>8} {'planned_m':>9} {'min_clr_m':>9}"
    )
    for row in rows:
        print(
            f"{row['map_seed']:4d} {row['outcome']:>9} {row['steps']:5d} "
            f"{row['path_length_m']:8.2f} {row['planned_length_m']:9.2f} "
            f"{row['min_clearance_m']:9.3f}"
        )
    successes = sum(row["outcome"] == "goal" for row in rows)
    print(f"\nsuccess: {successes}/{len(rows)}   commit: {commit}")


if __name__ == "__main__":
    main()
