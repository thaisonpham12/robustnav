"""Draw the lidar rays on one training map, seen from above, as an SVG file.

Writes results/lidar_rays.svg. The SVG is written by hand, so no plotting
library is needed. Red rays hit a wall or obstacle; grey rays hit nothing
within 3 m. Ray 0 (forward) is blue. Uses a training map, never a test map.

Usage: python scripts/plot_lidar.py [map_seed]
"""

import math
import sys
from pathlib import Path

import mujoco
import topdown_svg as svg

from robustnav.envs.lidar import MAX_RANGE, RAY_ANGLES, scan
from robustnav.envs.maps import TRAIN_SEEDS, generate_map
from robustnav.envs.scene import build_scene

OUT = Path(__file__).resolve().parent.parent / "results" / "lidar_rays.svg"


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else TRAIN_SEEDS[0]
    if seed not in TRAIN_SEEDS:
        raise SystemExit(f"use a training seed (0-999), got {seed}")
    nav_map = generate_map(seed)
    model = build_scene(nav_map)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ranges = scan(model, data)
    x0, y0 = nav_map.start
    heading = nav_map.start_yaw

    parts = svg.room_and_obstacles(nav_map)

    sx, sy = svg.px(x0, y0)
    for i, (r, angle) in enumerate(zip(ranges, heading + RAY_ANGLES, strict=True)):
        ex, ey = svg.px(x0 + r * math.cos(angle), y0 + r * math.sin(angle))
        if i == 0:
            color, width = "blue", 2.5
        elif r < MAX_RANGE:
            color, width = "red", 1
        else:
            color, width = "#999999", 1
        parts.append(
            f'<line x1="{sx}" y1="{sy}" x2="{ex}" y2="{ey}" stroke="{color}" '
            f'stroke-width="{width}"/>'
        )
        if r < MAX_RANGE:
            parts.append(f'<circle cx="{ex}" cy="{ey}" r="2.5" fill="{color}"/>')

    parts.append(
        f'<circle cx="{sx}" cy="{sy}" r="{svg.ROBOT_RADIUS * svg.SCALE}" fill="none" '
        f'stroke="black"/>'
    )
    gx, gy = svg.px(*nav_map.goal)
    parts.append(f'<circle cx="{gx}" cy="{gy}" r="6" fill="green"/>')
    hits = int((ranges < MAX_RANGE).sum())
    parts.append(
        svg.caption(
            f"train map {seed}: start ({x0:.2f}, {y0:.2f}), "
            f"heading {math.degrees(heading):.0f} deg, "
            f"{hits}/{len(ranges)} rays hit. Blue = ray 0, green = goal."
        )
    )
    svg.write(OUT, parts)
    print(f"wrote {OUT}")
    for i, r in enumerate(ranges):
        print(f"ray {i:2d} ({math.degrees(RAY_ANGLES[i]):5.1f} deg): {r:.3f} m")


if __name__ == "__main__":
    main()
