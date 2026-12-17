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

from robustnav.envs.lidar import MAX_RANGE, RAY_ANGLES, scan
from robustnav.envs.maps import ROOM_HALF, TRAIN_SEEDS, generate_map
from robustnav.envs.scene import build_scene

OUT = Path(__file__).resolve().parent.parent / "results" / "lidar_rays.svg"
SCALE = 60  # pixels per metre
MARGIN = 20  # pixels
ROBOT_RADIUS = 0.18  # m


def px(x, y):
    """World (x, y) in m to SVG pixels. SVG y grows downward, so flip it."""
    return MARGIN + (x + ROOM_HALF) * SCALE, MARGIN + (ROOM_HALF - y) * SCALE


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

    size = 2 * ROOM_HALF * SCALE + 2 * MARGIN
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size + 40}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<rect x="{MARGIN}" y="{MARGIN}" width="{size - 2 * MARGIN}" '
        f'height="{size - 2 * MARGIN}" fill="none" stroke="black" stroke-width="3"/>',
    ]
    for ob in nav_map.obstacles:
        cx, cy = px(ob.x, ob.y)
        r = ob.size * SCALE
        if ob.kind == "circle":
            parts.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#d0743c"/>')
        else:
            parts.append(
                f'<rect x="{cx - r}" y="{cy - r}" width="{2 * r}" height="{2 * r}" fill="#d0743c"/>'
            )

    sx, sy = px(x0, y0)
    for i, (r, angle) in enumerate(zip(ranges, heading + RAY_ANGLES, strict=True)):
        ex, ey = px(x0 + r * math.cos(angle), y0 + r * math.sin(angle))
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
        f'<circle cx="{sx}" cy="{sy}" r="{ROBOT_RADIUS * SCALE}" fill="none" stroke="black"/>'
    )
    gx, gy = px(*nav_map.goal)
    parts.append(f'<circle cx="{gx}" cy="{gy}" r="6" fill="green"/>')
    hits = int((ranges < MAX_RANGE).sum())
    parts.append(
        f'<text x="{MARGIN}" y="{size + 25}" font-family="sans-serif" font-size="14">'
        f"train map {seed}: start ({x0:.2f}, {y0:.2f}), heading {math.degrees(heading):.0f} deg, "
        f"{hits}/{len(ranges)} rays hit. Blue = ray 0, green = goal.</text>"
    )
    parts.append("</svg>")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    for i, r in enumerate(ranges):
        print(f"ray {i:2d} ({math.degrees(RAY_ANGLES[i]):5.1f} deg): {r:.3f} m")


if __name__ == "__main__":
    main()
