"""Share of validation maps where driving straight from start to goal stays clear.

A map counts as "straight-line clear" if every point on the segment from start
to goal is at least ROBOT_RADIUS from walls and obstacles, so the robot body
would not touch anything. Uses validation seeds only: never test maps.

Usage:  python scripts/map_stats.py
"""

from robustnav.envs.maps import VALIDATION_SEEDS, generate_map, segment_clearance

ROBOT_RADIUS = 0.18  # m, PROJECT.md 2.2


def main():
    clear_seeds = []
    for seed in VALIDATION_SEEDS:
        m = generate_map(seed)
        if segment_clearance(m.obstacles, m.start, m.goal) >= ROBOT_RADIUS:
            clear_seeds.append(seed)
    n, total = len(clear_seeds), len(VALIDATION_SEEDS)
    print(f"Validation maps {VALIDATION_SEEDS.start}-{VALIDATION_SEEDS.stop - 1}")
    print(f"Straight line start -> goal keeps clearance >= {ROBOT_RADIUS} m:")
    print(f"  {n}/{total} maps ({100 * n / total:.0f}%)")


if __name__ == "__main__":
    main()
