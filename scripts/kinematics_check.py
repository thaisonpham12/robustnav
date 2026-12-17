"""Measure the robot response table of PROJECT.md section 2.3 and save it as CSV.

Usage:  python scripts/kinematics_check.py
Output: a table on screen (measured vs reference) and results/kinematics.csv
"""

import csv
import math
import subprocess
from pathlib import Path

import mujoco

from robustnav.envs.perturb import Perturbation
from robustnav.envs.robot import cmd_to_wheels, drive, forward_speed, load_model, yaw

SETTLE_S = 0.5  # stand still with command (0, 0) before every measurement
MAX_WAIT_S = 5.0  # give up (return nan) if a threshold is never crossed
CSV_PATH = Path(__file__).resolve().parent.parent / "results" / "kinematics.csv"

# (name, friction_scale, payload_frac) for each row of the table in 2.3
CONDITIONS = [
    ("nominal", 1.0, 0.0),
    ("friction x0.7", 0.7, 0.0),
    ("friction x0.4", 0.4, 0.0),
    ("friction x0.2", 0.2, 0.0),
    ("friction x1.6", 1.6, 0.0),
    ("payload +20%", 1.0, 0.2),
    ("payload +40%", 1.0, 0.4),
    ("friction x0.2 + payload +40%", 0.2, 0.4),
]

# Reference values from PROJECT.md 2.3: (t90 s, stop distance cm, turn rate rad/s).
# Used only for the comparison printout, never to change the model.
REFERENCE = {
    "nominal": (0.180, 5.5, 1.48),
    "friction x0.7": (0.180, 5.5, 1.77),
    "friction x0.4": (0.280, 8.6, 1.87),
    "friction x0.2": (0.445, 14.4, 1.98),
    "friction x1.6": (0.180, 5.5, 1.08),
    "payload +20%": (0.215, 6.6, 1.42),
    "payload +40%": (0.250, 7.7, 1.37),
    "friction x0.2 + payload +40%": (0.485, 14.5, 1.96),
}


def settled_sim(friction_scale, payload_frac):
    """New model with the perturbation applied, after 0.5 s standing still."""
    model = load_model()
    Perturbation(model).apply(friction_scale, payload_frac)
    data = mujoco.MjData(model)
    drive(model, data, 0.0, 0.0, SETTLE_S)
    return model, data


def measure_t90(friction_scale=1.0, payload_frac=0.0):
    """Seconds from command (0.6, 0) to the first step with forward speed >= 0.54 m/s."""
    model, data = settled_sim(friction_scale, payload_frac)
    dt = model.opt.timestep
    data.ctrl[:] = cmd_to_wheels(0.6, 0.0)
    for step in range(1, round(MAX_WAIT_S / dt) + 1):
        mujoco.mj_step(model, data)
        if forward_speed(data) >= 0.54:
            return step * dt
    return math.nan


def measure_stop_distance(friction_scale=1.0, payload_frac=0.0):
    """Metres travelled after command (0, 0), following 2 s at (0.6, 0).

    Ends at the first step where |forward speed| < 5 mm/s. The distance is
    projected onto the heading at the moment the stop command was sent.
    """
    model, data = settled_sim(friction_scale, payload_frac)
    dt = model.opt.timestep
    drive(model, data, 0.6, 0.0, 2.0)
    x0, y0, heading = data.qpos[0], data.qpos[1], yaw(data)
    data.ctrl[:] = cmd_to_wheels(0.0, 0.0)
    for _ in range(round(MAX_WAIT_S / dt)):
        mujoco.mj_step(model, data)
        if abs(forward_speed(data)) < 0.005:
            return (data.qpos[0] - x0) * math.cos(heading) + (data.qpos[1] - y0) * math.sin(heading)
    return math.nan


def measure_turn_rate(friction_scale=1.0, payload_frac=0.0):
    """Mean yaw rate in rad/s under command (0.6, 2.0): skip 1 s, average the next 1 s.

    For a free joint, qvel[5] is the angular velocity about the chassis z axis;
    on a flat floor that is the yaw rate.
    """
    model, data = settled_sim(friction_scale, payload_frac)
    drive(model, data, 0.6, 2.0, 1.0)
    rates = []
    for _ in range(round(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        rates.append(data.qvel[5])
    return sum(rates) / len(rates)


def git_commit():
    """Current commit, with '-dirty' if there are uncommitted changes."""
    try:
        result = subprocess.run(
            ["git", "describe", "--always", "--dirty"], capture_output=True, text=True, check=True
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def percent_diff(measured, reference):
    return 100 * (measured - reference) / reference


def main():
    commit = git_commit()
    rows = []
    for name, friction_scale, payload_frac in CONDITIONS:
        t90 = measure_t90(friction_scale, payload_frac)
        stop = measure_stop_distance(friction_scale, payload_frac)
        turn = measure_turn_rate(friction_scale, payload_frac)
        rows.append(
            {
                "condition": name,
                "friction_scale": friction_scale,
                "payload_frac": payload_frac,
                "t90_s": round(t90, 3),
                "stop_distance_cm": round(100 * stop, 2),
                "turn_rate_rad_s": round(turn, 3),
                "mujoco_version": mujoco.__version__,
                "git_commit": commit,
            }
        )

    CSV_PATH.parent.mkdir(exist_ok=True)
    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"MuJoCo {mujoco.__version__}, commit {commit}")
    print("Measured (reference from PROJECT.md 2.3, difference). * marks |difference| > 5%.")
    header = f"{'condition':30s} {'t90 (s)':>24s} {'stop (cm)':>22s} {'turn (rad/s)':>24s}"
    print(header)
    print("-" * len(header))
    for row in rows:
        cells = []
        for key, ref, fmt in zip(
            ("t90_s", "stop_distance_cm", "turn_rate_rad_s"),
            REFERENCE[row["condition"]],
            (".3f", ".1f", ".2f"),
            strict=True,
        ):
            diff = percent_diff(row[key], ref)
            flag = "*" if abs(diff) > 5 else " "
            cells.append(f"{row[key]:{fmt}} ({ref:{fmt}}, {diff:+5.1f}%){flag}")
        print(f"{row['condition']:30s} {cells[0]:>24s} {cells[1]:>22s} {cells[2]:>24s}")
    print(f"\nSaved {CSV_PATH}")


if __name__ == "__main__":
    main()
