# RobustNav
Goal: compare A*+PID, PPO, and PPO + domain randomization for a
differential-drive robot in MuJoCo under unseen friction, payload, sensor noise.

Read docs/PROJECT.md before planning.

## Stack
Python 3.12, MuJoCo, Gymnasium, Stable-Baselines3, pytest, ruff

## Rules
- I must be able to explain every line. Prefer simple code.
- I write the first version of astar.py and pid.py myself. Review, do not rewrite.
- One small feature per branch. Run pytest and ruff before each commit.
- Every random process takes an explicit seed.
- Never use test maps for tuning.
- Never invent results. Report only numbers produced by scripts.
- Ask before adding a dependency.