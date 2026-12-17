# RobustNav

Compares A* + PID, PPO, and PPO with domain randomization for a differential-drive
robot in MuJoCo under unseen friction, payload, and lidar noise.

Work in progress. See [docs/PROJECT.md](docs/PROJECT.md) for the specification.

## Setup

Requires Python 3.12.

```
python -m venv .venv
.venv/Scripts/activate        # Windows; on Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check .
ruff format --check .
```
