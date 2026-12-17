# Research log

One entry per experiment. Template:

```markdown
## YYYY-MM-DD: <experiment name>
- Hypothesis:
- Change (one change only):
- Command / config / commit:
- Result (numbers, link to figures):
- Interpretation:
- Next step:
```

## 2026-12-17: Kinematics check of the robot model (PROJECT.md 2.3)
- Hypothesis: the model built from PROJECT.md 2.2 reproduces the reference table in 2.3 within 5%.
- Change (one change only): none; first measurement of robot.xml with perturb.py.
- Command / config / commit: `python scripts/kinematics_check.py`, commit 7f01b6a, MuJoCo 4.1.0.
- Result (numbers, link to figures): [results/kinematics.csv](results/kinematics.csv)

  | Condition | t90 (s) | Stop (cm) | Turn (rad/s) |
  |---|---|---|---|
  | nominal | 0.180 | 5.47 | 1.472 |
  | friction x0.7 | 0.180 | 5.48 | 1.712 |
  | friction x0.4 | 0.280 | 8.58 | 1.868 |
  | friction x0.2 | 0.445 | 14.40 | 1.973 |
  | friction x1.6 | 0.180 | 5.47 | 1.100 |
  | payload +20% | 0.215 | 6.56 | 1.364 |
  | payload +40% | 0.250 | 7.65 | 1.355 |
  | friction x0.2 + payload +40% | 0.485 | 14.42 | 1.955 |

- Interpretation: every value is within 5% of the reference. t90 matches exactly in all rows.
  The largest differences are in turn rate: payload +20% (-3.9%) and friction x0.7 (-3.3%).
  The three trend tests in 2.3 pass: stop distance at x0.2 is 2.6x nominal, +40% payload
  raises t90 from 0.180 to 0.250 s, and the robot reaches 0.54 m/s at nominal.
- Next step: Phase 1 is done once CI is green on this branch. Then Phase 2 (environment).

## 2026-12-17: Straight-line clearance on validation maps
- Hypothesis: none; a first measure of map difficulty before Phase 3.
- Change (one change only): none; first measurement of the map generator after the bias fix.
- Command / config / commit: `python scripts/map_stats.py`, commit 7848413, `n_obstacles=(6, 12)`. Validation seeds 10000-10049 only.
- Result (numbers, link to figures): 23/50 validation maps (46%) have a straight line from start to goal with clearance >= 0.18 m (robot radius).
- Interpretation: about half of the validation maps could be solved without avoiding any obstacle. The straight-to-goal baseline in Phase 3 (PROJECT.md 4.5) will show how many are solved in practice.
- Next step: decide map difficulty on validation in Phase 3, before PPO training.
