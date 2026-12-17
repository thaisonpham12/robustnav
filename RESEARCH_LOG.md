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

## 2026-12-17: Random policy on NavEnv
- Hypothesis: none; sanity check of NavEnv and its reward terms before PPO.
- Change (chỉ một thay đổi): first run of NavEnv (C0: friction 1.0, payload 0, lidar noise 0).
- Command / config / commit: `python scripts/random_policy.py` at commit a7aa44c; training maps 0-4, reset seed = episode index, action_space seeded with 0.
- Result (số liệu, link hình): all 5 episodes ended in collision after 15, 15, 37, 63 and 76 steps; returns -9.68 to -12.42, collision term -10 each, goal term 0. Mean reset 19.2 ms over 5 resets (min 13.6, max 29.6); 1331 env steps/s over 206 steps, resets excluded. `results/random_policy.csv`, `results/random_policy/map_*.svg`.
- Interpretation: the random policy collides quickly, so the collision penalty dominates its return. Timing comes from only 5 resets and 206 steps on one machine.
- Next step: review the path SVGs; video of a random policy in its own PR.

## 2026-12-17: A* + PID on training maps, untuned
- Hypothesis: none; first closed-loop check of A* + PID before tuning on validation (PR 9).
- Change (chỉ một thay đổi): first run of the classical controller; starting gains kp=2, ki=0, kd=0, lookahead 0.4 m, slow radius 1 m.
- Command / config / commit: `python scripts/run_classical.py` at commit be9ec2e; training maps 0-9, C0 (friction 1.0, payload 0, noise 0).
- Result (số liệu, link hình): 9/10 reached the goal (91-164 steps). Map 1: collision after 15 steps, chassis against obstacle_1. Smallest clearance of the chassis center along the driven path: 0.179 m on map 1 (chassis radius 0.18 m), 0.182 m on map 2, below the 0.25 m planning margin on maps 1, 2, 3, 4 and 6. `results/classical_train.csv`, `results/classical_train/map_*.svg`.
- Interpretation: map 1 starts with a 53 degree heading error; v = 0.6 cos(error) keeps the robot moving at about 0.34 m/s while it turns, so it arcs about 0.15 m off the plan toward an obstacle that the plan passes with only 0.07 m to spare, and the P gain brings it back too slowly. The driven path cuts inside the 0.25 m margin on half the maps, so the margin is thin for this controller.
- Next step: PR 9, tune on validation maps only (C0), aiming for SR >= 95%.
