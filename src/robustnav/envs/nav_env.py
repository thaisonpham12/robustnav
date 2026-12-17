"""Gymnasium environment: drive the robot from start to goal (PROJECT.md section 3).

Observation (43 values, section 3.1): 36 lidar ranges / 3, distance to goal /
room diagonal, sin and cos of the heading error, v / 0.6 and w / 2.0 clipped to
[-1, 1], and the previous action. Action (section 3.2): a in [-1, 1]^2 with
v = 0.6 * (a[0] + 1) / 2 and w = 2.0 * a[1]. Reward: reward.py (section 3.3).
Episode end (section 3.4): goal, collision, or 400 steps.
"""

import math

import gymnasium as gym
import mujoco
import numpy as np

from robustnav.envs.lidar import MAX_RANGE, N_RAYS, add_noise, scan
from robustnav.envs.maps import ROOM_HALF, TRAIN_SEEDS, generate_map
from robustnav.envs.perturb import Perturbation
from robustnav.envs.reward import compute_reward
from robustnav.envs.robot import V_MAX, W_MAX, cmd_to_wheels, forward_speed, yaw
from robustnav.envs.scene import OBSTACLE_GROUP, build_scene

PHYSICS_STEPS = 20  # physics steps of 0.005 s per action: 0.1 s
MAX_STEPS = 400  # actions per episode: 40 s
GOAL_RADIUS = 0.3  # m
ROOM_DIAGONAL = 2 * ROOM_HALF * math.sqrt(2)  # m, largest possible distance to goal
OBS_SIZE = N_RAYS + 7
RESET_ACTION = np.array([-1.0, 0.0], dtype=np.float32)  # a[0] = -1 means v = 0


def action_to_cmd(action):
    """Action in [-1, 1]^2 to the command (v in m/s, w in rad/s)."""
    v = V_MAX * (float(action[0]) + 1.0) / 2.0
    w = W_MAX * float(action[1])
    return v, w


def cmd_to_action(v, w):
    """Inverse of action_to_cmd: the action for (v, w), clipped to [-1, 1]^2."""
    action = np.array([2.0 * v / V_MAX - 1.0, w / W_MAX], dtype=np.float32)
    return np.clip(action, -1.0, 1.0)


def robot_collided(data, robot_geoms, obstacle_geoms):
    """True if a contact in data pairs a robot geom with a wall or obstacle geom.

    robot_geoms and obstacle_geoms are boolean arrays indexed by geom id. Floor
    contacts never count: the floor is in neither array.
    """
    g1 = data.contact.geom1  # one entry per contact, data.ncon in total
    g2 = data.contact.geom2
    hits = (robot_geoms[g1] & obstacle_geoms[g2]) | (robot_geoms[g2] & obstacle_geoms[g1])
    return bool(hits.any())


class NavEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self, map_seeds=TRAIN_SEEDS, friction_scale=1.0, payload_frac=0.0, lidar_std_m=0.0
    ):
        if lidar_std_m < 0:
            raise ValueError(f"lidar_std_m must be >= 0, got {lidar_std_m}")
        self.map_seeds = map_seeds
        self.friction_scale = friction_scale
        self.payload_frac = payload_frac
        self.lidar_std_m = lidar_std_m

        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        low = np.full(OBS_SIZE, -1.0, dtype=np.float32)
        low[: N_RAYS + 1] = 0.0  # lidar and distance are never negative
        high = np.ones(OBS_SIZE, dtype=np.float32)
        self.observation_space = gym.spaces.Box(low, high, dtype=np.float32)

        self.nav_map = None
        self.model = None
        self.data = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)  # seeds self.np_random, the env's only random generator
        if options is not None and "map_seed" in options:
            map_seed = int(options["map_seed"])
            if map_seed not in self.map_seeds:
                raise ValueError(f"map_seed {map_seed} is not in {self.map_seeds}")
        else:
            map_seed = self.map_seeds[int(self.np_random.integers(len(self.map_seeds)))]

        self.nav_map = generate_map(map_seed)
        self.model = build_scene(self.nav_map)
        Perturbation(self.model).apply(self.friction_scale, self.payload_frac)
        self.data = mujoco.MjData(self.model)
        # Place every geom, so the first lidar scan sees the walls and obstacles
        mujoco.mj_forward(self.model, self.data)

        # Robot geoms hang below the chassis body; everything else is on the world body (0)
        self.robot_geoms = self.model.geom_bodyid != 0
        self.obstacle_geoms = self.model.geom_group == OBSTACLE_GROUP

        self.steps = 0
        self.prev_action = RESET_ACTION.copy()
        self.prev_dist = self._goal_distance()
        return self._observation(), self._info(outcome=None)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self.data.ctrl[:] = cmd_to_wheels(*action_to_cmd(action))

        # mj_step finds contacts at the state before it moves the robot, so the
        # check after each physics step covers the state that step started from.
        collided = False
        for _ in range(PHYSICS_STEPS):
            mujoco.mj_step(self.model, self.data)
            if robot_collided(self.data, self.robot_geoms, self.obstacle_geoms):
                collided = True
                break  # the episode ends at the first contact
        if not collided:
            # Find the contacts of the state this action ends in, and check it too
            mujoco.mj_forward(self.model, self.data)
            collided = robot_collided(self.data, self.robot_geoms, self.obstacle_geoms)

        self.steps += 1
        self.prev_action = action
        dist = self._goal_distance()
        reached_goal = dist < GOAL_RADIUS
        reward, terms = compute_reward(self.prev_dist, dist, reached_goal, collided)
        self.prev_dist = dist

        terminated = collided or reached_goal
        truncated = not terminated and self.steps >= MAX_STEPS
        if collided:  # collision wins over goal
            outcome = "collision"
        elif reached_goal:
            outcome = "goal"
        elif truncated:
            outcome = "timeout"
        else:
            outcome = None
        info = self._info(outcome)
        info["reward_terms"] = terms
        return self._observation(), reward, terminated, truncated, info

    def privileged_info(self):
        """True pose ((x, y) in m, heading in rad) and the map.

        Privileged: only the A* + PID baseline may use this (section 4.4). It is
        never part of the observation.
        """
        pose = (float(self.data.qpos[0]), float(self.data.qpos[1]), yaw(self.data))
        return pose, self.nav_map

    def _goal_distance(self):
        return math.dist(self.data.qpos[0:2], self.nav_map.goal)

    def _observation(self):
        ranges = add_noise(scan(self.model, self.data), self.lidar_std_m, self.np_random)
        x, y = self.data.qpos[0], self.data.qpos[1]
        gx, gy = self.nav_map.goal
        heading_error = math.atan2(gy - y, gx - x) - yaw(self.data)
        v = np.clip(forward_speed(self.data) / V_MAX, -1.0, 1.0)
        # Free joint angular velocity qvel[3:6] is in the chassis frame; [5] is about its z axis
        w = np.clip(self.data.qvel[5] / W_MAX, -1.0, 1.0)
        goal_part = [
            self._goal_distance() / ROOM_DIAGONAL,
            math.sin(heading_error),
            math.cos(heading_error),
            v,
            w,
        ]
        obs = np.concatenate([ranges / MAX_RANGE, goal_part, self.prev_action])
        return obs.astype(np.float32)

    def _info(self, outcome):
        return {
            "outcome": outcome,  # None while running, then "goal", "collision" or "timeout"
            "map_seed": self.nav_map.seed,
            "friction_scale": self.friction_scale,
            "payload_frac": self.payload_frac,
            "lidar_std_m": self.lidar_std_m,
            "steps": self.steps,
        }
