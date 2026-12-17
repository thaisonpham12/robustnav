"""Path follower for the A* + PID baseline (PROJECT.md section 4.1).

Uses privileged information: the map and the true pose, from
NavEnv.privileged_info(). It never uses the lidar.
"""

import math

import numpy as np

from robustnav.control.astar import astar
from robustnav.control.pid import PID, wrap_angle
from robustnav.envs.maps import cell_centers, occupancy_grid, world_to_cell
from robustnav.envs.nav_env import cmd_to_action
from robustnav.envs.robot import V_MAX, W_MAX

DT = 0.1  # s; NavEnv control period: 20 physics steps of 0.005 s
LOOKAHEAD = 0.4  # m; the robot steers toward a path point this far ahead
SLOW_RADIUS = 1.0  # m; inside this distance to the goal, v shrinks in proportion
# Starting gains: a turn rate of 2 rad/s (the limit) for a 1 rad heading error.
# Not tuned; tuning happens on validation maps (PR 9).
KP, KI, KD = 2.0, 0.0, 0.0
INTEGRAL_LIMIT = 1.0  # rad * s


class Follower:
    def __init__(self, kp=KP, ki=KI, kd=KD):
        self.pid = PID(kp, ki, kd, dt=DT, output_limit=W_MAX, integral_limit=INTEGRAL_LIMIT)
        self.path = None  # planned waypoints, array of shape (n, 2) in m
        self.goal = None
        self.index = 0  # index of the path point closest to the robot so far

    def plan(self, nav_map):
        """Plan with A* on the inflated grid and start a new episode.

        Returns the waypoints in m, from the exact start to the exact goal, or
        None if there is no path.
        """
        self.pid.reset()
        self.index = 0
        self.goal = nav_map.goal
        blocked = occupancy_grid(nav_map.obstacles)
        cells = astar(blocked, world_to_cell(*nav_map.start), world_to_cell(*nav_map.goal))
        if cells is None:
            self.path = None
            return None
        centers = cell_centers()
        points = [(float(centers[ix]), float(centers[iy])) for ix, iy in cells]
        # Begin and end at the exact positions, not at their cell centers
        points[0] = nav_map.start
        points[-1] = nav_map.goal
        self.path = np.array(points)
        return self.path

    def target(self, x, y):
        """The point to steer toward from (x, y).

        First find the path point closest to the robot, searching only from the
        previous closest point onward, so the target never moves back. Then take
        the first point after it that is at least LOOKAHEAD away; near the end of
        the path that is the goal.
        """
        distances = np.hypot(self.path[:, 0] - x, self.path[:, 1] - y)
        self.index += int(np.argmin(distances[self.index :]))
        far_enough = np.nonzero(distances[self.index :] >= LOOKAHEAD)[0]
        if len(far_enough) == 0:
            return self.path[-1]
        return self.path[self.index + far_enough[0]]

    def act(self, x, y, heading):
        """Action in [-1, 1]^2 for NavEnv from the true pose (x, y in m, heading in rad)."""
        tx, ty = self.target(x, y)
        error = wrap_angle(math.atan2(ty - y, tx - x) - heading)
        w = self.pid.update(error)
        v = V_MAX * max(0.0, math.cos(error))  # turn in place if the target is behind
        v *= min(1.0, math.dist((x, y), self.goal) / SLOW_RADIUS)
        return cmd_to_action(v, w)
