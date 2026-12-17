"""Lidar: 36 horizontal rays from the chassis center (PROJECT.md section 3.1).

Ranges are in metres. Normalization (divide by 3) belongs in the env.
"""

import math

import mujoco
import numpy as np

from robustnav.envs.robot import yaw
from robustnav.envs.scene import OBSTACLE_GROUP

N_RAYS = 36
MAX_RANGE = 3.0  # m; a ray that hits nothing within range returns this
# Ray directions relative to the heading: ray 0 forward, then counter-clockwise
RAY_ANGLES = np.arange(N_RAYS) * (2 * math.pi / N_RAYS)

# mj_ray only tests geoms whose group is switched on in this mask. Only walls
# and obstacles are in OBSTACLE_GROUP; the chassis, wheels, casters and floor are
# in group 0, so rays pass through them. (mj_ray's bodyexclude argument would
# skip the chassis body only, not the wheels, which are child bodies.)
GEOMGROUP = np.zeros(6, dtype=np.uint8)
GEOMGROUP[OBSTACLE_GROUP] = 1


def ray_distance(model, data, origin, direction):
    """Distance from origin along a unit direction to the first wall or obstacle,
    capped at MAX_RANGE."""
    # flg_static=True: include geoms fixed to the world (walls, obstacles).
    # bodyexclude=-1: exclude no body; the group mask already skips the robot.
    distance = mujoco.mj_ray(model, data, origin, direction, GEOMGROUP, True, -1, None)
    if distance < 0:  # -1 means the ray hit nothing
        return MAX_RANGE
    return min(distance, MAX_RANGE)


def scan(model, data):
    """Exact ranges of the 36 rays in m. Ray i points at heading + i * 10 degrees.

    The rays start at the chassis center and stay horizontal. The pose comes from
    qpos, so it is the current one even right after mj_step. MuJoCo must have
    placed the walls and obstacles once (mj_forward or mj_step after a reset).
    """
    origin = data.qpos[0:3].copy()  # free joint position = chassis center
    heading = yaw(data)
    ranges = np.empty(N_RAYS)
    for i, angle in enumerate(heading + RAY_ANGLES):
        direction = np.array([math.cos(angle), math.sin(angle), 0.0])
        ranges[i] = ray_distance(model, data, origin, direction)
    return ranges


def add_noise(ranges, std, rng):
    """Ranges plus Gaussian noise with standard deviation std (m), clipped to [0, MAX_RANGE].

    rng is a numpy Generator owned by the caller, so the noise is seeded.
    Returns a new array; ranges is not changed.
    """
    if std < 0:
        raise ValueError(f"std must be >= 0, got {std}")
    noisy = ranges + rng.normal(0.0, std, size=np.shape(ranges))
    return np.clip(noisy, 0.0, MAX_RANGE)
