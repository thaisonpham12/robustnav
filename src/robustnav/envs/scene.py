"""Build a MuJoCo scene from a NavMap: the robot, the room walls and the obstacles.

Walls and obstacles are vertical prisms 0.5 m tall standing on the floor, so
their footprint is exactly the shapes that maps.clearance() measures.
"""

import math

import mujoco

from robustnav.envs.maps import ROOM_HALF
from robustnav.envs.robot import ROBOT_XML

OBSTACLE_HEIGHT = 0.5  # m, walls and obstacles
WALL_THICKNESS = 0.1  # m
# Geom group of walls and obstacles. The robot and the floor stay in group 0,
# so the lidar can see this group only and never hits the robot itself.
OBSTACLE_GROUP = 1
WALL_RGBA = [0.6, 0.6, 0.6, 1]
OBSTACLE_RGBA = [0.8, 0.4, 0.2, 1]


def scene_spec(nav_map):
    """MuJoCo spec of the scene, before compiling. Tests use it to add a probe."""
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    half_height = OBSTACLE_HEIGHT / 2
    box = mujoco.mjtGeom.mjGEOM_BOX

    # Walls: inner faces on x = +/-ROOM_HALF and y = +/-ROOM_HALF. Each wall
    # reaches past the room edge by its thickness, so the corners are closed.
    center = ROOM_HALF + WALL_THICKNESS / 2
    half_t = WALL_THICKNESS / 2
    half_len = ROOM_HALF + WALL_THICKNESS
    walls = [
        ("wall_east", center, 0.0, half_t, half_len),
        ("wall_west", -center, 0.0, half_t, half_len),
        ("wall_north", 0.0, center, half_len, half_t),
        ("wall_south", 0.0, -center, half_len, half_t),
    ]
    for name, x, y, half_x, half_y in walls:
        spec.worldbody.add_geom(
            name=name,
            type=box,
            size=[half_x, half_y, half_height],
            pos=[x, y, half_height],
            group=OBSTACLE_GROUP,
            rgba=WALL_RGBA,
        )

    # Obstacles: a circle becomes a vertical cylinder, a box an axis-aligned box.
    # For a cylinder size is (radius, half-height); for a box the three half-sides.
    for i, ob in enumerate(nav_map.obstacles):
        if ob.kind == "circle":
            geom_type = mujoco.mjtGeom.mjGEOM_CYLINDER
            size = [ob.size, half_height, 0.0]
        else:
            geom_type = box
            size = [ob.size, ob.size, half_height]
        spec.worldbody.add_geom(
            name=f"obstacle_{i}",
            type=geom_type,
            size=size,
            pos=[ob.x, ob.y, half_height],
            group=OBSTACLE_GROUP,
            rgba=OBSTACLE_RGBA,
        )

    # The chassis body position is where its free joint starts (qpos0). Keep the
    # height from robot.xml; turn by start_yaw about the vertical axis.
    chassis = spec.body("chassis")
    chassis.pos = [nav_map.start[0], nav_map.start[1], chassis.pos[2]]
    half_yaw = nav_map.start_yaw / 2
    chassis.quat = [math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)]
    return spec


def build_scene(nav_map):
    """Compiled MuJoCo model with the robot at the map's start and heading."""
    return scene_spec(nav_map).compile()
