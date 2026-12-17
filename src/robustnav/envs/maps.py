"""Seeded map generator (PROJECT.md section 2.4).

The room spans x, y in [-4, 4] m with walls on all four sides. Each map comes
from exactly one integer map_seed. A map is accepted only if a path exists from
start to goal on the inflated occupancy grid, checked with BFS using the same
movement rules as A* (8 directions, no corner cutting).
"""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

ROOM_HALF = 4.0  # m; the room is 8 x 8 m
CELL_SIZE = 0.1  # m
GRID_CELLS = round(2 * ROOM_HALF / CELL_SIZE)  # 80 cells per side
INFLATION = 0.25  # m; robot radius 0.18 + safety margin 0.07

MIN_OBSTACLES, MAX_OBSTACLES = 6, 12
MIN_SIZE, MAX_SIZE = 0.2, 0.5  # m; radius of a circle or half-side of a box
MIN_START_GOAL_DISTANCE = 4.0  # m
MAX_ATTEMPTS = 1000  # give up rather than loop forever

TRAIN_SEEDS = range(0, 1000)
VALIDATION_SEEDS = range(10000, 10050)
TEST_SEEDS = range(20000, 20100)


@dataclass(frozen=True)
class Obstacle:
    kind: str  # "circle" or "box" (axis-aligned)
    x: float  # center, m
    y: float
    size: float  # radius for a circle, half-side for a box, m


@dataclass(frozen=True)
class NavMap:
    seed: int
    obstacles: tuple[Obstacle, ...]
    start: tuple[float, float]
    start_yaw: float  # rad, in [-pi, pi)
    goal: tuple[float, float]


def clearance(obstacles, x, y):
    """Distance from point(s) (x, y) to the nearest wall or obstacle surface, in m.

    Works on numbers or on numpy arrays of points. Points inside an obstacle get 0.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    # Walls: the room edge is ROOM_HALF from the center along x and y
    result = ROOM_HALF - np.maximum(np.abs(x), np.abs(y))
    for ob in obstacles:
        if ob.kind == "circle":
            d = np.hypot(x - ob.x, y - ob.y) - ob.size
        else:
            # Distance to an axis-aligned box: how far outside it is along x and y
            dx = np.maximum(np.abs(x - ob.x) - ob.size, 0.0)
            dy = np.maximum(np.abs(y - ob.y) - ob.size, 0.0)
            d = np.hypot(dx, dy)
        result = np.minimum(result, np.maximum(d, 0.0))
    return result


def cell_centers():
    """x (or y) coordinates of the grid cell centers, from -3.95 to 3.95."""
    return -ROOM_HALF + (np.arange(GRID_CELLS) + 0.5) * CELL_SIZE


def occupancy_grid(obstacles):
    """Boolean grid blocked[ix, iy]: True where the cell center is closer than
    INFLATION to a wall or an obstacle."""
    xs, ys = np.meshgrid(cell_centers(), cell_centers(), indexing="ij")
    return clearance(obstacles, xs, ys) < INFLATION


def world_to_cell(x, y):
    """Grid index (ix, iy) of the cell that contains the point (x, y)."""
    return (
        math.floor((x + ROOM_HALF) / CELL_SIZE),
        math.floor((y + ROOM_HALF) / CELL_SIZE),
    )


def has_path(blocked, start, goal):
    """True if goal can be reached from start on the grid.

    Moves go to the 8 neighbours. A diagonal move is allowed only if both
    orthogonal cells next to it are free, so the path never cuts a corner.
    """
    nx, ny = blocked.shape

    def free(ix, iy):
        return 0 <= ix < nx and 0 <= iy < ny and not blocked[ix, iy]

    if not free(*start) or not free(*goal):
        return False
    visited = {start}
    queue = deque([start])
    while queue:
        ix, iy = queue.popleft()
        if (ix, iy) == goal:
            return True
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nxt = (ix + dx, iy + dy)
                if not free(*nxt) or nxt in visited:
                    continue
                if dx != 0 and dy != 0 and not (free(ix + dx, iy) and free(ix, iy + dy)):
                    continue  # diagonal would cut a corner
                visited.add(nxt)
                queue.append(nxt)
    return False


def random_obstacle(rng):
    kind = "circle" if rng.random() < 0.5 else "box"
    size = float(rng.uniform(MIN_SIZE, MAX_SIZE))
    # Keep the whole obstacle inside the room
    x = float(rng.uniform(-ROOM_HALF + size, ROOM_HALF - size))
    y = float(rng.uniform(-ROOM_HALF + size, ROOM_HALF - size))
    return Obstacle(kind, x, y, size)


def random_point(rng):
    return (
        float(rng.uniform(-ROOM_HALF, ROOM_HALF)),
        float(rng.uniform(-ROOM_HALF, ROOM_HALF)),
    )


def generate_map(seed):
    """The map for this map_seed. The same seed always gives the same map.

    A random generator is created from the seed alone, so nothing outside this
    function affects the result. If a candidate map is rejected, the next one is
    drawn from the same generator.
    """
    rng = np.random.default_rng(seed)
    for _ in range(MAX_ATTEMPTS):
        n = int(rng.integers(MIN_OBSTACLES, MAX_OBSTACLES + 1))
        obstacles = tuple(random_obstacle(rng) for _ in range(n))
        start, goal = random_point(rng), random_point(rng)
        start_yaw = float(rng.uniform(-math.pi, math.pi))

        if math.dist(start, goal) < MIN_START_GOAL_DISTANCE:
            continue
        blocked = occupancy_grid(obstacles)
        start_cell, goal_cell = world_to_cell(*start), world_to_cell(*goal)
        # has_path also rejects a start or goal cell that is too close to an obstacle
        if has_path(blocked, start_cell, goal_cell):
            return NavMap(seed, obstacles, start, start_yaw, goal)
    raise RuntimeError(f"no valid map for seed {seed} after {MAX_ATTEMPTS} attempts")
