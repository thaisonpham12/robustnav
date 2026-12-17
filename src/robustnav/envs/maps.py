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

DEFAULT_N_OBSTACLES = (6, 12)  # inclusive range
MIN_SIZE, MAX_SIZE = 0.2, 0.5  # m; radius of a circle or half-side of a box
MIN_START_GOAL_DISTANCE = 4.0  # m
START_GOAL_ATTEMPTS = 200  # start/goal draws on one obstacle layout before redrawing it
OBSTACLE_ATTEMPTS = 50  # obstacle layouts before giving up, so generation always ends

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


def segment_clearance(obstacles, a, b, step=0.01):
    """Smallest clearance along the straight segment from a to b, in m.

    Checked at points spaced at most `step` apart, so the result can be up to
    step / 2 too large.
    """
    n = max(2, math.ceil(math.dist(a, b) / step) + 1)
    t = np.linspace(0.0, 1.0, n)
    xs = a[0] + t * (b[0] - a[0])
    ys = a[1] + t * (b[1] - a[1])
    return float(clearance(obstacles, xs, ys).min())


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


def bfs_path(blocked, start, goal):
    """A path from start to goal with the fewest moves, as a list of cells
    (both ends included), or None if there is none.

    Moves go to the 8 neighbours. A diagonal move is allowed only if both
    orthogonal cells next to it are free, so the path never cuts a corner.
    Fewest moves is not shortest length: a diagonal counts as one move.
    """
    nx, ny = blocked.shape

    def free(ix, iy):
        return 0 <= ix < nx and 0 <= iy < ny and not blocked[ix, iy]

    if not free(*start) or not free(*goal):
        return None
    came_from = {start: None}  # also the set of visited cells
    queue = deque([start])
    while queue:
        ix, iy = queue.popleft()
        if (ix, iy) == goal:
            path = [goal]
            while came_from[path[-1]] is not None:
                path.append(came_from[path[-1]])
            return path[::-1]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nxt = (ix + dx, iy + dy)
                if not free(*nxt) or nxt in came_from:
                    continue
                if dx != 0 and dy != 0 and not (free(ix + dx, iy) and free(ix, iy + dy)):
                    continue  # diagonal would cut a corner
                came_from[nxt] = (ix, iy)
                queue.append(nxt)
    return None


def has_path(blocked, start, goal):
    """True if goal can be reached from start on the grid (see bfs_path)."""
    return bfs_path(blocked, start, goal) is not None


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


def valid_start_goal(obstacles, blocked, start, goal):
    """True if start and goal are far enough apart, clear, and connected."""
    if math.dist(start, goal) < MIN_START_GOAL_DISTANCE:
        return False
    # Exact positions: a point near a cell corner can be up to 0.07 m closer to
    # an obstacle than its cell center, so the grid alone is not enough.
    if clearance(obstacles, *start) < INFLATION or clearance(obstacles, *goal) < INFLATION:
        return False
    # has_path also rejects a start or goal cell whose center is blocked
    return has_path(blocked, world_to_cell(*start), world_to_cell(*goal))


def generate_map(seed, n_obstacles=DEFAULT_N_OBSTACLES):
    """The map for this map_seed. The same seed always gives the same map.

    n_obstacles is the inclusive range for the number of obstacles. Changing it
    changes every map, so fix it before training.

    A random generator is created from the seed alone, so nothing outside this
    function affects the result. Start, goal and heading are redrawn on the same
    obstacles up to START_GOAL_ATTEMPTS times; only then are the obstacles
    redrawn. Redrawing only start and goal avoids favouring layouts with fewer
    or smaller obstacles.
    """
    low, high = n_obstacles
    if not 0 <= low <= high:
        raise ValueError(f"n_obstacles must satisfy 0 <= low <= high, got {n_obstacles}")
    rng = np.random.default_rng(seed)
    for _ in range(OBSTACLE_ATTEMPTS):
        n = int(rng.integers(low, high + 1))
        obstacles = tuple(random_obstacle(rng) for _ in range(n))
        blocked = occupancy_grid(obstacles)
        for _ in range(START_GOAL_ATTEMPTS):
            start, goal = random_point(rng), random_point(rng)
            start_yaw = float(rng.uniform(-math.pi, math.pi))
            if valid_start_goal(obstacles, blocked, start, goal):
                return NavMap(seed, obstacles, start, start_yaw, goal)
    raise RuntimeError(
        f"no valid map for seed {seed} after {OBSTACLE_ATTEMPTS} obstacle layouts "
        f"x {START_GOAL_ATTEMPTS} start/goal draws"
    )
