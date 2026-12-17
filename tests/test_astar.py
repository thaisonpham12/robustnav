"""A* on the occupancy grid (PROJECT.md sections 4.1 and 8)."""

import heapq
import math
from itertools import pairwise

import numpy as np
import pytest

from robustnav.control.astar import SQRT2, astar, octile, path_cost
from robustnav.envs.maps import TRAIN_SEEDS, bfs_path, generate_map, occupancy_grid, world_to_cell


def grid(rows):
    """Build a blocked[ix, iy] grid from strings; '#' is blocked. rows[iy][ix]."""
    return np.array([[ch == "#" for ch in row] for row in rows]).T


def assert_valid_path(blocked, path, start, goal):
    """Path runs from start to goal through free cells, one 8-neighbour move at a
    time, never cutting a corner."""
    assert path[0] == start and path[-1] == goal
    for ix, iy in path:
        assert not blocked[ix, iy]
    for (ax, ay), (bx, by) in pairwise(path):
        dx, dy = bx - ax, by - ay
        assert max(abs(dx), abs(dy)) == 1
        if dx != 0 and dy != 0:
            assert not blocked[ax + dx, ay] and not blocked[ax, ay + dy]


def dijkstra_cost(blocked, start, goal):
    """Reference cheapest cost with no heuristic, written independently of astar.py."""
    nx, ny = blocked.shape

    def free(ix, iy):
        return 0 <= ix < nx and 0 <= iy < ny and not blocked[ix, iy]

    best = {start: 0.0}
    queue = [(0.0, start)]
    while queue:
        cost, (ix, iy) = heapq.heappop(queue)
        if (ix, iy) == goal:
            return cost
        if cost > best[(ix, iy)]:
            continue
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
            if not free(ix + dx, iy + dy):
                continue
            if dx and dy and not (free(ix + dx, iy) and free(ix, iy + dy)):
                continue
            new = cost + (math.sqrt(2) if dx and dy else 1.0)
            if new < best.get((ix + dx, iy + dy), math.inf):
                best[(ix + dx, iy + dy)] = new
                heapq.heappush(queue, (new, (ix + dx, iy + dy)))
    return None


# --- Heuristic and cost ---


def test_octile_distance():
    assert octile((0, 0), (0, 0)) == 0.0
    assert octile((0, 0), (3, 0)) == 3.0
    assert octile((0, 0), (3, 3)) == pytest.approx(3 * SQRT2)
    assert octile((0, 0), (4, 2)) == pytest.approx(2 * SQRT2 + 2)
    assert octile((4, 2), (0, 0)) == octile((0, 0), (4, 2))


def test_path_cost():
    assert path_cost([(0, 0)]) == 0.0
    assert path_cost([(0, 0), (1, 0), (2, 1)]) == pytest.approx(1 + SQRT2)


# --- Required cases ---


def test_no_path():
    blocked = grid(["..#..", "..#..", "..#.."])
    assert astar(blocked, (0, 0), (4, 2)) is None


def test_blocked_start_or_goal_has_no_path():
    blocked = grid(["#....", ".....", "....#"])
    assert astar(blocked, (0, 0), (2, 1)) is None
    assert astar(blocked, (2, 1), (4, 2)) is None


def test_start_equals_goal():
    blocked = grid(["...", "...", "..."])
    assert astar(blocked, (1, 1), (1, 1)) == [(1, 1)]


def test_no_corner_cutting():
    # The only link between the two free cells is a diagonal between two walls
    assert astar(grid([".#", "#."]), (0, 0), (1, 1)) is None
    # One wall next to the diagonal is enough to forbid it: go around instead
    blocked = grid(["..", "#."])
    path = astar(blocked, (0, 0), (1, 1))
    assert path == [(0, 0), (1, 0), (1, 1)]
    assert path_cost(path) == 2.0


@pytest.mark.parametrize(
    "rows, start, goal, cost",
    [
        (["....."] * 5, (0, 0), (4, 4), 4 * SQRT2),  # pure diagonal
        (["....."] * 3, (0, 0), (4, 2), 2 * SQRT2 + 2),  # diagonal then straight
        (["..#..", "..#..", "....."], (0, 0), (4, 0), 2 + 2 * SQRT2 + 2),  # around a wall
        # Zig-zag corridor: every diagonal would cut a corner, so 8 straight moves
        ([".#...", ".#.#.", "...#."], (0, 0), (4, 0), 8.0),
    ],
)
def test_optimal_cost_on_small_grids(rows, start, goal, cost):
    blocked = grid(rows)
    path = astar(blocked, start, goal)
    assert_valid_path(blocked, path, start, goal)
    assert path_cost(path) == pytest.approx(cost)


def test_optimal_cost_matches_dijkstra_on_random_grids():
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(200):
        blocked = rng.random((8, 8)) < 0.3
        start = (int(rng.integers(8)), int(rng.integers(8)))
        goal = (int(rng.integers(8)), int(rng.integers(8)))
        reference = dijkstra_cost(blocked, start, goal) if not blocked[start] else None
        path = astar(blocked, start, goal)
        if reference is None or blocked[goal]:
            assert path is None
            continue
        assert_valid_path(blocked, path, start, goal)
        assert path_cost(path) == pytest.approx(reference)
        checked += 1
    assert checked > 50  # enough solvable grids were tried


@pytest.mark.parametrize("seed", TRAIN_SEEDS[:20])
def test_not_more_expensive_than_bfs_on_training_maps(seed):
    nav_map = generate_map(seed)
    blocked = occupancy_grid(nav_map.obstacles)
    start, goal = world_to_cell(*nav_map.start), world_to_cell(*nav_map.goal)
    path = astar(blocked, start, goal)
    assert_valid_path(blocked, path, start, goal)
    reference = bfs_path(blocked, start, goal)
    assert path_cost(path) <= path_cost(reference) + 1e-9
    assert path_cost(path) >= octile(start, goal) - 1e-9  # never shorter than the heuristic
