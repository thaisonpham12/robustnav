"""A* on the inflated occupancy grid (PROJECT.md section 4.1).

Cells are (ix, iy) index pairs into blocked[ix, iy], where True means blocked.
Moves go to the 8 neighbours. A straight move costs 1 cell and a diagonal move
sqrt(2) cells. A diagonal move is allowed only if both orthogonal cells next to
it are free, so the path never cuts a corner: the same rule as the BFS in maps.py.
"""

import heapq
import math
from itertools import pairwise

SQRT2 = math.sqrt(2)


def octile(a, b):
    """Octile distance between cells a and b, in cells.

    This is the exact path cost on an empty 8-direction grid: go diagonally
    while both coordinates differ, then straight. Obstacles can only make a
    path longer, so A* with this heuristic still finds the cheapest path.
    """
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return max(dx, dy) + (SQRT2 - 1) * min(dx, dy)


def is_free(blocked, cell):
    """True if cell lies inside the grid and is not blocked."""
    ix, iy = cell
    nx, ny = blocked.shape
    return 0 <= ix < nx and 0 <= iy < ny and not blocked[ix, iy]


def astar(blocked, start, goal):
    """Cheapest path from start to goal as a list of cells (both ends included),
    or None if there is no path."""
    if not is_free(blocked, start) or not is_free(blocked, goal):
        return None
    cost_so_far = {start: 0.0}  # cheapest known cost from start to each cell
    came_from = {start: None}  # previous cell on that cheapest path
    frontier = [(octile(start, goal), start)]  # heap of (cost + heuristic, cell)
    done = set()  # cells whose cheapest cost is final

    while frontier:
        _, cell = heapq.heappop(frontier)
        if cell in done:
            continue  # an older heap entry for a cell that was already expanded
        if cell == goal:
            return reconstruct(came_from, goal)
        done.add(cell)
        ix, iy = cell
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nxt = (ix + dx, iy + dy)
                if nxt in done or not is_free(blocked, nxt):
                    continue
                diagonal = dx != 0 and dy != 0
                if diagonal and not (
                    is_free(blocked, (ix + dx, iy)) and is_free(blocked, (ix, iy + dy))
                ):
                    continue  # the diagonal would cut a corner
                new_cost = cost_so_far[cell] + (SQRT2 if diagonal else 1.0)
                if new_cost < cost_so_far.get(nxt, math.inf):
                    cost_so_far[nxt] = new_cost
                    came_from[nxt] = cell
                    heapq.heappush(frontier, (new_cost + octile(nxt, goal), nxt))
    return None


def reconstruct(came_from, goal):
    """Follow came_from back from goal to start, then reverse."""
    path = [goal]
    while came_from[path[-1]] is not None:
        path.append(came_from[path[-1]])
    path.reverse()
    return path


def path_cost(path):
    """Length of a cell path in cells: 1 per straight move, sqrt(2) per diagonal."""
    return sum(SQRT2 if a[0] != b[0] and a[1] != b[1] else 1.0 for a, b in pairwise(path))
