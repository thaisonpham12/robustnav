"""Tests for the seeded map generator (PROJECT.md 2.4, section 8)."""

import math
import random

import numpy as np
import pytest

from robustnav.envs import maps
from robustnav.envs.maps import (
    CELL_SIZE,
    GRID_CELLS,
    INFLATION,
    OBSTACLE_ATTEMPTS,
    ROOM_HALF,
    TEST_SEEDS,
    TRAIN_SEEDS,
    VALIDATION_SEEDS,
    Obstacle,
    clearance,
    generate_map,
    has_path,
    occupancy_grid,
    segment_clearance,
    world_to_cell,
)

# Every validation and test map (used for tuning and evaluation) and every 10th
# training map. Checking all 1150 maps works but makes the suite ~25 s slower.
CHECKED_SEEDS = [*TRAIN_SEEDS[::10], *VALIDATION_SEEDS, *TEST_SEEDS]

# ---------------------------------------------------------------------------
# Seed sets
# ---------------------------------------------------------------------------


def test_seed_sets_match_spec():
    assert (min(TRAIN_SEEDS), max(TRAIN_SEEDS), len(TRAIN_SEEDS)) == (0, 999, 1000)
    assert (min(VALIDATION_SEEDS), max(VALIDATION_SEEDS), len(VALIDATION_SEEDS)) == (
        10000,
        10049,
        50,
    )
    assert (min(TEST_SEEDS), max(TEST_SEEDS), len(TEST_SEEDS)) == (20000, 20099, 100)


def test_seed_sets_never_overlap():
    train, validation, test = set(TRAIN_SEEDS), set(VALIDATION_SEEDS), set(TEST_SEEDS)
    assert not train & validation
    assert not train & test
    assert not validation & test


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 999, 10000, 20099])
def test_same_seed_gives_same_map(seed):
    assert generate_map(seed) == generate_map(seed)


def test_no_hidden_global_state():
    # Generating other maps or touching the global random generators in between
    # must not change the map: only map_seed decides it.
    first = generate_map(7)
    generate_map(3)
    random.seed(123)
    np.random.seed(123)
    generate_map(5)
    assert generate_map(7) == first


def test_different_seeds_give_different_maps():
    assert generate_map(0) != generate_map(1)


# ---------------------------------------------------------------------------
# Every map follows PROJECT.md 2.4 and is solvable
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def all_maps():
    return [generate_map(seed) for seed in CHECKED_SEEDS]


def test_maps_follow_spec(all_maps):
    for m in all_maps:
        assert 6 <= len(m.obstacles) <= 12
        for ob in m.obstacles:
            assert ob.kind in ("circle", "box")
            assert 0.2 <= ob.size <= 0.5
            # Fully inside the room
            assert abs(ob.x) + ob.size <= ROOM_HALF
            assert abs(ob.y) + ob.size <= ROOM_HALF
        assert math.dist(m.start, m.goal) >= 4.0
        assert -math.pi <= m.start_yaw < math.pi


def test_start_and_goal_are_clear_of_obstacles(all_maps):
    for m in all_maps:
        # Their grid cells are free...
        blocked = occupancy_grid(m.obstacles)
        assert not blocked[world_to_cell(*m.start)]
        assert not blocked[world_to_cell(*m.goal)]
        # ...and so are the exact positions, which can be up to 0.07 m closer
        # to an obstacle than the cell center
        assert clearance(m.obstacles, *m.start) >= INFLATION
        assert clearance(m.obstacles, *m.goal) >= INFLATION


def test_every_map_has_a_path(all_maps):
    for m in all_maps:
        blocked = occupancy_grid(m.obstacles)
        assert has_path(blocked, world_to_cell(*m.start), world_to_cell(*m.goal)), m.seed


# ---------------------------------------------------------------------------
# Obstacle count parameter and termination
# ---------------------------------------------------------------------------


def test_obstacle_count_parameter():
    for seed in VALIDATION_SEEDS[:10]:
        assert 3 <= len(generate_map(seed, n_obstacles=(3, 5)).obstacles) <= 5
        assert len(generate_map(seed, n_obstacles=(0, 0)).obstacles) == 0


@pytest.mark.parametrize("n_obstacles", [(5, 4), (-1, 3)])
def test_invalid_obstacle_count_raises(n_obstacles):
    with pytest.raises(ValueError):
        generate_map(0, n_obstacles=n_obstacles)


def test_generation_terminates_when_no_map_is_valid(monkeypatch):
    # Pretend no path ever exists. Generation must stop with an error, not hang.
    # The grid is built once per obstacle layout, so counting those calls also
    # shows that start and goal are redrawn on the same obstacles first, and the
    # obstacles are redrawn only OBSTACLE_ATTEMPTS times.
    grids_built = []

    def counting_grid(obstacles):
        grids_built.append(obstacles)
        return occupancy_grid(obstacles)

    monkeypatch.setattr(maps, "occupancy_grid", counting_grid)
    monkeypatch.setattr(maps, "has_path", lambda blocked, start, goal: False)
    with pytest.raises(RuntimeError):
        generate_map(0)
    assert len(grids_built) == OBSTACLE_ATTEMPTS


# ---------------------------------------------------------------------------
# Occupancy grid
# ---------------------------------------------------------------------------


def test_world_to_cell_corners_and_center():
    half = CELL_SIZE / 2
    assert world_to_cell(-ROOM_HALF + half, -ROOM_HALF + half) == (0, 0)
    assert world_to_cell(ROOM_HALF - half, ROOM_HALF - half) == (GRID_CELLS - 1, GRID_CELLS - 1)
    assert world_to_cell(0.05, 0.05) == (GRID_CELLS // 2, GRID_CELLS // 2)


def test_grid_inflates_walls():
    blocked = occupancy_grid([])
    # Cell centers 0.15 m from the wall are blocked, 0.35 m are free (inflation 0.25 m)
    assert blocked[world_to_cell(ROOM_HALF - 0.15, 0.05)]
    assert not blocked[world_to_cell(ROOM_HALF - 0.35, 0.05)]
    assert blocked[world_to_cell(0.05, -ROOM_HALF + 0.15)]
    assert not blocked[world_to_cell(0.05, -ROOM_HALF + 0.35)]


def test_grid_inflates_circle():
    blocked = occupancy_grid([Obstacle("circle", 0.0, 0.0, 0.3)])
    assert blocked[world_to_cell(0.05, 0.05)]  # inside
    assert blocked[world_to_cell(0.45, 0.05)]  # 0.15 m outside the surface: within inflation
    assert not blocked[world_to_cell(0.65, 0.05)]  # 0.35 m outside: free


def test_grid_inflates_box():
    blocked = occupancy_grid([Obstacle("box", 0.0, 0.0, 0.3)])
    assert blocked[world_to_cell(0.45, 0.05)]  # 0.15 m from the face
    assert not blocked[world_to_cell(0.65, 0.05)]  # 0.35 m from the face
    # Near the corner (0.3, 0.3): distance to the box is measured to the corner
    assert blocked[world_to_cell(0.45, 0.45)]  # 0.21 m from the corner
    assert not blocked[world_to_cell(0.55, 0.55)]  # 0.35 m from the corner


def test_inflation_matches_spec():
    assert INFLATION == pytest.approx(0.25)
    assert CELL_SIZE == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# Clearance along a straight segment
# ---------------------------------------------------------------------------


def test_segment_clearance_empty_room():
    # Points on the segment are at most 1 m from the center: 3 m from the walls
    assert segment_clearance([], (-1.0, 0.0), (1.0, 0.0)) == pytest.approx(3.0)


def test_segment_clearance_passes_circle():
    circle = Obstacle("circle", 0.0, 1.0, 0.5)
    assert segment_clearance([circle], (-1.0, 0.0), (1.0, 0.0)) == pytest.approx(0.5)


def test_segment_clearance_through_box():
    box = Obstacle("box", 0.0, 0.0, 0.3)
    assert segment_clearance([box], (-1.0, 0.0), (1.0, 0.0)) == 0.0


# ---------------------------------------------------------------------------
# BFS on small hand-made grids (True = blocked)
# ---------------------------------------------------------------------------


def grid(rows):
    """Build a blocked[ix, iy] grid from strings; '#' is blocked. rows[iy][ix]."""
    return np.array([[ch == "#" for ch in row] for row in rows]).T


def test_bfs_open_grid():
    assert has_path(grid(["...", "...", "..."]), (0, 0), (2, 2))


def test_bfs_wall_blocks():
    assert not has_path(grid(["..#..", "..#..", "..#.."]), (0, 0), (4, 2))


def test_bfs_goes_around_wall():
    assert has_path(grid(["..#..", "..#..", "....."]), (0, 0), (4, 0))


def test_bfs_start_equals_goal():
    assert has_path(grid(["..."]), (1, 0), (1, 0))


def test_bfs_blocked_start_or_goal():
    assert not has_path(grid(["#.."]), (0, 0), (2, 0))
    assert not has_path(grid(["..#"]), (0, 0), (2, 0))


def test_bfs_no_corner_cutting():
    # The only way from (0, 0) to (1, 1) is the diagonal between two blocked cells
    assert not has_path(grid([".#", "#."]), (0, 0), (1, 1))
