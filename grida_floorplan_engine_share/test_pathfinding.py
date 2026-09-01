"""Minimal tests for DEADCAT pathfinding modules."""

from __future__ import annotations

import numpy as np

from floorplan_engine import create_semantic_region_mask, create_walkable_mask
from pathfinding.astar import (
    AStarConfig,
    find_bidirectional_path,
    find_path,
    find_paths_to_exits,
)
from pathfinding.grid_adapter import (
    CellType,
    build_grid_from_walkable_mask,
    build_grid_from_wall_mask,
)
from pathfinding.guidance import path_to_guidance
from pathfinding.risk_model import RiskParameters, compute_risk_map
from pathfinding.route_analyzer import choose_best_route


def _open_grid(rows: int = 12, cols: int = 12) -> np.ndarray:
    return np.zeros((rows, cols), dtype=np.uint8)


def test_astar_finds_path() -> None:
    grid = _open_grid()
    risk = np.zeros_like(grid, dtype=np.float32)
    result = find_paths_to_exits(grid, (1, 1), [(10, 10)], risk)[0]
    assert result.path[0] == (1, 1)
    assert result.path[-1] == (10, 10)


def test_astar_does_not_cross_wall() -> None:
    grid = _open_grid()
    grid[5, :] = int(CellType.WALL)
    grid[5, 8] = int(CellType.FREE)
    risk = np.zeros_like(grid, dtype=np.float32)
    result = find_paths_to_exits(grid, (1, 1), [(10, 10)], risk)[0]
    assert result.path
    assert all(row != 5 or col == 8 for row, col in result.path)


def test_bidirectional_astar_matches_single_astar_weighted_optimal_cost() -> None:
    grid = _open_grid(18, 24)
    grid[8, 2:21] = int(CellType.WALL)
    grid[8, 17] = int(CellType.FREE)
    risk = np.zeros_like(grid, dtype=np.float32)
    risk[2:8, 9:15] = 55.0
    config = AStarConfig(risk_block_threshold=95.0, use_risk_cost=True)

    single = find_path(grid, (2, 2), (15, 21), risk, config)
    bidirectional = find_bidirectional_path(
        grid,
        (2, 2),
        (15, 21),
        risk,
        config,
    )

    assert single.path
    assert bidirectional.path[0] == (2, 2)
    assert bidirectional.path[-1] == (15, 21)
    assert np.isclose(bidirectional.total_cost, single.total_cost)
    assert bidirectional.algorithm == "bidirectional_astar"
    assert bidirectional.expanded_forward > 0
    assert bidirectional.expanded_backward > 0
    assert bidirectional.meeting_point in bidirectional.path


def test_bidirectional_astar_uses_original_directional_risk_cost() -> None:
    grid = _open_grid(7, 11)
    risk = np.zeros_like(grid, dtype=np.float32)
    risk[3, 4:7] = 80.0
    config = AStarConfig(risk_block_threshold=95.0, use_risk_cost=True)

    single = find_path(grid, (3, 1), (3, 9), risk, config)
    bidirectional = find_bidirectional_path(
        grid,
        (3, 1),
        (3, 9),
        risk,
        config,
    )

    assert np.isclose(bidirectional.total_cost, single.total_cost)
    assert all(point not in {(3, 4), (3, 5), (3, 6)} for point in bidirectional.path)


def test_bidirectional_astar_reports_no_path_through_solid_wall() -> None:
    grid = _open_grid(10, 12)
    grid[5, :] = int(CellType.WALL)
    risk = np.zeros_like(grid, dtype=np.float32)

    result = find_bidirectional_path(grid, (2, 2), (8, 9), risk)

    assert result.path == []
    assert np.isinf(result.total_cost)
    assert result.algorithm == "bidirectional_astar"


def test_pathfinding_rejects_unknown_search_algorithm() -> None:
    grid = _open_grid()
    risk = np.zeros_like(grid, dtype=np.float32)

    try:
        find_paths_to_exits(
            grid,
            (1, 1),
            [(10, 10)],
            risk,
            algorithm="unknown",
        )
    except ValueError as exc:
        assert "Unsupported pathfinding algorithm" in str(exc)
    else:
        raise AssertionError("Unknown algorithms must be rejected.")


def test_fire_risk_is_high_near_fire() -> None:
    grid = _open_grid()
    risk = compute_risk_map(grid, [(5, 5)], RiskParameters(fire_decay=5.0))
    assert risk[5, 5] == 100.0
    assert risk[5, 6] > risk[1, 1]


def test_risk_aware_route_prefers_safer_longer_path() -> None:
    grid = _open_grid(9, 16)
    start = (4, 1)
    exit_point = (4, 14)
    risk = compute_risk_map(
        grid,
        [(4, 7)],
        RiskParameters(fire_decay=5.0, fire_block_radius=0.0),
    )
    risky_result = find_paths_to_exits(
        grid,
        start,
        [exit_point],
        risk,
        AStarConfig(risk_block_threshold=101.0, use_risk_cost=False),
    )[0]
    safe_result = find_paths_to_exits(
        grid,
        start,
        [exit_point],
        risk,
        AStarConfig(risk_block_threshold=95.0, use_risk_cost=True),
    )[0]
    assert risky_result.path
    assert safe_result.path
    assert (4, 7) in risky_result.path
    assert (4, 7) not in safe_result.path


def test_route_never_crosses_the_hard_fire_exclusion_zone() -> None:
    grid = _open_grid(15, 20)
    fire = (7, 10)
    radius = 4.0
    risk = compute_risk_map(
        grid,
        [fire],
        RiskParameters(fire_decay=5.0, fire_block_radius=radius),
    )
    result = find_paths_to_exits(
        grid,
        (7, 1),
        [(7, 18)],
        risk,
        AStarConfig(risk_block_threshold=95.0, use_risk_cost=True),
    )[0]

    assert result.path
    assert all(
        np.hypot(row - fire[0], col - fire[1]) > radius
        for row, col in result.path
    )


def test_best_exit_uses_lowest_risk_aware_cost() -> None:
    grid = _open_grid(15, 15)
    start = (7, 2)
    exits = [(7, 12), (13, 12)]
    risk = compute_risk_map(grid, [(7, 11)], RiskParameters(fire_decay=5.0))
    results = find_paths_to_exits(grid, start, exits, risk)
    best, _ = choose_best_route(results, risk)
    assert best is not None
    assert best.selected_exit == (13, 12)


def test_missing_exit_returns_no_candidate() -> None:
    grid = _open_grid()
    risk = np.zeros_like(grid, dtype=np.float32)
    best, candidates = choose_best_route(find_paths_to_exits(grid, (1, 1), [], risk), risk)
    assert best is None
    assert candidates == []


def test_guidance_marks_exit() -> None:
    guidance = path_to_guidance([(1, 1), (1, 2), (0, 3)])
    assert guidance[0]["direction"] == "RIGHT"
    assert guidance[-1]["direction"] == "EXIT"


def test_selected_wall_pixel_snaps_to_nearest_walkable_cell() -> None:
    mask = np.zeros((20, 20), dtype=bool)
    mask[5:10, 5:10] = True
    adapter = build_grid_from_walkable_mask(mask, cell_size=5, walkable_threshold=0.5)

    assert adapter.validate_walkable_pixel((1, 1), "start") == (1, 1)


def test_walkable_mask_keeps_non_wall_area_when_border_fill_leaks() -> None:
    wall_mask = np.zeros((40, 40), dtype=bool)
    wall_mask[20, :] = True

    walkable_mask = create_walkable_mask(wall_mask, remove_outside=True)

    assert float(np.mean(walkable_mask)) > 0.8


def test_route_grid_from_wall_mask_blocks_thin_walls() -> None:
    wall_mask = np.zeros((24, 24), dtype=bool)
    wall_mask[:, 12] = True
    adapter = build_grid_from_wall_mask(
        wall_mask,
        cell_size=6,
        wall_block_threshold=0.02,
    )
    risk = np.zeros_like(adapter.grid_map, dtype=np.float32)

    result = find_paths_to_exits(adapter.grid_map, (1, 0), [(1, 3)], risk)[0]

    assert int(adapter.grid_map[1, 2]) == int(CellType.WALL)
    assert result.path == []


def test_semantic_walkable_mask_reopens_door_cell() -> None:
    wall_mask = np.zeros((24, 24), dtype=bool)
    wall_mask[:, 12] = True
    semantic_result = {
        "image_width": 24,
        "image_height": 24,
        "door_openings": [{"bbox": [9, 6, 15, 18], "confidence": 0.9}],
        "exits": [],
        "stairs": [],
        "ignored_regions": [],
    }
    semantic_mask = create_semantic_region_mask(wall_mask.shape, semantic_result)
    adapter = build_grid_from_wall_mask(
        wall_mask,
        cell_size=6,
        wall_block_threshold=0.02,
        force_walkable_mask=semantic_mask,
    )
    risk = np.zeros_like(adapter.grid_map, dtype=np.float32)

    result = find_paths_to_exits(adapter.grid_map, (1, 0), [(1, 3)], risk)[0]

    assert int(adapter.grid_map[1, 2]) == int(CellType.FREE)
    assert result.path


def test_sensor_event_increases_risk_field() -> None:
    grid = _open_grid()
    risk = compute_risk_map(
        grid,
        [],
        RiskParameters(sensor_decay=4.0),
        sensor_events=[{"position": [5, 5], "severity": 80.0, "radius": 4.0}],
    )

    assert risk[5, 5] >= 79.0
    assert risk[5, 6] > risk[1, 1]


def test_blockage_event_marks_local_danger() -> None:
    grid = _open_grid()
    risk = compute_risk_map(
        grid,
        [],
        RiskParameters(),
        blocked_cells=[(5, 5)],
    )

    assert risk[5, 5] == 100.0
    assert risk[5, 6] > risk[1, 1]


if __name__ == "__main__":
    tests = [
        test_astar_finds_path,
        test_astar_does_not_cross_wall,
        test_fire_risk_is_high_near_fire,
        test_risk_aware_route_prefers_safer_longer_path,
        test_route_never_crosses_the_hard_fire_exclusion_zone,
        test_best_exit_uses_lowest_risk_aware_cost,
        test_missing_exit_returns_no_candidate,
        test_guidance_marks_exit,
        test_selected_wall_pixel_snaps_to_nearest_walkable_cell,
        test_walkable_mask_keeps_non_wall_area_when_border_fill_leaks,
        test_route_grid_from_wall_mask_blocks_thin_walls,
        test_semantic_walkable_mask_reopens_door_cell,
        test_sensor_event_increases_risk_field,
        test_blockage_event_marks_local_danger,
    ]
    for test in tests:
        test()
    print(f"{len(tests)} pathfinding tests passed.")
