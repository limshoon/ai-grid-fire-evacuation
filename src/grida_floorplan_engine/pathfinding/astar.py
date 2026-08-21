"""Risk-aware A* route search."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

from .grid_adapter import CellType, GridPoint


@dataclass(frozen=True)
class AStarConfig:
    """A* movement and risk-cost parameters."""

    allow_diagonal: bool = True
    alpha: float = 4.0
    beta: float = 20.0
    risk_block_threshold: float = 95.0
    use_risk_cost: bool = True


@dataclass(frozen=True)
class PathSearchResult:
    """Raw A* search result for one target."""

    exit_point: GridPoint
    path: list[GridPoint]
    total_cost: float
    message: str


STRAIGHT_COST = 10.0
DIAGONAL_COST = 14.0


def _is_blocked(
    grid_map: np.ndarray,
    row: int,
    col: int,
    risk_map: np.ndarray,
    config: AStarConfig,
) -> bool:
    if row < 0 or col < 0 or row >= grid_map.shape[0] or col >= grid_map.shape[1]:
        return True
    if int(grid_map[row, col]) == int(CellType.WALL):
        return True
    return float(risk_map[row, col]) >= config.risk_block_threshold


def _heuristic(a: GridPoint, b: GridPoint, allow_diagonal: bool) -> float:
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    if allow_diagonal:
        return DIAGONAL_COST * min(dr, dc) + STRAIGHT_COST * abs(dr - dc)
    return STRAIGHT_COST * (dr + dc)


def _step_cost(
    from_point: GridPoint,
    to_point: GridPoint,
    risk_score: float,
    config: AStarConfig,
) -> float:
    is_diagonal = from_point[0] != to_point[0] and from_point[1] != to_point[1]
    base_move_cost = DIAGONAL_COST if is_diagonal else STRAIGHT_COST
    if not config.use_risk_cost:
        return base_move_cost

    normalized_risk = risk_score / 100.0
    risk_multiplier = 1.0 + config.alpha * normalized_risk
    risk_penalty = config.beta * (normalized_risk**2) * 10.0
    return base_move_cost * risk_multiplier + risk_penalty


def _neighbors(
    grid_map: np.ndarray,
    point: GridPoint,
    risk_map: np.ndarray,
    config: AStarConfig,
) -> list[tuple[GridPoint, float]]:
    row, col = point
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if config.allow_diagonal:
        offsets.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])

    result: list[tuple[GridPoint, float]] = []
    for dr, dc in offsets:
        next_row = row + dr
        next_col = col + dc
        if _is_blocked(grid_map, next_row, next_col, risk_map, config):
            continue

        if dr != 0 and dc != 0:
            if _is_blocked(grid_map, row + dr, col, risk_map, config):
                continue
            if _is_blocked(grid_map, row, col + dc, risk_map, config):
                continue

        next_point = (next_row, next_col)
        result.append(
            (
                next_point,
                _step_cost(point, next_point, float(risk_map[next_row, next_col]), config),
            )
        )
    return result


def _reconstruct_path(
    came_from: dict[GridPoint, GridPoint],
    current: GridPoint,
) -> list[GridPoint]:
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def find_path(
    grid_map: np.ndarray,
    start: GridPoint,
    goal: GridPoint,
    risk_map: np.ndarray,
    config: AStarConfig | None = None,
) -> PathSearchResult:
    """Find a path from start to goal using risk-aware A*."""
    if config is None:
        config = AStarConfig()

    if _is_blocked(grid_map, start[0], start[1], risk_map, config):
        return PathSearchResult(goal, [], math.inf, "Start point is not walkable.")
    if _is_blocked(grid_map, goal[0], goal[1], risk_map, config):
        return PathSearchResult(goal, [], math.inf, "Exit point is not walkable.")

    open_heap: list[tuple[float, int, GridPoint]] = []
    heap_counter = 0
    heapq.heappush(open_heap, (_heuristic(start, goal, config.allow_diagonal), heap_counter, start))
    came_from: dict[GridPoint, GridPoint] = {}
    g_score: dict[GridPoint, float] = {start: 0.0}
    closed: set[GridPoint] = set()

    while open_heap:
        _, _, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == goal:
            return PathSearchResult(
                exit_point=goal,
                path=_reconstruct_path(came_from, current),
                total_cost=g_score[current],
                message="Route found.",
            )

        closed.add(current)
        for neighbor, move_cost in _neighbors(grid_map, current, risk_map, config):
            tentative_g = g_score[current] + move_cost
            if tentative_g >= g_score.get(neighbor, math.inf):
                continue

            came_from[neighbor] = current
            g_score[neighbor] = tentative_g
            heap_counter += 1
            f_score = tentative_g + _heuristic(neighbor, goal, config.allow_diagonal)
            heapq.heappush(open_heap, (f_score, heap_counter, neighbor))

    return PathSearchResult(goal, [], math.inf, "No walkable evacuation route was found.")


def find_paths_to_exits(
    grid_map: np.ndarray,
    start: GridPoint,
    exits: list[GridPoint],
    risk_map: np.ndarray,
    config: AStarConfig | None = None,
) -> list[PathSearchResult]:
    """Run A* from one start point to each selected exit."""
    if config is None:
        config = AStarConfig()
    return [find_path(grid_map, start, exit_point, risk_map, config) for exit_point in exits]
