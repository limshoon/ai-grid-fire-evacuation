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
    algorithm: str = "astar"
    expanded_forward: int = 0
    expanded_backward: int = 0
    meeting_point: GridPoint | None = None

    @property
    def expanded_total(self) -> int:
        """Return the total number of expanded grid cells."""
        return self.expanded_forward + self.expanded_backward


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


def _reverse_neighbors(
    grid_map: np.ndarray,
    point: GridPoint,
    risk_map: np.ndarray,
    config: AStarConfig,
) -> list[tuple[GridPoint, float]]:
    """Return predecessor cells and their original forward edge costs.

    Risk is charged when entering a cell, so the graph is direction-dependent even
    though its geometry is undirected. A backward search must therefore evaluate
    the original ``predecessor -> point`` cost instead of reusing ``point ->
    predecessor``.
    """
    result: list[tuple[GridPoint, float]] = []
    for predecessor, _ in _neighbors(grid_map, point, risk_map, config):
        result.append(
            (
                predecessor,
                _step_cost(
                    predecessor,
                    point,
                    float(risk_map[point[0], point[1]]),
                    config,
                ),
            )
        )
    return result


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
    expanded_forward = 0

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
                algorithm="astar",
                expanded_forward=expanded_forward,
            )

        closed.add(current)
        expanded_forward += 1
        for neighbor, move_cost in _neighbors(grid_map, current, risk_map, config):
            tentative_g = g_score[current] + move_cost
            if tentative_g >= g_score.get(neighbor, math.inf):
                continue

            came_from[neighbor] = current
            g_score[neighbor] = tentative_g
            heap_counter += 1
            f_score = tentative_g + _heuristic(neighbor, goal, config.allow_diagonal)
            heapq.heappush(open_heap, (f_score, heap_counter, neighbor))

    return PathSearchResult(
        goal,
        [],
        math.inf,
        "No walkable evacuation route was found.",
        algorithm="astar",
        expanded_forward=expanded_forward,
    )


def find_bidirectional_path(
    grid_map: np.ndarray,
    start: GridPoint,
    goal: GridPoint,
    risk_map: np.ndarray,
    config: AStarConfig | None = None,
) -> PathSearchResult:
    """Find an optimal path with coordinated forward and backward A* searches.

    The first meeting is retained as an upper bound, but the search only stops
    when the forward A* lower bound proves that no cheaper complete path remains.
    This preserves optimality for the destination-risk edge costs used by GRIDA.
    """
    if config is None:
        config = AStarConfig()

    if _is_blocked(grid_map, start[0], start[1], risk_map, config):
        return PathSearchResult(
            goal,
            [],
            math.inf,
            "Start point is not walkable.",
            algorithm="bidirectional_astar",
        )
    if _is_blocked(grid_map, goal[0], goal[1], risk_map, config):
        return PathSearchResult(
            goal,
            [],
            math.inf,
            "Exit point is not walkable.",
            algorithm="bidirectional_astar",
        )
    if start == goal:
        return PathSearchResult(
            goal,
            [start],
            0.0,
            "Route found.",
            algorithm="bidirectional_astar",
            meeting_point=start,
        )

    def potential(point: GridPoint) -> float:
        """Return the balanced bidirectional A* potential for one cell."""
        return 0.5 * (
            _heuristic(point, goal, config.allow_diagonal)
            - _heuristic(start, point, config.allow_diagonal)
        )

    start_potential = potential(start)
    goal_potential = potential(goal)
    forward_heap: list[tuple[float, int, GridPoint]] = [(0.0, 0, start)]
    backward_heap: list[tuple[float, int, GridPoint]] = [(0.0, 0, goal)]
    heap_counter = 0
    forward_g: dict[GridPoint, float] = {start: 0.0}
    backward_g: dict[GridPoint, float] = {goal: 0.0}
    forward_parent: dict[GridPoint, GridPoint] = {}
    next_to_goal: dict[GridPoint, GridPoint] = {}
    forward_closed: set[GridPoint] = set()
    backward_closed: set[GridPoint] = set()
    best_cost = math.inf
    meeting_point: GridPoint | None = None
    expanded_forward = 0
    expanded_backward = 0

    def clean_heap(
        heap: list[tuple[float, int, GridPoint]],
        g_score: dict[GridPoint, float],
        closed: set[GridPoint],
        forward: bool,
    ) -> None:
        while heap:
            queued_key, _, point = heap[0]
            expected_key = g_score.get(point, math.inf) + (
                potential(point) - start_potential
                if forward
                else -potential(point) + goal_potential
            )
            if point not in closed and queued_key <= expected_key + 1e-9:
                return
            heapq.heappop(heap)

    def update_best(point: GridPoint) -> None:
        nonlocal best_cost, meeting_point
        if point not in forward_g or point not in backward_g:
            return
        candidate_cost = forward_g[point] + backward_g[point]
        if candidate_cost < best_cost:
            best_cost = candidate_cost
            meeting_point = point

    while forward_heap and backward_heap:
        clean_heap(forward_heap, forward_g, forward_closed, True)
        clean_heap(backward_heap, backward_g, backward_closed, False)
        if not forward_heap or not backward_heap:
            break

        # Balanced potentials make both queues Dijkstra searches over
        # non-negative reduced costs. Their minimum keys form a valid lower
        # bound; the potential offset converts the known path cost to the same
        # reduced-cost space. Stopping at the first meeting would not be safe.
        reduced_best_cost = best_cost + goal_potential - start_potential
        if forward_heap[0][0] + backward_heap[0][0] >= reduced_best_cost - 1e-9:
            break

        # Keep both wavefronts advancing instead of allowing one low-key queue
        # to dominate on highly asymmetric risk fields.
        expand_forward = expanded_forward <= expanded_backward
        if expand_forward:
            _, _, current = heapq.heappop(forward_heap)
            if current in forward_closed:
                continue
            forward_closed.add(current)
            expanded_forward += 1
            update_best(current)

            for neighbor, move_cost in _neighbors(
                grid_map,
                current,
                risk_map,
                config,
            ):
                tentative_g = forward_g[current] + move_cost
                if tentative_g >= forward_g.get(neighbor, math.inf):
                    continue
                forward_parent[neighbor] = current
                forward_g[neighbor] = tentative_g
                heap_counter += 1
                heapq.heappush(
                    forward_heap,
                    (
                        tentative_g
                        + potential(neighbor)
                        - start_potential,
                        heap_counter,
                        neighbor,
                    ),
                )
                update_best(neighbor)
        else:
            _, _, current = heapq.heappop(backward_heap)
            if current in backward_closed:
                continue
            backward_closed.add(current)
            expanded_backward += 1
            update_best(current)

            for predecessor, move_cost in _reverse_neighbors(
                grid_map,
                current,
                risk_map,
                config,
            ):
                tentative_g = backward_g[current] + move_cost
                if tentative_g >= backward_g.get(predecessor, math.inf):
                    continue
                next_to_goal[predecessor] = current
                backward_g[predecessor] = tentative_g
                heap_counter += 1
                heapq.heappush(
                    backward_heap,
                    (
                        tentative_g
                        - potential(predecessor)
                        + goal_potential,
                        heap_counter,
                        predecessor,
                    ),
                )
                update_best(predecessor)

    if meeting_point is None:
        return PathSearchResult(
            goal,
            [],
            math.inf,
            "No walkable evacuation route was found.",
            algorithm="bidirectional_astar",
            expanded_forward=expanded_forward,
            expanded_backward=expanded_backward,
        )

    path = _reconstruct_path(forward_parent, meeting_point)
    current = meeting_point
    while current in next_to_goal:
        current = next_to_goal[current]
        path.append(current)

    return PathSearchResult(
        exit_point=goal,
        path=path,
        total_cost=best_cost,
        message="Route found with bidirectional A*.",
        algorithm="bidirectional_astar",
        expanded_forward=expanded_forward,
        expanded_backward=expanded_backward,
        meeting_point=meeting_point,
    )


def find_paths_to_exits(
    grid_map: np.ndarray,
    start: GridPoint,
    exits: list[GridPoint],
    risk_map: np.ndarray,
    config: AStarConfig | None = None,
    algorithm: str = "astar",
) -> list[PathSearchResult]:
    """Run the selected A* variant from one start point to each exit."""
    if config is None:
        config = AStarConfig()
    normalized_algorithm = algorithm.strip().lower()
    if normalized_algorithm not in {"astar", "bidirectional_astar"}:
        raise ValueError(f"Unsupported pathfinding algorithm: {algorithm}")
    search = find_bidirectional_path if normalized_algorithm == "bidirectional_astar" else find_path
    return [search(grid_map, start, exit_point, risk_map, config) for exit_point in exits]
