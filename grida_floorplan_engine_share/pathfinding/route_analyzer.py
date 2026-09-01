"""Analyze and rank route candidates."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .astar import PathSearchResult
from .grid_adapter import GridPoint


@dataclass(frozen=True)
class RouteMetrics:
    """Route metrics used for final reporting."""

    selected_exit: GridPoint
    path: list[GridPoint]
    total_cost: float
    total_distance: float
    average_risk: float
    max_risk: float
    danger_zone_proximity: float
    safety_score: float
    safety_grade: str
    message: str
    algorithm: str
    expanded_forward: int
    expanded_backward: int
    meeting_point: GridPoint | None


def safety_grade(average_risk: float) -> str:
    if average_risk < 20:
        return "SAFE"
    if average_risk < 45:
        return "CAUTION"
    if average_risk < 70:
        return "DANGEROUS"
    return "CRITICAL"


def path_distance(path: list[GridPoint]) -> float:
    """Return route distance in grid-cell units."""
    if len(path) < 2:
        return 0.0

    distance = 0.0
    for current, next_point in zip(path, path[1:]):
        dr = abs(current[0] - next_point[0])
        dc = abs(current[1] - next_point[1])
        distance += math.sqrt(2.0) if dr and dc else 1.0
    return distance


def risk_stats(path: list[GridPoint], risk_map: np.ndarray) -> tuple[float, float]:
    if not path:
        return 0.0, 0.0
    scores = [float(risk_map[row, col]) for row, col in path]
    return float(np.mean(scores)), float(np.max(scores))


def danger_zone_proximity(
    path: list[GridPoint],
    fire_points: list[GridPoint] | tuple[GridPoint, ...] | None,
    decay: float = 5.0,
) -> float:
    """Return a 0-100 score for how closely a path approaches fire cells."""
    if not path or not fire_points:
        return 0.0

    nearest_distance = math.inf
    for row, col in path:
        for fire_row, fire_col in fire_points:
            nearest_distance = min(
                nearest_distance,
                math.hypot(row - fire_row, col - fire_col),
            )
    if not math.isfinite(nearest_distance):
        return 0.0
    return float(100.0 * math.exp(-nearest_distance / max(decay, 0.1)))


def analyze_path(
    result: PathSearchResult,
    risk_map: np.ndarray,
    fire_points: list[GridPoint] | tuple[GridPoint, ...] | None = None,
) -> RouteMetrics:
    """Convert a raw A* result into display/report metrics."""
    average_risk, max_risk = risk_stats(result.path, risk_map)
    proximity = danger_zone_proximity(result.path, fire_points)
    safety_score = float(result.total_cost) + average_risk + max_risk + proximity
    return RouteMetrics(
        selected_exit=result.exit_point,
        path=result.path,
        total_cost=float(result.total_cost),
        total_distance=path_distance(result.path),
        average_risk=average_risk,
        max_risk=max_risk,
        danger_zone_proximity=proximity,
        safety_score=safety_score,
        safety_grade=safety_grade(average_risk),
        message=result.message,
        algorithm=result.algorithm,
        expanded_forward=result.expanded_forward,
        expanded_backward=result.expanded_backward,
        meeting_point=result.meeting_point,
    )


def choose_best_route(
    results: list[PathSearchResult],
    risk_map: np.ndarray,
    fire_points: list[GridPoint] | tuple[GridPoint, ...] | None = None,
    selection_mode: str = "safety",
) -> tuple[RouteMetrics | None, list[RouteMetrics]]:
    """Choose the available route with the lowest cost or safety score."""
    metrics = [analyze_path(result, risk_map, fire_points) for result in results]
    available = [item for item in metrics if item.path and math.isfinite(item.total_cost)]
    if not available:
        return None, metrics
    if selection_mode == "cost":
        return min(available, key=lambda item: item.total_cost), metrics
    return min(available, key=lambda item: item.safety_score), metrics


def route_metrics_to_dict(metrics: RouteMetrics) -> dict[str, object]:
    return {
        "selected_exit": list(metrics.selected_exit),
        "path": [list(point) for point in metrics.path],
        "total_cost": round(metrics.total_cost, 3),
        "total_distance": round(metrics.total_distance, 3),
        "average_risk": round(metrics.average_risk, 3),
        "max_risk": round(metrics.max_risk, 3),
        "danger_zone_proximity": round(metrics.danger_zone_proximity, 3),
        "safety_score": round(metrics.safety_score, 3),
        "safety_grade": metrics.safety_grade,
        "message": metrics.message,
        "algorithm": metrics.algorithm,
        "expanded_forward": metrics.expanded_forward,
        "expanded_backward": metrics.expanded_backward,
        "expanded_total": metrics.expanded_forward + metrics.expanded_backward,
        "meeting_point": (
            list(metrics.meeting_point) if metrics.meeting_point is not None else None
        ),
    }
