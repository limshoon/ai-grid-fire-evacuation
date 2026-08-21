"""Fire-risk scoring for DEADCAT route planning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .grid_adapter import CellType, GridPoint


@dataclass(frozen=True)
class RiskParameters:
    """Tunable fire-risk parameters."""

    fire_decay: float = 5.0
    fire_block_radius: float = 4.0
    sensor_decay: float = 6.0
    risk_block_threshold: float = 95.0
    risk_warning_threshold: float = 60.0
    wall_proximity_weight: float = 4.0
    sensor_weight: float = 1.0
    blockage_penalty: float = 100.0
    spread_weight: float = 0.0
    spread_direction: tuple[float, float] | None = None


def _clamp_score(value: float) -> float:
    """Clamp a numeric risk score into the 0-100 range."""
    return float(np.clip(value, 0.0, 100.0))


def _normalize_sensor_reading(event: dict[str, Any]) -> float:
    """Convert temperature/smoke/CO/light sensor payloads into one risk score."""
    if "severity" in event:
        return _clamp_score(float(event.get("severity", 0.0)))

    scores: list[float] = []
    if "temperature" in event:
        # 20C is normal indoor temperature, 120C is immediate danger.
        scores.append((float(event["temperature"]) - 20.0) / 100.0 * 100.0)
    if "smoke" in event:
        # Accept either a 0-1 normalized input or a 0-100 sensor score.
        smoke = float(event["smoke"])
        scores.append(smoke * 100.0 if smoke <= 1.0 else smoke)
    if "co" in event:
        # 0-400 ppm is mapped into 0-100 for evacuation scoring.
        scores.append(float(event["co"]) / 400.0 * 100.0)
    if "light_loss" in event:
        light_loss = float(event["light_loss"])
        scores.append(light_loss * 100.0 if light_loss <= 1.0 else light_loss)

    if not scores:
        return 0.0
    return _clamp_score(max(scores))


def _apply_radial_risk(
    risk_map: np.ndarray,
    row_indices: np.ndarray,
    col_indices: np.ndarray,
    origin: GridPoint,
    peak_score: float,
    decay: float,
) -> None:
    """Apply an exponential radial field in place."""
    if decay <= 0:
        return
    origin_row, origin_col = origin
    rows, cols = risk_map.shape[:2]
    if not (0 <= origin_row < rows and 0 <= origin_col < cols):
        return

    distance = np.sqrt(
        (row_indices - float(origin_row)) ** 2
        + (col_indices - float(origin_col)) ** 2
    )
    radial_risk = float(peak_score) * np.exp(-distance / float(decay))
    risk_map[:] = np.maximum(risk_map, radial_risk.astype(np.float32))


def compute_risk_map(
    grid_map: np.ndarray,
    fire_points: list[GridPoint] | tuple[GridPoint, ...],
    params: RiskParameters | None = None,
    sensor_events: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    blocked_cells: list[GridPoint] | tuple[GridPoint, ...] | None = None,
) -> np.ndarray:
    """Compute a 0-100 risk score for each grid cell."""
    if params is None:
        params = RiskParameters()
    if params.fire_decay <= 0:
        raise ValueError("fire_decay must be positive.")
    if params.fire_block_radius < 0:
        raise ValueError("fire_block_radius must not be negative.")
    if params.sensor_decay <= 0:
        raise ValueError("sensor_decay must be positive.")

    rows, cols = grid_map.shape[:2]
    risk_map = np.zeros((rows, cols), dtype=np.float32)
    row_indices, col_indices = np.indices((rows, cols), dtype=np.float32)

    for fire_row, fire_col in fire_points:
        _apply_radial_risk(
            risk_map,
            row_indices,
            col_indices,
            (fire_row, fire_col),
            peak_score=100.0,
            decay=params.fire_decay,
        )
        if 0 <= fire_row < rows and 0 <= fire_col < cols:
            risk_map[fire_row, fire_col] = 100.0
        if params.fire_block_radius > 0:
            hard_block = (
                (row_indices - float(fire_row)) ** 2
                + (col_indices - float(fire_col)) ** 2
                <= float(params.fire_block_radius) ** 2
            )
            risk_map[hard_block] = 100.0

    if params.spread_weight > 0 and params.spread_direction is not None:
        spread_row, spread_col = params.spread_direction
        vector_norm = float(np.hypot(spread_row, spread_col))
        if vector_norm > 0:
            unit_row = spread_row / vector_norm
            unit_col = spread_col / vector_norm
            for fire_row, fire_col in fire_points:
                delta_row = row_indices - float(fire_row)
                delta_col = col_indices - float(fire_col)
                distance = np.sqrt(delta_row**2 + delta_col**2)
                direction_score = np.maximum(
                    0.0,
                    (delta_row * unit_row + delta_col * unit_col)
                    / np.maximum(distance, 1.0),
                )
                spread_risk = (
                    100.0
                    * float(params.spread_weight)
                    * direction_score
                    * np.exp(-distance / float(params.fire_decay * 1.45))
                )
                risk_map = np.maximum(risk_map, spread_risk.astype(np.float32))

    for event in sensor_events or ():
        position = event.get("position")
        if not isinstance(position, (list, tuple)) or len(position) < 2:
            continue
        sensor_row = int(position[0])
        sensor_col = int(position[1])
        severity = _normalize_sensor_reading(event) * float(params.sensor_weight)
        radius = float(event.get("radius", params.sensor_decay))
        _apply_radial_risk(
            risk_map,
            row_indices,
            col_indices,
            (sensor_row, sensor_col),
            peak_score=severity,
            decay=radius,
        )

    for blocked_row, blocked_col in blocked_cells or ():
        if not (0 <= blocked_row < rows and 0 <= blocked_col < cols):
            continue
        _apply_radial_risk(
            risk_map,
            row_indices,
            col_indices,
            (blocked_row, blocked_col),
            peak_score=params.blockage_penalty,
            decay=1.5,
        )

    if params.wall_proximity_weight > 0:
        free_mask = (grid_map != int(CellType.WALL)).astype(np.uint8)
        if np.any(free_mask):
            distance_to_wall = cv2.distanceTransform(free_mask, cv2.DIST_L2, 3)
            proximity = np.clip((2.5 - distance_to_wall) / 2.5, 0, 1)
            risk_map = np.maximum(
                risk_map,
                (proximity * params.wall_proximity_weight).astype(np.float32),
            )

    risk_map[grid_map == int(CellType.WALL)] = 0.0
    return np.clip(risk_map, 0.0, 100.0)


def get_risk_score(risk_map: np.ndarray, row: int, col: int) -> float:
    """Return a single cell risk score, treating out-of-bounds as blocked."""
    if row < 0 or col < 0 or row >= risk_map.shape[0] or col >= risk_map.shape[1]:
        return 100.0
    return float(risk_map[row, col])
