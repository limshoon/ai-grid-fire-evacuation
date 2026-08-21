"""Route generation and 16:9 evacuation-guidance composition."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from pathfinding.astar import AStarConfig, find_paths_to_exits
from pathfinding.grid_adapter import build_grid_from_wall_mask

from .semantic_model import SemanticBuildingModel, SemanticObject


def _alpha_composite(base: np.ndarray, overlay: np.ndarray) -> np.ndarray:
    if overlay.shape[2] != 4:
        raise ValueError("Overlay must be BGRA.")
    alpha = overlay[:, :, 3:4].astype(np.float32) / 255.0
    return np.clip(
        overlay[:, :, :3].astype(np.float32) * alpha
        + base.astype(np.float32) * (1.0 - alpha),
        0,
        255,
    ).astype(np.uint8)


def _item_center(item: SemanticObject) -> tuple[float, float]:
    if "point" in item.geometry_mm:
        point = item.geometry_mm["point"]
        return float(point[0]), float(point[1])
    polygon = item.geometry_mm["polygon"]
    return (
        sum(float(point[0]) for point in polygon) / len(polygon),
        sum(float(point[1]) for point in polygon) / len(polygon),
    )


def _simplify_collinear(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if len(points) <= 2:
        return points
    result = [points[0]]
    previous_direction: tuple[int, int] | None = None
    for index in range(1, len(points)):
        dx = int(math.copysign(1, points[index][0] - points[index - 1][0])) if points[index][0] != points[index - 1][0] else 0
        dy = int(math.copysign(1, points[index][1] - points[index - 1][1])) if points[index][1] != points[index - 1][1] else 0
        direction = (dx, dy)
        if previous_direction is not None and direction != previous_direction:
            result.append(points[index - 1])
        previous_direction = direction
    result.append(points[-1])
    return result


def _route_distance_m(
    points: list[tuple[int, int]],
    scale_px_per_mm: float,
) -> float:
    pixels = sum(
        math.dist(points[index - 1], points[index])
        for index in range(1, len(points))
    )
    return pixels / scale_px_per_mm / 1000.0


def compute_default_route(
    model: SemanticBuildingModel,
    routing_mask: np.ndarray,
    *,
    body_radius_mm: float = 250.0,
) -> tuple[dict[str, Any], np.ndarray]:
    """Compute a no-hazard demonstration path using a body-clearance mask."""
    radius_px = max(
        1,
        int(round(body_radius_mm * model.transform.scale_px_per_mm)),
    )
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (radius_px * 2 + 1, radius_px * 2 + 1),
    )
    clearance_mask = cv2.erode(routing_mask, kernel, iterations=1)
    adapter = build_grid_from_wall_mask(
        clearance_mask == 0,
        cell_size=6,
        wall_block_threshold=0.01,
    )
    corridors = model.objects_of_type("Corridor")
    if corridors:
        start_room = max(
            corridors,
            key=lambda item: abs(
                cv2.contourArea(
                    np.asarray(item.geometry_mm["polygon"], dtype=np.float32)
                )
            ),
        )
    else:
        rooms = model.objects_of_type("Room")
        if not rooms:
            raise ValueError("No room or corridor is available for a route start.")
        start_room = max(
            rooms,
            key=lambda item: abs(
                cv2.contourArea(
                    np.asarray(item.geometry_mm["polygon"], dtype=np.float32)
                )
            ),
        )
    start_region = np.zeros_like(clearance_mask)
    start_polygon = np.asarray(
        [
            model.transform.to_pixel((float(point[0]), float(point[1])))
            for point in start_room.geometry_mm["polygon"]
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(start_region, [start_polygon], 255, cv2.LINE_8)
    start_region = cv2.bitwise_and(start_region, clearance_mask)
    if np.any(start_region):
        room_clearance = cv2.distanceTransform(
            (start_region > 0).astype(np.uint8),
            cv2.DIST_L2,
            5,
        )
        _, _, _, maximum_location = cv2.minMaxLoc(room_clearance)
        start_pixel_requested = maximum_location
    else:
        start_pixel_requested = model.transform.to_pixel(_item_center(start_room))
    start_requested_grid = adapter.pixel_to_grid(*start_pixel_requested)
    start_grid = adapter.nearest_walkable_grid(
        *start_requested_grid,
        max_radius_cells=40,
    )
    if start_grid is None:
        raise ValueError("No walkable start point exists in the primary circulation space.")

    exits = [
        item
        for item in model.objects_of_type("Exit")
        if item.attributes.get("available", True)
    ]
    exit_candidates: list[tuple[SemanticObject, tuple[int, int]]] = []
    for exit_item in exits:
        pixel = model.transform.to_pixel(_item_center(exit_item))
        requested = adapter.pixel_to_grid(*pixel)
        snapped = adapter.nearest_walkable_grid(
            *requested,
            max_radius_cells=40,
        )
        if snapped is not None:
            exit_candidates.append((exit_item, snapped))
    if not exit_candidates:
        raise ValueError("No default exit is reachable on the clearance mask.")

    risk_map = np.zeros_like(adapter.grid_map, dtype=np.float32)
    searches = find_paths_to_exits(
        adapter.grid_map,
        start_grid,
        [candidate[1] for candidate in exit_candidates],
        risk_map,
        AStarConfig(
            allow_diagonal=True,
            use_risk_cost=False,
            risk_block_threshold=95.0,
        ),
    )
    viable = [
        (exit_candidates[index][0], result)
        for index, result in enumerate(searches)
        if result.path
    ]
    if not viable:
        raise ValueError("No walkable route to a default exit was found.")
    selected_exit, selected_result = min(
        viable,
        key=lambda pair: pair[1].total_cost,
    )
    dense_pixels = [
        adapter.grid_to_pixel(row, col)
        for row, col in selected_result.path
    ]
    route_pixels = _simplify_collinear(dense_pixels)
    distance_m = _route_distance_m(
        dense_pixels,
        model.transform.scale_px_per_mm,
    )
    route_result = {
        "route_id": f"ROUTE_{model.model_id}",
        "start_space_id": start_room.id,
        "start_model_mm": list(model.transform.to_model(dense_pixels[0])),
        "start_pixel": list(dense_pixels[0]),
        "target_exit_id": selected_exit.id,
        "target_exit_name": selected_exit.attributes.get("label", selected_exit.id),
        "path_model_mm": [
            list(model.transform.to_model(point))
            for point in dense_pixels
        ],
        "path_pixel": [list(point) for point in dense_pixels],
        "display_path_pixel": [list(point) for point in route_pixels],
        "distance_m": round(distance_m, 2),
        "estimated_time_sec": int(math.ceil(distance_m / 1.2)),
        "maximum_risk": 0.0,
        "average_risk": 0.0,
        "body_radius_mm": body_radius_mm,
        "warnings": [],
    }
    return route_result, clearance_mask


def _draw_route_arrows(
    overlay: np.ndarray,
    points: list[tuple[int, int]],
) -> None:
    if len(points) < 2:
        return
    accumulated = 0.0
    next_arrow = 90.0
    for index in range(1, len(points)):
        start = points[index - 1]
        end = points[index]
        segment = math.dist(start, end)
        if segment <= 0:
            continue
        while accumulated + segment >= next_arrow:
            ratio = (next_arrow - accumulated) / segment
            center = (
                int(round(start[0] + (end[0] - start[0]) * ratio)),
                int(round(start[1] + (end[1] - start[1]) * ratio)),
            )
            dx = (end[0] - start[0]) / segment
            dy = (end[1] - start[1]) / segment
            arrow_start = (
                int(round(center[0] - dx * 13)),
                int(round(center[1] - dy * 13)),
            )
            arrow_end = (
                int(round(center[0] + dx * 13)),
                int(round(center[1] + dy * 13)),
            )
            cv2.arrowedLine(
                overlay,
                arrow_start,
                arrow_end,
                (39, 174, 43, 255),
                5,
                cv2.LINE_AA,
                tipLength=0.35,
            )
            next_arrow += 90.0
        accumulated += segment


def render_route_overlay(
    model: SemanticBuildingModel,
    route_result: dict[str, Any],
) -> np.ndarray:
    overlay = np.zeros(
        (
            model.transform.canvas_height,
            model.transform.canvas_width,
            4,
        ),
        dtype=np.uint8,
    )
    points = [
        (int(point[0]), int(point[1]))
        for point in route_result["display_path_pixel"]
    ]
    dense = np.asarray(points, dtype=np.int32)
    if len(dense) >= 2:
        cv2.polylines(
            overlay,
            [dense],
            False,
            (255, 255, 255, 245),
            16,
            cv2.LINE_AA,
        )
        cv2.polylines(
            overlay,
            [dense],
            False,
            (39, 174, 43, 255),
            8,
            cv2.LINE_AA,
        )
        _draw_route_arrows(overlay, points)
    start = tuple(route_result["start_pixel"])
    target = points[-1]
    cv2.circle(overlay, start, 13, (255, 255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(overlay, start, 9, (240, 92, 30, 255), -1, cv2.LINE_AA)
    cv2.circle(overlay, target, 15, (255, 255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(overlay, target, 11, (48, 173, 66, 255), -1, cv2.LINE_AA)
    return overlay


def render_empty_hazard_overlay(model: SemanticBuildingModel) -> np.ndarray:
    """Create a transparent dynamic-hazard channel for runtime composition."""
    return np.zeros(
        (
            model.transform.canvas_height,
            model.transform.canvas_width,
            4,
        ),
        dtype=np.uint8,
    )


def compose_guidance_map(
    base: np.ndarray,
    route_overlay: np.ndarray,
    hazard_overlay: np.ndarray,
    route_result: dict[str, Any],
) -> np.ndarray:
    final = _alpha_composite(base, hazard_overlay)
    final = _alpha_composite(final, route_overlay)
    cv2.rectangle(final, (740, 966), (1260, 1055), (255, 255, 255), -1)
    cv2.rectangle(final, (740, 966), (1260, 1055), (210, 216, 213), 1)
    cv2.putText(
        final,
        f"EXIT: {route_result['target_exit_name']}",
        (760, 994),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (39, 47, 44),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        final,
        (
            f"DISTANCE {route_result['distance_m']:.1f} m   "
            f"EST. {route_result['estimated_time_sec']} sec"
        ),
        (760, 1022),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (39, 47, 44),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        final,
        "ROUTE STATUS: READY / AUTOMATIC RE-ROUTING ENABLED",
        (760, 1045),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (42, 122, 57),
        1,
        cv2.LINE_AA,
    )
    return final
