"""Visualization helpers for DEADCAT route planning."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from image_io import read_image, write_image
from .grid_adapter import GridAdapter, GridPoint, PixelPoint


GREEN = (8, 195, 42)
LIGHT_GREEN = (120, 220, 120)
BLUE = (255, 80, 20)
RED = (20, 20, 245)
YELLOW = (0, 210, 255)
ORANGE = (0, 130, 255)
PURPLE = (210, 90, 180)
GRAY = (135, 135, 135)
WHITE = (245, 245, 245)
INK = (39, 47, 44)
PANEL_BORDER = (210, 216, 213)
STATUS_GREEN = (42, 122, 57)


def load_base_image(
    image_path: str | Path,
    image_width: int,
    image_height: int,
) -> np.ndarray:
    """Load the original image and resize it to the processed mask size."""
    image = read_image(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to load image for route visualization: {image_path}")
    if image.shape[1] == image_width and image.shape[0] == image_height:
        return image
    return cv2.resize(image, (image_width, image_height), interpolation=cv2.INTER_AREA)


def draw_risk_overlay(
    image: np.ndarray,
    risk_map: np.ndarray,
    adapter: GridAdapter,
    alpha_scale: float = 0.62,
) -> np.ndarray:
    """Overlay red risk heatmap on an image."""
    risk_pixels = cv2.resize(
        risk_map.astype(np.float32),
        (adapter.image_width, adapter.image_height),
        interpolation=cv2.INTER_LINEAR,
    )
    alpha = np.clip(risk_pixels / 100.0, 0.0, 1.0) * alpha_scale
    red_layer = np.zeros_like(image, dtype=np.uint8)
    red_layer[:, :] = RED
    blended = image.astype(np.float32) * (1.0 - alpha[..., None]) + red_layer.astype(
        np.float32
    ) * alpha[..., None]
    return np.clip(blended, 0, 255).astype(np.uint8)


def draw_path(
    image: np.ndarray,
    adapter: GridAdapter,
    path: list[GridPoint],
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    """Draw a grid path as a pixel polyline."""
    if len(path) < 2:
        return
    points = np.array(
        [adapter.grid_to_pixel(row, col) for row, col in path],
        dtype=np.int32,
    )
    cv2.polylines(image, [points], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)


def draw_marker(
    image: np.ndarray,
    point: PixelPoint,
    label: str,
    color: tuple[int, int, int],
    radius: int = 9,
) -> None:
    """Draw a labeled route point marker."""
    x, y = point
    cv2.circle(image, (x, y), radius, color, thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(image, (x, y), radius + 2, WHITE, thickness=2, lineType=cv2.LINE_AA)
    cv2.putText(
        image,
        label,
        (x + radius + 4, y - radius - 3),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        WHITE,
        2,
        cv2.LINE_AA,
    )


def draw_unavailable_exit(
    image: np.ndarray,
    point: PixelPoint,
) -> None:
    """Draw a cancelled-exit marker for a fire-blocked egress target."""
    x, y = point
    radius = 13
    cv2.circle(image, (x, y), radius, RED, thickness=3, lineType=cv2.LINE_AA)
    cv2.line(
        image,
        (x - 9, y - 9),
        (x + 9, y + 9),
        RED,
        thickness=3,
        lineType=cv2.LINE_AA,
    )
    cv2.line(
        image,
        (x + 9, y - 9),
        (x - 9, y + 9),
        RED,
        thickness=3,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        image,
        "UNAVAILABLE",
        (x + 17, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        RED,
        1,
        cv2.LINE_AA,
    )


def draw_route_points(
    image: np.ndarray,
    adapter: GridAdapter,
    start: GridPoint,
    exits: list[GridPoint],
    fires: list[GridPoint],
    selected_exit: GridPoint | None,
    blocked: list[GridPoint] | None = None,
    sensors: list[dict[str, object]] | None = None,
    unavailable_exits: list[GridPoint] | None = None,
) -> None:
    """Draw start, exits, fire points, and selected exit emphasis."""
    draw_marker(image, adapter.grid_to_pixel(*start), "S", BLUE, radius=10)
    for exit_point in exits:
        is_selected = selected_exit == exit_point
        draw_marker(
            image,
            adapter.grid_to_pixel(*exit_point),
            "E",
            GREEN if is_selected else LIGHT_GREEN,
            radius=12 if is_selected else 8,
        )
    for fire_point in fires:
        draw_marker(image, adapter.grid_to_pixel(*fire_point), "F", RED, radius=10)
    for blocked_point in blocked or []:
        draw_marker(image, adapter.grid_to_pixel(*blocked_point), "B", ORANGE, radius=7)
    for sensor in sensors or []:
        position = sensor.get("position") if isinstance(sensor, dict) else None
        if not isinstance(position, (list, tuple)) or len(position) < 2:
            continue
        draw_marker(
            image,
            adapter.grid_to_pixel(int(position[0]), int(position[1])),
            "T",
            PURPLE,
            radius=7,
        )
    for exit_point in unavailable_exits or []:
        draw_unavailable_exit(image, adapter.grid_to_pixel(*exit_point))


def draw_guidance_panel(
    image: np.ndarray,
    route_info: dict[str, Any],
) -> None:
    """Draw runtime exit, distance, ETA, and re-routing status information."""
    height, width = image.shape[:2]
    if width < 900 or height < 600:
        return

    panel_width = min(560, width - 80)
    panel_height = 92
    x1 = max(40, (width - panel_width) // 2)
    y1 = max(30, height - panel_height - 25)
    x2 = x1 + panel_width
    y2 = y1 + panel_height
    cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 255), -1)
    cv2.rectangle(image, (x1, y1), (x2, y2), PANEL_BORDER, 1)

    exit_name = str(route_info.get("selected_exit_name") or "SELECTED SAFE EXIT")
    cv2.putText(
        image,
        f"EXIT: {exit_name[:54]}",
        (x1 + 20, y1 + 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        INK,
        1,
        cv2.LINE_AA,
    )

    distance_m = route_info.get("distance_m")
    eta_sec = route_info.get("estimated_time_sec")
    if isinstance(distance_m, (int, float)) and isinstance(eta_sec, (int, float)):
        metric_text = f"DISTANCE {float(distance_m):.1f} m   EST. {int(eta_sec)} sec"
    else:
        metric_text = "DISTANCE: DRAWING SCALE REQUIRED"
    cv2.putText(
        image,
        metric_text,
        (x1 + 20, y1 + 57),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        INK,
        1,
        cv2.LINE_AA,
    )

    route_status = str(
        route_info.get("route_status")
        or "READY / AUTOMATIC RE-ROUTING ENABLED"
    )
    cv2.putText(
        image,
        f"ROUTE STATUS: {route_status[:62]}",
        (x1 + 20, y1 + 79),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        STATUS_GREEN,
        1,
        cv2.LINE_AA,
    )


def save_route_visualizations(
    base_image: np.ndarray,
    adapter: GridAdapter,
    risk_map: np.ndarray,
    start: GridPoint,
    exits: list[GridPoint],
    fires: list[GridPoint],
    risk_path: list[GridPoint],
    shortest_path: list[GridPoint],
    selected_exit: GridPoint | None,
    output_dir: str | Path,
    blocked: list[GridPoint] | None = None,
    sensors: list[dict[str, object]] | None = None,
    unavailable_exits: list[GridPoint] | None = None,
    route_info: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Save risk map, final route, and route-comparison images."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    risk_overlay = draw_risk_overlay(base_image.copy(), risk_map, adapter)
    draw_route_points(
        risk_overlay,
        adapter,
        start,
        exits,
        fires,
        selected_exit,
        blocked,
        sensors,
        unavailable_exits,
    )
    risk_map_path = output_path / "risk_map.png"
    if not write_image(risk_map_path, risk_overlay):
        raise IOError(f"Failed to save image: {risk_map_path}")

    final_route = risk_overlay.copy()
    draw_path(final_route, adapter, risk_path, WHITE, thickness=11)
    draw_path(final_route, adapter, risk_path, GREEN, thickness=5)
    draw_route_points(
        final_route,
        adapter,
        start,
        exits,
        fires,
        selected_exit,
        blocked,
        sensors,
        unavailable_exits,
    )
    if route_info:
        draw_guidance_panel(final_route, route_info)
    final_route_path = output_path / "final_route.png"
    if not write_image(final_route_path, final_route):
        raise IOError(f"Failed to save image: {final_route_path}")

    comparison = risk_overlay.copy()
    draw_path(comparison, adapter, shortest_path, YELLOW, thickness=3)
    draw_path(comparison, adapter, risk_path, GREEN, thickness=5)
    draw_route_points(
        comparison,
        adapter,
        start,
        exits,
        fires,
        selected_exit,
        blocked,
        sensors,
        unavailable_exits,
    )
    cv2.putText(
        comparison,
        "YELLOW: shortest / GREEN: DEADCAT risk-aware",
        (18, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        WHITE,
        2,
        cv2.LINE_AA,
    )
    route_comparison_path = output_path / "route_comparison.png"
    if not write_image(route_comparison_path, comparison):
        raise IOError(f"Failed to save image: {route_comparison_path}")

    return {
        "risk_map": str(risk_map_path),
        "final_route": str(final_route_path),
        "route_comparison": str(route_comparison_path),
    }
