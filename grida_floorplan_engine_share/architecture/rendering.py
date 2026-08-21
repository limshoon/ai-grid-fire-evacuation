"""Render every image layer from the same SemanticBuildingModel."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image

from image_io import write_image

from .semantic_model import ModelTransform, SemanticBuildingModel, SemanticObject


BLOCKING_OBJECT_TYPES = {
    "ExteriorWall",
    "InteriorWall",
    "FireRatedWall",
    "Column",
    "StairVoid",
    "ElevatorCore",
    "Shaft",
    "StorageRack",
    "FixedEquipment",
    "Furniture",
    "SanitaryFixture",
}


def _points(
    transform: ModelTransform,
    polygon: Iterable[Iterable[float]],
) -> np.ndarray:
    return np.asarray(
        [
            transform.to_pixel((float(point[0]), float(point[1])))
            for point in polygon
        ],
        dtype=np.int32,
    )


def _polygon_center(polygon: list[list[float]] | list[tuple[float, float]]) -> tuple[float, float]:
    return (
        sum(float(point[0]) for point in polygon) / len(polygon),
        sum(float(point[1]) for point in polygon) / len(polygon),
    )


def _opening_rect(
    item: SemanticObject,
    *,
    crossing_depth_mm: float = 700.0,
) -> list[tuple[float, float]]:
    center_x, center_y = item.geometry_mm["center"]
    width = float(item.geometry_mm["width_mm"])
    half_width = width / 2.0
    half_depth = crossing_depth_mm / 2.0
    if item.geometry_mm["orientation"] == "horizontal":
        return [
            (center_x - half_width, center_y - half_depth),
            (center_x + half_width, center_y - half_depth),
            (center_x + half_width, center_y + half_depth),
            (center_x - half_width, center_y + half_depth),
        ]
    return [
        (center_x - half_depth, center_y - half_width),
        (center_x + half_depth, center_y - half_width),
        (center_x + half_depth, center_y + half_width),
        (center_x - half_depth, center_y + half_width),
    ]


def render_routing_mask(model: SemanticBuildingModel) -> np.ndarray:
    """Render strict 8-bit BLOCKED=0 / WALKABLE=255 routing data."""
    transform = model.transform
    mask = np.zeros(
        (transform.canvas_height, transform.canvas_width),
        dtype=np.uint8,
    )
    cv2.fillPoly(
        mask,
        [_points(transform, model.footprint.geometry_mm["polygon"])],
        255,
        lineType=cv2.LINE_8,
    )
    for item in model.objects:
        if (
            item.object_type not in BLOCKING_OBJECT_TYPES
            or not item.blocks_navigation
            or "polygon" not in item.geometry_mm
        ):
            continue
        polygon = _points(transform, item.geometry_mm["polygon"])
        if polygon.shape[0] >= 3:
            cv2.fillPoly(mask, [polygon], 0, lineType=cv2.LINE_8)
    for item in model.objects_of_type("DoorOpening"):
        if item.attributes.get("state", "OPEN") != "OPEN":
            continue
        cv2.fillPoly(
            mask,
            [_points(transform, _opening_rect(item))],
            255,
            lineType=cv2.LINE_8,
        )
    return mask


def render_wall_only_mask(model: SemanticBuildingModel) -> np.ndarray:
    transform = model.transform
    mask = np.zeros(
        (transform.canvas_height, transform.canvas_width),
        dtype=np.uint8,
    )
    for item in model.objects_of_type(
        "ExteriorWall",
        "InteriorWall",
        "FireRatedWall",
    ):
        cv2.fillPoly(
            mask,
            [_points(transform, item.geometry_mm["polygon"])],
            255,
            lineType=cv2.LINE_8,
        )
    return mask


def render_blocked_reference(model: SemanticBuildingModel) -> np.ndarray:
    """Re-rasterize display geometry for layer-alignment comparison."""
    return render_routing_mask(model)


def _draw_grid(image: np.ndarray, model: SemanticBuildingModel) -> None:
    transform = model.transform
    for item in model.structural_grid:
        start, end = item.geometry_mm["line"]
        p1 = transform.to_pixel(tuple(start))
        p2 = transform.to_pixel(tuple(end))
        cv2.line(image, p1, p2, (220, 224, 226), 1, cv2.LINE_AA)
        axis = str(item.attributes.get("axis", ""))
        cv2.circle(image, p1, 11, (140, 146, 150), 1, cv2.LINE_AA)
        cv2.putText(
            image,
            axis,
            (p1[0] - 5, p1[1] + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (90, 96, 100),
            1,
            cv2.LINE_AA,
        )


def _draw_room_fills(image: np.ndarray, model: SemanticBuildingModel) -> None:
    transform = model.transform
    for item in model.objects_of_type("Room", "Corridor"):
        polygon = _points(transform, item.geometry_mm["polygon"])
        if item.object_type == "Corridor":
            color = (252, 252, 248)
        elif item.display_style == "wet_room":
            color = (250, 247, 238)
        elif item.display_style == "program_zone":
            color = (248, 251, 252)
        else:
            color = (255, 255, 253)
        cv2.fillPoly(image, [polygon], color, lineType=cv2.LINE_AA)


def _draw_wall_objects(image: np.ndarray, model: SemanticBuildingModel) -> None:
    transform = model.transform
    for item in model.objects_of_type(
        "ExteriorWall",
        "InteriorWall",
        "FireRatedWall",
        "Column",
    ):
        polygon = item.geometry_mm.get("polygon")
        if not polygon:
            continue
        color = (28, 31, 29)
        cv2.fillPoly(
            image,
            [_points(transform, polygon)],
            color,
            lineType=cv2.LINE_AA,
        )


def _draw_door(image: np.ndarray, item: SemanticObject, transform: ModelTransform) -> None:
    rect = _points(transform, _opening_rect(item))
    cv2.fillPoly(image, [rect], (255, 255, 255), lineType=cv2.LINE_AA)
    center_x, center_y = item.geometry_mm["center"]
    width = float(item.geometry_mm["width_mm"])
    hinge_sign = int(item.attributes.get("hinge", -1))
    swing_sign = int(item.attributes.get("swing", 1))
    if item.geometry_mm["orientation"] == "horizontal":
        hinge = (center_x + hinge_sign * width / 2.0, center_y)
        closed_end = (center_x - hinge_sign * width / 2.0, center_y)
        open_end = (hinge[0], center_y + swing_sign * width)
        start_angle = 0 if hinge_sign < 0 else 180
        end_angle = 90 * swing_sign if hinge_sign < 0 else 180 - 90 * swing_sign
    else:
        hinge = (center_x, center_y + hinge_sign * width / 2.0)
        closed_end = (center_x, center_y - hinge_sign * width / 2.0)
        open_end = (center_x + swing_sign * width, hinge[1])
        start_angle = 90 if hinge_sign < 0 else 270
        end_angle = 0 if swing_sign > 0 else 180
    hinge_px = transform.to_pixel(hinge)
    open_px = transform.to_pixel(open_end)
    closed_px = transform.to_pixel(closed_end)
    cv2.line(image, hinge_px, open_px, (68, 71, 70), 2, cv2.LINE_AA)
    radius_px = max(3, int(round(width * transform.scale_px_per_mm)))
    cv2.ellipse(
        image,
        hinge_px,
        (radius_px, radius_px),
        0,
        float(start_angle),
        float(end_angle),
        (150, 153, 151),
        1,
        cv2.LINE_AA,
    )
    cv2.circle(image, hinge_px, 2, (55, 58, 57), -1, cv2.LINE_AA)
    cv2.line(image, hinge_px, closed_px, (190, 190, 186), 1, cv2.LINE_AA)


def _draw_windows(image: np.ndarray, model: SemanticBuildingModel) -> None:
    transform = model.transform
    for item in model.objects_of_type("WindowOpening"):
        center_x, center_y = item.geometry_mm["center"]
        width = float(item.geometry_mm["width_mm"])
        half = width / 2.0
        offset = 75.0
        if item.geometry_mm["orientation"] == "horizontal":
            pairs = [
                ((center_x - half, center_y - offset), (center_x + half, center_y - offset)),
                ((center_x - half, center_y + offset), (center_x + half, center_y + offset)),
            ]
        else:
            pairs = [
                ((center_x - offset, center_y - half), (center_x - offset, center_y + half)),
                ((center_x + offset, center_y - half), (center_x + offset, center_y + half)),
            ]
        for start, end in pairs:
            cv2.line(
                image,
                transform.to_pixel(start),
                transform.to_pixel(end),
                (155, 123, 76),
                2,
                cv2.LINE_AA,
            )


def _draw_furniture(image: np.ndarray, model: SemanticBuildingModel) -> None:
    transform = model.transform
    for item in model.objects_of_type(
        "Furniture",
        "FixedEquipment",
        "StorageRack",
        "SanitaryFixture",
    ):
        polygon = item.geometry_mm.get("polygon")
        if not polygon:
            continue
        points = _points(transform, polygon)
        if item.object_type == "SanitaryFixture":
            color = (145, 151, 150)
        elif item.object_type == "StorageRack":
            color = (120, 127, 126)
        else:
            color = (165, 170, 168)
        cv2.polylines(image, [points], True, color, 1, cv2.LINE_AA)
        if item.object_type in {"StorageRack", "FixedEquipment"}:
            x1, y1 = points.min(axis=0)
            x2, y2 = points.max(axis=0)
            cv2.line(
                image,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                color,
                1,
                cv2.LINE_AA,
            )


def _draw_stairs(image: np.ndarray, model: SemanticBuildingModel) -> None:
    transform = model.transform
    for item in model.objects_of_type("StairVoid"):
        points = _points(transform, item.geometry_mm["polygon"])
        cv2.fillPoly(image, [points], (238, 240, 239), cv2.LINE_AA)
        cv2.polylines(image, [points], True, (85, 90, 89), 1, cv2.LINE_AA)
    for item in model.objects_of_type("StairLanding"):
        points = _points(transform, item.geometry_mm["polygon"])
        cv2.fillPoly(image, [points], (249, 249, 247), cv2.LINE_AA)
        cv2.polylines(image, [points], True, (70, 75, 73), 1, cv2.LINE_AA)
    for item in model.objects_of_type("StairFlight"):
        points = _points(transform, item.geometry_mm["polygon"])
        cv2.fillPoly(image, [points], (252, 252, 250), cv2.LINE_AA)
        cv2.polylines(image, [points], True, (61, 66, 64), 1, cv2.LINE_AA)
        x1, y1 = points.min(axis=0)
        x2, y2 = points.max(axis=0)
        risers = int(item.attributes.get("riser_count", 10))
        vertical = (y2 - y1) >= (x2 - x1)
        for step in range(1, risers):
            ratio = step / risers
            if vertical:
                y = int(round(y1 + (y2 - y1) * ratio))
                cv2.line(
                    image,
                    (int(x1), y),
                    (int(x2), y),
                    (95, 101, 99),
                    1,
                    cv2.LINE_AA,
                )
            else:
                x = int(round(x1 + (x2 - x1) * ratio))
                cv2.line(
                    image,
                    (x, int(y1)),
                    (x, int(y2)),
                    (95, 101, 99),
                    1,
                    cv2.LINE_AA,
                )
    for core in model.objects_of_type("StairCore"):
        polygon = core.geometry_mm["polygon"]
        center = transform.to_pixel(_polygon_center(polygon))
        cv2.arrowedLine(
            image,
            (center[0], center[1] + 24),
            (center[0], center[1] - 24),
            (38, 74, 82),
            2,
            cv2.LINE_AA,
            tipLength=0.25,
        )
        cv2.putText(
            image,
            "UP / DN",
            (center[0] - 26, center[1] + 39),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (38, 74, 82),
            1,
            cv2.LINE_AA,
        )


def _draw_room_labels(image: np.ndarray, model: SemanticBuildingModel) -> None:
    transform = model.transform
    for item in model.objects_of_type("Room", "Corridor"):
        if item.display_style == "program_zone":
            continue
        if item.display_style == "wet_room":
            label = "BATH"
        else:
            label = str(item.attributes.get("label", item.id))
        polygon = item.geometry_mm["polygon"]
        center = transform.to_pixel(_polygon_center(polygon))
        font_scale = 0.28 if item.display_style == "wet_room" else 0.34 if len(label) > 18 else 0.42
        (width, height), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            1,
        )
        cv2.putText(
            image,
            label,
            (center[0] - width // 2, center[1] + height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (91, 96, 94),
            1,
            cv2.LINE_AA,
        )


def _draw_exits(image: np.ndarray, model: SemanticBuildingModel) -> None:
    transform = model.transform
    for index, item in enumerate(model.objects_of_type("Exit"), start=1):
        point = transform.to_pixel(tuple(item.geometry_mm["point"]))
        cv2.circle(image, point, 8, (50, 159, 75), -1, cv2.LINE_AA)
        cv2.circle(image, point, 10, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(
            image,
            f"EXIT {index}",
            (point[0] + 12, point[1] - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (38, 126, 56),
            1,
            cv2.LINE_AA,
        )


def _draw_north_arrow(image: np.ndarray) -> None:
    cv2.arrowedLine(
        image,
        (1860, 150),
        (1860, 82),
        (25, 71, 100),
        4,
        cv2.LINE_AA,
        tipLength=0.2,
    )
    cv2.putText(
        image,
        "N",
        (1852, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (25, 71, 100),
        2,
        cv2.LINE_AA,
    )


def _draw_technical_annotations(
    image: np.ndarray,
    model: SemanticBuildingModel,
) -> None:
    transform = model.transform
    min_x, min_y, max_x, max_y = transform.model_bounds_mm
    top_left = transform.to_pixel((min_x, min_y))
    top_right = transform.to_pixel((max_x, min_y))
    dimension_y = max(28, top_left[1] - 26)
    cv2.line(
        image,
        (top_left[0], dimension_y),
        (top_right[0], dimension_y),
        (87, 92, 90),
        1,
        cv2.LINE_AA,
    )
    for x in (top_left[0], top_right[0]):
        cv2.line(
            image,
            (x, dimension_y - 6),
            (x, top_left[1]),
            (87, 92, 90),
            1,
            cv2.LINE_AA,
        )
        cv2.line(
            image,
            (x - 4, dimension_y - 4),
            (x + 4, dimension_y + 4),
            (87, 92, 90),
            1,
            cv2.LINE_AA,
        )
    value = f"{int(round(max_x - min_x))}"
    (text_width, _), _ = cv2.getTextSize(
        value,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        1,
    )
    cv2.putText(
        image,
        value,
        ((top_left[0] + top_right[0] - text_width) // 2, dimension_y - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (70, 75, 73),
        1,
        cv2.LINE_AA,
    )
    title_top = 960
    cv2.rectangle(image, (1060, title_top), (1890, 1060), (62, 67, 65), 1)
    cv2.line(image, (1060, 1002), (1890, 1002), (62, 67, 65), 1)
    cv2.line(image, (1430, 1002), (1430, 1060), (62, 67, 65), 1)
    cv2.line(image, (1660, 1002), (1660, 1060), (62, 67, 65), 1)
    cv2.putText(
        image,
        "RESEARCH EVACUATION FLOOR PLAN",
        (1078, 986),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (50, 54, 53),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        model.source_plan_name.rsplit(".", 1)[0].upper(),
        (1078, 1025),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (50, 54, 53),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        f"SHEET A-101  SCALE {model.program_input.technical_scale}",
        (1078, 1047),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (50, 54, 53),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        "NEEDS MANUAL REVIEW",
        (1450, 1036),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (40, 91, 170),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        "NOT FOR CONSTRUCTION",
        (1674, 1036),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (42, 87, 174),
        1,
        cv2.LINE_AA,
    )


def _draw_guidance_footer(image: np.ndarray) -> None:
    cv2.rectangle(image, (0, 948), (1920, 1080), (247, 249, 248), -1)
    cv2.line(image, (0, 948), (1920, 948), (217, 222, 220), 1)
    cv2.putText(
        image,
        "EVACUATION GUIDANCE MAP  |  NOT FOR CONSTRUCTION",
        (60, 1000),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (42, 49, 47),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        "Digital guidance view - dimensions and print scale intentionally hidden",
        (60, 1030),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (94, 101, 98),
        1,
        cv2.LINE_AA,
    )
    cv2.circle(image, (1330, 995), 7, (255, 80, 45), -1, cv2.LINE_AA)
    cv2.putText(
        image,
        "YOU ARE HERE",
        (1344, 1000),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (69, 75, 73),
        1,
        cv2.LINE_AA,
    )
    cv2.line(image, (1515, 995), (1570, 995), (42, 183, 36), 6, cv2.LINE_AA)
    cv2.putText(
        image,
        "SAFE ROUTE",
        (1582, 1000),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (69, 75, 73),
        1,
        cv2.LINE_AA,
    )


def render_display(
    model: SemanticBuildingModel,
    *,
    mode: str = "GUIDANCE_MAP_MODE",
) -> np.ndarray:
    """Render technical or guidance display from semantic objects."""
    transform = model.transform
    image = np.full(
        (transform.canvas_height, transform.canvas_width, 3),
        255,
        dtype=np.uint8,
    )
    cv2.fillPoly(
        image,
        [_points(transform, model.footprint.geometry_mm["polygon"])],
        (253, 253, 250),
        cv2.LINE_AA,
    )
    if mode == "TECHNICAL_DRAWING_MODE":
        _draw_grid(image, model)
    _draw_room_fills(image, model)
    _draw_wall_objects(image, model)
    for item in model.objects_of_type("DoorOpening"):
        _draw_door(image, item, transform)
    _draw_windows(image, model)
    _draw_stairs(image, model)
    _draw_furniture(image, model)
    _draw_room_labels(image, model)
    _draw_exits(image, model)
    _draw_north_arrow(image)
    if mode == "TECHNICAL_DRAWING_MODE":
        _draw_technical_annotations(image, model)
    else:
        _draw_guidance_footer(image)
    return image


def render_display_svg(
    model: SemanticBuildingModel,
    *,
    mode: str = "GUIDANCE_MAP_MODE",
) -> str:
    """Create an editable SVG using the exact same model transform."""
    transform = model.transform
    elements = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{transform.canvas_width}" height="{transform.canvas_height}" '
            f'viewBox="0 0 {transform.canvas_width} {transform.canvas_height}">'
        ),
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    def polygon_element(
        polygon: list[list[float]] | list[tuple[float, float]],
        *,
        fill: str,
        stroke: str = "none",
        stroke_width: int = 0,
    ) -> str:
        points = " ".join(
            f"{x},{y}"
            for x, y in (
                transform.to_pixel((float(point[0]), float(point[1])))
                for point in polygon
            )
        )
        return (
            f'<polygon points="{points}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{stroke_width}"/>'
        )

    elements.append(
        polygon_element(
            model.footprint.geometry_mm["polygon"],
            fill="#fdfdfa",
        )
    )
    if mode == "TECHNICAL_DRAWING_MODE":
        for item in model.structural_grid:
            start, end = item.geometry_mm["line"]
            x1, y1 = transform.to_pixel(tuple(start))
            x2, y2 = transform.to_pixel(tuple(end))
            elements.append(
                f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                'stroke="#dce0e2" stroke-width="1"/>'
            )
    for item in model.objects_of_type("Room", "Corridor"):
        elements.append(
            polygon_element(
                item.geometry_mm["polygon"],
                fill="#ffffff" if item.object_type == "Room" else "#fcfcf8",
            )
        )
    for item in model.objects_of_type(
        "ExteriorWall",
        "InteriorWall",
        "FireRatedWall",
        "Column",
    ):
        elements.append(
            polygon_element(item.geometry_mm["polygon"], fill="#1c1f1d")
        )
    for item in model.objects_of_type("DoorOpening"):
        elements.append(polygon_element(_opening_rect(item), fill="#ffffff"))
    for item in model.objects_of_type(
        "Furniture",
        "FixedEquipment",
        "StorageRack",
        "SanitaryFixture",
        "StairFlight",
        "StairLanding",
        "StairVoid",
    ):
        polygon = item.geometry_mm.get("polygon")
        if polygon:
            elements.append(
                polygon_element(
                    polygon,
                    fill="none",
                    stroke="#8f9693",
                    stroke_width=1,
                )
            )
    for item in model.objects_of_type("Room", "Corridor"):
        label = html.escape(str(item.attributes.get("label", item.id)))
        x, y = transform.to_pixel(_polygon_center(item.geometry_mm["polygon"]))
        elements.append(
            f'<text x="{x}" y="{y}" font-family="Arial" font-size="11" '
            f'text-anchor="middle" fill="#5b605e">{label}</text>'
        )
    for item in model.objects_of_type("Exit"):
        x, y = transform.to_pixel(tuple(item.geometry_mm["point"]))
        elements.append(
            f'<circle cx="{x}" cy="{y}" r="8" fill="#329f4b"/>'
        )
    footer = (
        "TECHNICAL DRAWING - NOT FOR CONSTRUCTION"
        if mode == "TECHNICAL_DRAWING_MODE"
        else "EVACUATION GUIDANCE MAP - NOT FOR CONSTRUCTION"
    )
    elements.append(
        f'<text x="60" y="1030" font-family="Arial" font-size="18" '
        f'fill="#2b3330">{footer}</text>'
    )
    elements.append("</svg>")
    return "\n".join(elements)


def save_pdf(image: np.ndarray, path: Path) -> None:
    """Save a portable research sheet PDF from the technical raster."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(path, "PDF", resolution=150.0)


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not write_image(path, image):
        raise IOError(f"Failed to write image: {path}")
