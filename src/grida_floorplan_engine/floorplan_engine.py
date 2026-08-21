"""GRIDA floorplan image processing MVP.

This module extracts wall masks, walkable masks, skeleton centerlines, key node
candidates, and a NetworkX pixel graph from simple floorplan images.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
from pathlib import Path
from typing import Any

import cv2
import networkx as nx
import numpy as np
from skimage.morphology import remove_small_holes, remove_small_objects, skeletonize

from image_io import read_image, write_image


_REMOVE_SMALL_OBJECTS_PARAMS = inspect.signature(remove_small_objects).parameters
_REMOVE_SMALL_HOLES_PARAMS = inspect.signature(remove_small_holes).parameters


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image from disk and raise a clear error if loading fails."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file does not exist: {path}")

    image = read_image(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read image. Check file format/path: {path}")
    return image


def resize_keep_aspect(image: np.ndarray, max_size: int = 1200) -> np.ndarray:
    """Resize an image while preserving aspect ratio when its longest side is too large."""
    if max_size <= 0:
        raise ValueError("max_size must be a positive integer.")

    height, width = image.shape[:2]
    longest_side = max(height, width)
    if longest_side <= max_size:
        return image

    scale = max_size / float(longest_side)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)


def _filter_wall_components(
    mask: np.ndarray,
    min_area: int,
    min_length: int,
    min_thickness: float,
    use_structure_filter: bool = True,
) -> np.ndarray:
    """Remove small or annotation-like components from a uint8 wall candidate mask."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask, dtype=np.uint8)

    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        length = max(width, height)
        estimated_thickness = area / max(1, length)

        if area < min_area:
            continue

        if use_structure_filter:
            if length < min_length:
                continue
            if estimated_thickness < min_thickness:
                continue

        cleaned[labels == label] = 255

    return cleaned


def remove_door_swing_candidates(
    mask: np.ndarray,
    min_wall_length: int,
) -> np.ndarray:
    """Remove small door-swing arcs and short leaf symbols from wall candidates."""
    mask_uint8 = (mask > 0).astype(np.uint8) * 255
    height, width = mask_uint8.shape[:2]
    image_area = height * width
    min_dimension = min(height, width)

    line_span = max(12, int(min_wall_length))
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (line_span, 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, line_span))
    horizontal_lines = cv2.morphologyEx(
        mask_uint8, cv2.MORPH_OPEN, horizontal_kernel, iterations=1
    )
    vertical_lines = cv2.morphologyEx(
        mask_uint8, cv2.MORPH_OPEN, vertical_kernel, iterations=1
    )
    long_wall_lines = cv2.bitwise_or(horizontal_lines, vertical_lines)

    if cv2.countNonZero(long_wall_lines) == 0:
        return mask_uint8

    buffer_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    wall_buffer = cv2.dilate(long_wall_lines, buffer_kernel, iterations=1)
    symbol_candidate = cv2.bitwise_and(mask_uint8, cv2.bitwise_not(wall_buffer))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        symbol_candidate, connectivity=8
    )
    cleaned = mask_uint8.copy()
    max_symbol_side = max(24, min(140, int(min_dimension * 0.11)))
    max_symbol_area = max(24, int(image_area * 0.0016))
    near_wall_kernel_size = max(7, min(31, int(max_symbol_side * 0.35)))
    if near_wall_kernel_size % 2 == 0:
        near_wall_kernel_size += 1
    near_wall_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (near_wall_kernel_size, near_wall_kernel_size)
    )

    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        component_width = int(stats[label, cv2.CC_STAT_WIDTH])
        component_height = int(stats[label, cv2.CC_STAT_HEIGHT])
        max_side = max(component_width, component_height)
        if area <= 0 or max_side > max_symbol_side or area > max_symbol_area:
            continue

        fill_ratio = area / max(1, component_width * component_height)
        component_mask = (labels == label).astype(np.uint8) * 255
        near_wall = cv2.bitwise_and(
            cv2.dilate(component_mask, near_wall_kernel, iterations=1),
            long_wall_lines,
        )
        is_thin_symbol = fill_ratio < 0.55
        if cv2.countNonZero(near_wall) == 0 and not is_thin_symbol:
            continue

        cleaned[labels == label] = 0

    return cleaned


def remove_short_wall_spurs(
    mask: np.ndarray,
    max_branch_length: int,
) -> np.ndarray:
    """Trim short dead-end branches that usually come from door swing symbols."""
    mask_uint8 = (mask > 0).astype(np.uint8) * 255
    skeleton = skeletonize(mask_uint8 > 0).astype(bool)
    if not np.any(skeleton):
        return mask_uint8

    neighbor_count = _count_skeleton_neighbors(skeleton)
    endpoints = np.argwhere(np.logical_and(skeleton, neighbor_count == 1))
    neighbor_offsets = [
        (-1, -1),
        (0, -1),
        (1, -1),
        (-1, 0),
        (1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
    ]
    height, width = skeleton.shape[:2]
    removal_mask = np.zeros_like(mask_uint8)

    for endpoint_y, endpoint_x in endpoints:
        previous: tuple[int, int] | None = None
        current = (int(endpoint_x), int(endpoint_y))
        path: list[tuple[int, int]] = [current]
        reached_junction = False

        for _ in range(max_branch_length + 1):
            current_x, current_y = current
            neighbors: list[tuple[int, int]] = []
            for dx, dy in neighbor_offsets:
                neighbor_x = current_x + dx
                neighbor_y = current_y + dy
                if (
                    neighbor_x < 0
                    or neighbor_y < 0
                    or neighbor_x >= width
                    or neighbor_y >= height
                    or not skeleton[neighbor_y, neighbor_x]
                ):
                    continue
                neighbor = (neighbor_x, neighbor_y)
                if previous is None or neighbor != previous:
                    neighbors.append(neighbor)

            if previous is not None and len(neighbors) != 1:
                reached_junction = len(neighbors) > 1
                break
            if previous is None and len(neighbors) != 1:
                break

            previous = current
            current = neighbors[0]
            path.append(current)

            if neighbor_count[current[1], current[0]] >= 3:
                reached_junction = True
                break

        if not reached_junction or len(path) > max_branch_length:
            continue

        trimmed_path = path[:-1] if len(path) > 1 else path
        for x, y in trimmed_path:
            removal_mask[y, x] = 255

    if cv2.countNonZero(removal_mask) == 0:
        return mask_uint8

    trim_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    removal_mask = cv2.dilate(removal_mask, trim_kernel, iterations=1)
    return cv2.bitwise_and(mask_uint8, cv2.bitwise_not(removal_mask))


def detect_wall_mask(
    image: np.ndarray,
    min_wall_length: int | None = None,
    min_wall_thickness: float = 1.8,
    use_structure_filter: bool = True,
    remove_door_symbols: bool = True,
) -> np.ndarray:
    """Detect dark wall-like linework and return a boolean wall mask."""
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)

    _, otsu_mask = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    adaptive_mask = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        9,
    )

    wall_candidate = cv2.bitwise_or(otsu_mask, adaptive_mask)
    image_area = image.shape[0] * image.shape[1]
    default_min_length = max(24, int(min(image.shape[:2]) * 0.035))
    min_length = default_min_length if min_wall_length is None else min_wall_length
    min_area = max(24, int(image_area * 0.000035))
    wall_candidate = _filter_wall_components(
        wall_candidate,
        min_area=min_area,
        min_length=min_length,
        min_thickness=min_wall_thickness,
        use_structure_filter=use_structure_filter,
    )
    if remove_door_symbols:
        wall_candidate = remove_door_swing_candidates(
            wall_candidate,
            min_wall_length=min_length,
        )
        max_branch_length = max(18, min(96, int(min(image.shape[:2]) * 0.075)))
        wall_candidate = remove_short_wall_spurs(
            wall_candidate,
            max_branch_length=max_branch_length,
        )

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(wall_candidate, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    dilated = cv2.dilate(closed, dilate_kernel, iterations=1)

    return dilated > 0


def _clip_bbox(bbox: list[int], width: int, height: int) -> tuple[int, int, int, int]:
    """Clip an [x1, y1, x2, y2] bounding box to image bounds."""
    x1, y1, x2, y2 = bbox
    left = max(0, min(width - 1, int(min(x1, x2))))
    right = max(0, min(width - 1, int(max(x1, x2))))
    top = max(0, min(height - 1, int(min(y1, y2))))
    bottom = max(0, min(height - 1, int(max(y1, y2))))
    return left, top, right, bottom


def _scale_point(
    x: int, y: int, scale_x: float, scale_y: float, width: int, height: int
) -> tuple[int, int]:
    """Scale and clip a point from AI image coordinates to processing coordinates."""
    scaled_x = max(0, min(width - 1, int(round(x * scale_x))))
    scaled_y = max(0, min(height - 1, int(round(y * scale_y))))
    return scaled_x, scaled_y


def create_wall_mask_from_semantics(
    image_shape: tuple[int, int, int] | tuple[int, int],
    semantic_result: dict[str, Any],
) -> np.ndarray:
    """Create a wall mask from AI-recognized wall segments and semantic regions."""
    height, width = image_shape[:2]
    source_width = max(1, int(semantic_result.get("image_width", width)))
    source_height = max(1, int(semantic_result.get("image_height", height)))
    scale_x = width / float(source_width)
    scale_y = height / float(source_height)

    wall_mask = np.zeros((height, width), dtype=np.uint8)

    for segment in semantic_result.get("wall_segments", []):
        confidence = float(segment.get("confidence", 0.0))
        if confidence < 0.35:
            continue

        x1, y1 = _scale_point(
            int(segment["x1"]), int(segment["y1"]), scale_x, scale_y, width, height
        )
        x2, y2 = _scale_point(
            int(segment["x2"]), int(segment["y2"]), scale_x, scale_y, width, height
        )
        thickness = max(2, int(round(float(segment.get("thickness", 4)) * scale_y)))
        cv2.line(wall_mask, (x1, y1), (x2, y2), 255, thickness=thickness)

    for region_key in ("door_openings", "ignored_regions"):
        for region in semantic_result.get(region_key, []):
            confidence = float(region.get("confidence", 0.0))
            if confidence < 0.35:
                continue

            bbox = region.get("bbox", [0, 0, 0, 0])
            scaled_bbox = [
                int(round(bbox[0] * scale_x)),
                int(round(bbox[1] * scale_y)),
                int(round(bbox[2] * scale_x)),
                int(round(bbox[3] * scale_y)),
            ]
            left, top, right, bottom = _clip_bbox(scaled_bbox, width, height)
            cv2.rectangle(wall_mask, (left, top), (right, bottom), 0, thickness=-1)

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    wall_mask = cv2.morphologyEx(wall_mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    return wall_mask > 0


def create_semantic_region_mask(
    image_shape: tuple[int, int, int] | tuple[int, int],
    semantic_result: dict[str, Any],
    region_keys: tuple[str, ...] = (
        "door_openings",
        "exits",
        "stairs",
        "ignored_regions",
    ),
    min_confidence: float = 0.35,
    padding_px: int = 2,
) -> np.ndarray:
    """Create a mask for semantic regions that should be treated as walkable."""
    height, width = image_shape[:2]
    source_width = max(1, int(semantic_result.get("image_width", width)))
    source_height = max(1, int(semantic_result.get("image_height", height)))
    scale_x = width / float(source_width)
    scale_y = height / float(source_height)
    semantic_mask = np.zeros((height, width), dtype=np.uint8)

    for region_key in region_keys:
        for region in semantic_result.get(region_key, []):
            confidence = float(region.get("confidence", 0.0))
            if confidence < min_confidence:
                continue

            bbox = region.get("bbox", [0, 0, 0, 0])
            scaled_bbox = [
                int(round(bbox[0] * scale_x)) - padding_px,
                int(round(bbox[1] * scale_y)) - padding_px,
                int(round(bbox[2] * scale_x)) + padding_px,
                int(round(bbox[3] * scale_y)) + padding_px,
            ]
            left, top, right, bottom = _clip_bbox(scaled_bbox, width, height)
            cv2.rectangle(semantic_mask, (left, top), (right, bottom), 255, thickness=-1)

    return semantic_mask > 0


def apply_semantic_wall_corrections(
    wall_mask: np.ndarray,
    semantic_result: dict[str, Any],
) -> np.ndarray:
    """Blend AI wall segments with OpenCV walls and reopen semantic walkable regions."""
    semantic_wall_mask = create_wall_mask_from_semantics(wall_mask.shape, semantic_result)
    corrected = np.logical_or(wall_mask, semantic_wall_mask)
    force_walkable = create_semantic_region_mask(
        wall_mask.shape,
        semantic_result,
        region_keys=("door_openings", "ignored_regions"),
        padding_px=3,
    )
    corrected[force_walkable] = False
    return corrected


def compute_wall_confidence(
    image: np.ndarray,
    wall_mask: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Score wall components so uncertain regions can be reviewed or edited."""
    mask_uint8 = wall_mask.astype(np.uint8)
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = wall_mask.shape[:2]
    image_area = max(1, height * width)
    default_wall_length = max(24, int(min(height, width) * 0.035))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_uint8,
        connectivity=8,
    )
    confidence_map = np.zeros((height, width), dtype=np.float32)
    regions: list[dict[str, Any]] = []

    for label in range(1, num_labels):
        component_mask = labels == label
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area <= 0:
            continue

        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])
        component_width = int(stats[label, cv2.CC_STAT_WIDTH])
        component_height = int(stats[label, cv2.CC_STAT_HEIGHT])
        length = max(component_width, component_height)
        thickness = area / max(1, length)
        bbox_area = max(1, component_width * component_height)
        fill_ratio = area / bbox_area
        darkness = 1.0 - float(np.mean(gray_image[component_mask])) / 255.0
        length_score = min(1.0, length / float(default_wall_length))
        thickness_score = min(1.0, thickness / 3.5)
        area_score = min(1.0, area / max(24.0, image_area * 0.00008))
        linearity_score = 1.0 - min(1.0, fill_ratio)
        confidence = float(
            np.clip(
                0.34 * darkness
                + 0.24 * length_score
                + 0.18 * thickness_score
                + 0.14 * area_score
                + 0.10 * linearity_score,
                0.0,
                1.0,
            )
        )

        if confidence >= 0.72:
            category = "high_confidence_wall"
        elif confidence >= 0.45:
            category = "needs_review"
        else:
            category = "low_confidence_wall"

        reasons: list[str] = []
        if length_score < 0.75:
            reasons.append("short_component")
        if thickness_score < 0.55:
            reasons.append("thin_line")
        if darkness < 0.45:
            reasons.append("light_or_gray_line")
        if fill_ratio > 0.72 and length < default_wall_length * 1.5:
            reasons.append("symbol_like_fill")
        if not reasons:
            reasons.append("continuous_dark_wall_candidate")

        confidence_map[component_mask] = confidence
        regions.append(
            {
                "id": f"W{len(regions)}",
                "bbox": [
                    left,
                    top,
                    left + component_width - 1,
                    top + component_height - 1,
                ],
                "area_px": area,
                "length_px": int(length),
                "estimated_thickness_px": round(float(thickness), 3),
                "fill_ratio": round(float(fill_ratio), 4),
                "confidence": round(confidence, 4),
                "category": category,
                "review_reasons": reasons,
            }
        )

    regions.sort(key=lambda item: float(item["confidence"]))
    return confidence_map, regions


def draw_wall_confidence_overlay(
    image: np.ndarray,
    confidence_map: np.ndarray,
    regions: list[dict[str, Any]],
) -> np.ndarray:
    """Draw confidence-coded wall components over the source image."""
    overlay = image.copy()
    color_layer = np.zeros_like(image, dtype=np.uint8)
    wall_pixels = confidence_map > 0
    high_pixels = confidence_map >= 0.72
    review_pixels = np.logical_and(confidence_map >= 0.45, confidence_map < 0.72)
    low_pixels = np.logical_and(wall_pixels, confidence_map < 0.45)

    color_layer[high_pixels] = (40, 210, 80)
    color_layer[review_pixels] = (0, 210, 255)
    color_layer[low_pixels] = (40, 40, 235)
    overlay = cv2.addWeighted(overlay, 1.0, color_layer, 0.56, 0)

    for region in regions[:80]:
        left, top, right, bottom = [int(value) for value in region["bbox"]]
        category = str(region["category"])
        color = (40, 210, 80)
        if category == "needs_review":
            color = (0, 210, 255)
        elif category == "low_confidence_wall":
            color = (40, 40, 235)

        cv2.rectangle(overlay, (left, top), (right, bottom), color, thickness=1)
        if category != "high_confidence_wall":
            cv2.putText(
                overlay,
                f"{region['id']} {float(region['confidence']):.2f}",
                (left, max(12, top - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                color,
                1,
                cv2.LINE_AA,
            )

    return overlay


def export_wall_confidence_json(
    output_path: str | Path,
    regions: list[dict[str, Any]],
) -> None:
    """Export confidence region data for the editor and external review."""
    counts = {
        "high_confidence_wall": 0,
        "needs_review": 0,
        "low_confidence_wall": 0,
    }
    for region in regions:
        category = str(region.get("category", "needs_review"))
        counts[category] = counts.get(category, 0) + 1

    output = {
        "summary": {
            "region_count": len(regions),
            "category_counts": counts,
        },
        "regions": regions,
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


def _remove_outside_background(walkable_candidate: np.ndarray) -> np.ndarray:
    """Remove walkable regions connected to image borders using flood fill."""
    mask_uint8 = walkable_candidate.astype(np.uint8) * 255
    height, width = mask_uint8.shape
    flood_mask = np.zeros((height + 2, width + 2), dtype=np.uint8)
    flooded = mask_uint8.copy()

    seeds: list[tuple[int, int]] = []
    for x in range(width):
        seeds.append((x, 0))
        seeds.append((x, height - 1))
    for y in range(height):
        seeds.append((0, y))
        seeds.append((width - 1, y))

    for seed in seeds:
        x, y = seed
        if flooded[y, x] == 255:
            cv2.floodFill(flooded, flood_mask, seed, 0)

    return flooded > 0


def _remove_small_objects_compat(mask: np.ndarray, size_threshold: int) -> np.ndarray:
    """Call remove_small_objects across scikit-image parameter name versions."""
    if "max_size" in _REMOVE_SMALL_OBJECTS_PARAMS:
        return remove_small_objects(mask, max_size=size_threshold)
    return remove_small_objects(mask, min_size=size_threshold)


def _remove_small_holes_compat(mask: np.ndarray, size_threshold: int) -> np.ndarray:
    """Call remove_small_holes across scikit-image parameter name versions."""
    if "max_size" in _REMOVE_SMALL_HOLES_PARAMS:
        return remove_small_holes(mask, max_size=size_threshold)
    return remove_small_holes(mask, area_threshold=size_threshold)


def create_walkable_mask(wall_mask: np.ndarray, remove_outside: bool = True) -> np.ndarray:
    """Create and clean a boolean walkable area mask from a wall mask."""
    walkable_candidate = np.logical_not(wall_mask)
    walkable_mask = walkable_candidate

    if remove_outside:
        outside_removed = _remove_outside_background(walkable_candidate)
        candidate_area = int(np.count_nonzero(walkable_candidate))
        kept_area = int(np.count_nonzero(outside_removed))
        if candidate_area and kept_area / candidate_area >= 0.15:
            walkable_mask = outside_removed

    image_area = wall_mask.shape[0] * wall_mask.shape[1]
    min_object_size = max(64, int(image_area * 0.0002))
    min_hole_size = max(64, int(image_area * 0.0002))

    walkable_mask = _remove_small_objects_compat(walkable_mask, min_object_size)
    walkable_mask = _remove_small_holes_compat(walkable_mask, min_hole_size)

    open_kernel = np.ones((3, 3), dtype=np.uint8)
    walkable_uint8 = walkable_mask.astype(np.uint8) * 255
    opened = cv2.morphologyEx(walkable_uint8, cv2.MORPH_OPEN, open_kernel, iterations=1)

    return opened > 0


def create_skeleton(walkable_mask: np.ndarray) -> np.ndarray:
    """Skeletonize a boolean walkable mask into centerline path pixels."""
    return skeletonize(walkable_mask).astype(bool)


def build_pixel_graph(skeleton: np.ndarray) -> nx.Graph:
    """Convert skeleton pixels into an 8-connected weighted NetworkX graph."""
    graph = nx.Graph()
    skeleton_points = np.argwhere(skeleton)
    skeleton_set = {(int(y), int(x)) for y, x in skeleton_points}

    for y, x in skeleton_set:
        graph.add_node((x, y), x=x, y=y)

    neighbor_offsets = [
        (-1, -1),
        (0, -1),
        (1, -1),
        (-1, 0),
        (1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
    ]

    for y, x in skeleton_set:
        for dx, dy in neighbor_offsets:
            neighbor_y = y + dy
            neighbor_x = x + dx
            if (neighbor_y, neighbor_x) not in skeleton_set:
                continue

            weight = math.sqrt(2.0) if dx != 0 and dy != 0 else 1.0
            graph.add_edge((x, y), (neighbor_x, neighbor_y), weight=weight)

    return graph


def _count_skeleton_neighbors(skeleton: np.ndarray) -> np.ndarray:
    """Count 8-neighborhood skeleton pixels for every pixel."""
    skeleton_uint8 = skeleton.astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    neighbor_count = cv2.filter2D(skeleton_uint8, cv2.CV_16S, kernel, borderType=cv2.BORDER_CONSTANT)
    return neighbor_count - skeleton_uint8


def _cluster_key_node_candidates(
    candidate_mask: np.ndarray, node_type: str, start_index: int
) -> list[dict[str, Any]]:
    """Cluster adjacent key-node pixels and represent each component by its centroid."""
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        candidate_mask.astype(np.uint8), connectivity=8
    )
    nodes: list[dict[str, Any]] = []
    node_index = start_index

    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area <= 0:
            continue

        centroid_x, centroid_y = centroids[label]
        nodes.append(
            {
                "id": f"N{node_index}",
                "x": int(round(float(centroid_x))),
                "y": int(round(float(centroid_y))),
                "type": node_type,
            }
        )
        node_index += 1

    return nodes


def detect_key_nodes(skeleton: np.ndarray) -> list[dict[str, Any]]:
    """Detect endpoint and junction candidates from skeleton neighbor counts."""
    neighbor_count = _count_skeleton_neighbors(skeleton)

    endpoint_mask = np.logical_and(skeleton, neighbor_count == 1)
    junction_mask = np.logical_and(skeleton, neighbor_count >= 3)

    key_nodes: list[dict[str, Any]] = []
    key_nodes.extend(_cluster_key_node_candidates(endpoint_mask, "endpoint", 0))
    key_nodes.extend(_cluster_key_node_candidates(junction_mask, "junction", len(key_nodes)))

    return key_nodes


def draw_overlay(
    image: np.ndarray,
    walkable_mask: np.ndarray,
    skeleton: np.ndarray,
    key_nodes: list[dict[str, Any]],
) -> np.ndarray:
    """Draw walkable area, skeleton, and key nodes on top of the original image."""
    overlay = image.copy()

    walkable_color_layer = np.zeros_like(image, dtype=np.uint8)
    walkable_color_layer[walkable_mask] = (80, 210, 120)
    overlay = cv2.addWeighted(overlay, 1.0, walkable_color_layer, 0.28, 0)

    overlay[skeleton] = (0, 0, 255)

    for node in key_nodes:
        x = int(node["x"])
        y = int(node["y"])
        node_type = str(node["type"])
        color = (255, 80, 0) if node_type == "endpoint" else (0, 165, 255)
        cv2.circle(overlay, (x, y), 6, color, thickness=-1)
        cv2.circle(overlay, (x, y), 7, (255, 255, 255), thickness=1)
        cv2.putText(
            overlay,
            str(node["id"]),
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )

    return overlay


def draw_semantic_overlay(image: np.ndarray, semantic_result: dict[str, Any]) -> np.ndarray:
    """Draw AI semantic objects on the original image for debugging."""
    overlay = image.copy()
    height, width = image.shape[:2]
    source_width = max(1, int(semantic_result.get("image_width", width)))
    source_height = max(1, int(semantic_result.get("image_height", height)))
    scale_x = width / float(source_width)
    scale_y = height / float(source_height)

    for segment in semantic_result.get("wall_segments", []):
        x1, y1 = _scale_point(
            int(segment["x1"]), int(segment["y1"]), scale_x, scale_y, width, height
        )
        x2, y2 = _scale_point(
            int(segment["x2"]), int(segment["y2"]), scale_x, scale_y, width, height
        )
        cv2.line(overlay, (x1, y1), (x2, y2), (30, 30, 30), thickness=3)

    region_styles = {
        "door_openings": ((0, 180, 255), "door"),
        "exits": ((0, 210, 0), "exit"),
        "stairs": ((255, 120, 0), "stairs"),
        "ignored_regions": ((180, 80, 180), "ignore"),
    }
    for region_key, (color, fallback_label) in region_styles.items():
        for region in semantic_result.get(region_key, []):
            bbox = region.get("bbox", [0, 0, 0, 0])
            scaled_bbox = [
                int(round(bbox[0] * scale_x)),
                int(round(bbox[1] * scale_y)),
                int(round(bbox[2] * scale_x)),
                int(round(bbox[3] * scale_y)),
            ]
            left, top, right, bottom = _clip_bbox(scaled_bbox, width, height)
            label = str(region.get("type") or region.get("label") or fallback_label)
            cv2.rectangle(overlay, (left, top), (right, bottom), color, thickness=2)
            cv2.putText(
                overlay,
                label,
                (left, max(12, top - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
                cv2.LINE_AA,
            )

    return overlay


def export_graph_json(
    output_path: str | Path, key_nodes: list[dict[str, Any]], graph: nx.Graph
) -> None:
    """Export key node candidates and pixel graph summary to JSON."""
    output = {
        "nodes": key_nodes,
        "pixel_graph": {
            "node_count": int(graph.number_of_nodes()),
            "edge_count": int(graph.number_of_edges()),
        },
    }

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


def _save_mask(path: Path, mask: np.ndarray) -> None:
    """Save a boolean mask as an 8-bit PNG image."""
    image_to_save = mask.astype(np.uint8) * 255
    success = write_image(path, image_to_save)
    if not success:
        raise IOError(f"Failed to save image: {path}")


def _save_confidence_map(path: Path, confidence_map: np.ndarray) -> None:
    """Save a 0-1 confidence map as an 8-bit PNG image."""
    image_to_save = np.clip(confidence_map * 255.0, 0, 255).astype(np.uint8)
    success = write_image(path, image_to_save)
    if not success:
        raise IOError(f"Failed to save image: {path}")


def _save_color_image(path: Path, image: np.ndarray) -> None:
    """Save a BGR color image and raise if OpenCV fails."""
    success = write_image(path, image)
    if not success:
        raise IOError(f"Failed to save image: {path}")


def bridge_station_separator_gaps(
    station_mask: np.ndarray,
    separator_bridge_px: int = 8,
) -> np.ndarray:
    """Bridge thin visual separator lines inside station walkable regions."""
    if separator_bridge_px <= 0:
        return station_mask.astype(bool)

    kernel_width = max(3, int(separator_bridge_px) * 2 + 1)
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (kernel_width, 3)
    )
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (3, kernel_width)
    )
    square_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (kernel_width, kernel_width)
    )

    mask_uint8 = station_mask.astype(np.uint8)
    repaired = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, horizontal_kernel)
    repaired = cv2.morphologyEx(repaired, cv2.MORPH_CLOSE, vertical_kernel)
    repaired = cv2.morphologyEx(repaired, cv2.MORPH_CLOSE, square_kernel)
    return repaired > 0


def detect_station_walkable_mask(
    image: np.ndarray,
    separator_bridge_px: int = 8,
) -> np.ndarray:
    """Detect subway-station diagram walkable areas from gray blocks and guide lines.

    Subway station maps often draw platforms and concourses as filled dark-gray
    shapes rather than white empty rooms bounded by black walls. This detector
    treats those dark neutral regions as walkable, then keeps blue/green vertical
    connector lines because they represent inter-floor movement paths in the
    provided station diagrams.
    """
    bgr = image.astype(np.int16)
    blue = bgr[:, :, 0]
    green = bgr[:, :, 1]
    red = bgr[:, :, 2]

    max_channel = np.maximum(np.maximum(red, green), blue)
    min_channel = np.minimum(np.minimum(red, green), blue)
    saturation = max_channel - min_channel
    luminance = 0.299 * red + 0.587 * green + 0.114 * blue

    station_gray = np.logical_and(luminance < 92, saturation < 24)
    station_gray = bridge_station_separator_gaps(
        station_gray,
        separator_bridge_px=separator_bridge_px,
    )
    blue_connector = np.logical_and.reduce(
        (
            blue > 130,
            green > 95,
            red < 120,
            blue - red > 45,
        )
    )
    green_connector = np.logical_and.reduce(
        (
            green > 120,
            red < 150,
            blue < 150,
            green - blue > 25,
        )
    )

    connector = np.logical_or(blue_connector, green_connector).astype(np.uint8)
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    connector = cv2.dilate(connector, dilate_kernel, iterations=1) > 0

    return np.logical_or(station_gray, connector)


def create_station_grid(
    walkable_mask: np.ndarray,
    cell_size: int = 24,
    min_component_cells: int = 10,
    clearance_px: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Create a mesh-like grid only inside the detected walkable domain."""
    if cell_size <= 0:
        raise ValueError("cell_size must be a positive integer.")
    if min_component_cells < 1:
        raise ValueError("min_component_cells must be at least 1.")
    if clearance_px < 0:
        raise ValueError("clearance_px must be zero or greater.")

    height, width = walkable_mask.shape[:2]
    rows = int(math.ceil(height / float(cell_size)))
    cols = int(math.ceil(width / float(cell_size)))
    grid = np.zeros((rows, cols), dtype=np.uint8)
    domain = walkable_mask.astype(np.uint8)

    if clearance_px > 0:
        kernel_size = clearance_px * 2 + 1
        clearance_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        domain = cv2.erode(domain, clearance_kernel, iterations=1)

    edge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edge_domain = cv2.dilate(domain, edge_kernel, iterations=1) > 0
    raw_domain = walkable_mask.astype(bool)
    domain_bool = domain > 0

    min_component_area = max(1, int(min_component_cells * cell_size * cell_size * 0.20))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        domain.astype(np.uint8), connectivity=4
    )

    mesh_nodes: list[dict[str, Any]] = []
    mesh_edges: list[dict[str, Any]] = []
    mesh_elements: list[dict[str, Any]] = []
    components: list[dict[str, Any]] = []
    edge_keys: set[tuple[str, str]] = set()

    def line_stays_inside_domain(start: tuple[int, int], end: tuple[int, int]) -> bool:
        """Return whether a sampled line segment stays inside the walkable domain."""
        x1, y1 = start
        x2, y2 = end
        steps = max(abs(x2 - x1), abs(y2 - y1), 1)
        blocked_samples = 0

        for step in range(steps + 1):
            ratio = step / float(steps)
            x = int(round(x1 + (x2 - x1) * ratio))
            y = int(round(y1 + (y2 - y1) * ratio))
            if x < 0 or y < 0 or x >= width or y >= height:
                return False
            if not edge_domain[y, x]:
                blocked_samples += 1
                if blocked_samples > max(2, steps // 12):
                    return False

        return True

    raw_candidate_cells = 0
    for label in range(1, num_labels):
        component_area = int(stats[label, cv2.CC_STAT_AREA])
        if component_area < min_component_area:
            continue

        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])
        component_width = int(stats[label, cv2.CC_STAT_WIDTH])
        component_height = int(stats[label, cv2.CC_STAT_HEIGHT])
        right = left + component_width
        bottom = top + component_height
        component_id = f"C{len(components)}"
        local_node_ids: dict[tuple[int, int], str] = {}

        local_cols = int(math.ceil(component_width / float(cell_size)))
        local_rows = int(math.ceil(component_height / float(cell_size)))
        for local_row in range(local_rows):
            for local_col in range(local_cols):
                x1 = left + local_col * cell_size
                x2 = min(right, x1 + cell_size)
                y1 = top + local_row * cell_size
                y2 = min(bottom, y1 + cell_size)
                cell_component = labels[y1:y2, x1:x2] == label
                cell_raw = raw_domain[y1:y2, x1:x2]
                covered_pixels = int(np.count_nonzero(cell_component))
                raw_pixels = int(np.count_nonzero(cell_raw))
                area = max(1, cell_component.size)

                if covered_pixels / area < 0.20 and raw_pixels < 16:
                    continue

                raw_candidate_cells += 1
                ys, xs = np.nonzero(cell_component)
                if len(xs) == 0:
                    continue

                node_x = int(round(float(np.mean(xs)) + x1))
                node_y = int(round(float(np.mean(ys)) + y1))
                if not domain_bool[node_y, node_x]:
                    distances = (xs + x1 - node_x) ** 2 + (ys + y1 - node_y) ** 2
                    nearest_index = int(np.argmin(distances))
                    node_x = int(xs[nearest_index] + x1)
                    node_y = int(ys[nearest_index] + y1)

                node_id = f"N{len(mesh_nodes)}"
                local_node_ids[(local_col, local_row)] = node_id
                grid_row = min(rows - 1, max(0, node_y // cell_size))
                grid_col = min(cols - 1, max(0, node_x // cell_size))
                grid[grid_row, grid_col] = 1
                mesh_nodes.append(
                    {
                        "id": node_id,
                        "x": node_x,
                        "y": node_y,
                        "component": component_id,
                        "local_cell": [int(local_col), int(local_row)],
                        "bbox_px": [int(x1), int(y1), int(x2 - 1), int(y2 - 1)],
                        "coverage": round(covered_pixels / area, 4),
                    }
                )

        for (local_col, local_row), source_id in local_node_ids.items():
            source = mesh_nodes[int(source_id[1:])]
            for neighbor_key in ((local_col + 1, local_row), (local_col, local_row + 1)):
                target_id = local_node_ids.get(neighbor_key)
                if target_id is None:
                    continue

                target = mesh_nodes[int(target_id[1:])]
                source_point = (int(source["x"]), int(source["y"]))
                target_point = (int(target["x"]), int(target["y"]))
                if not line_stays_inside_domain(source_point, target_point):
                    continue

                key = tuple(sorted((source_id, target_id)))
                if key in edge_keys:
                    continue

                edge_keys.add(key)
                distance = math.dist(source_point, target_point)
                mesh_edges.append(
                    {
                        "id": f"E{len(mesh_edges)}",
                        "source": source_id,
                        "target": target_id,
                        "weight": round(float(distance), 3),
                    }
                )

        for local_row in range(local_rows - 1):
            for local_col in range(local_cols - 1):
                n00 = local_node_ids.get((local_col, local_row))
                n10 = local_node_ids.get((local_col + 1, local_row))
                n01 = local_node_ids.get((local_col, local_row + 1))
                n11 = local_node_ids.get((local_col + 1, local_row + 1))
                if not all((n00, n10, n01, n11)):
                    continue

                required_edges = {
                    tuple(sorted((n00, n10))),
                    tuple(sorted((n10, n11))),
                    tuple(sorted((n11, n01))),
                    tuple(sorted((n01, n00))),
                }
                if not required_edges.issubset(edge_keys):
                    continue

                mesh_elements.append(
                    {
                        "id": f"Q{len(mesh_elements)}",
                        "nodes": [n00, n10, n11, n01],
                        "component": component_id,
                    }
                )

        component_nodes = [
            node for node in mesh_nodes if node["component"] == component_id
        ]
        if len(component_nodes) < min_component_cells:
            component_node_ids = {node["id"] for node in component_nodes}
            mesh_nodes = [node for node in mesh_nodes if node["id"] not in component_node_ids]
            mesh_edges = [
                edge
                for edge in mesh_edges
                if edge["source"] not in component_node_ids
                and edge["target"] not in component_node_ids
            ]
            mesh_elements = [
                element
                for element in mesh_elements
                if not component_node_ids.intersection(element["nodes"])
            ]
            grid = np.zeros((rows, cols), dtype=np.uint8)
            for node in mesh_nodes:
                grid_row = min(rows - 1, max(0, int(node["y"]) // cell_size))
                grid_col = min(cols - 1, max(0, int(node["x"]) // cell_size))
                grid[grid_row, grid_col] = 1
            edge_keys = {
                tuple(sorted((str(edge["source"]), str(edge["target"]))))
                for edge in mesh_edges
            }
            continue

        centroid_x = float(np.mean([int(node["x"]) for node in component_nodes]))
        centroid_y = float(np.mean([int(node["y"]) for node in component_nodes]))
        components.append(
            {
                "id": component_id,
                "cells": len(component_nodes),
                "area_px": component_area,
                "centroid_cell": {
                    "x": round(centroid_x / float(cell_size), 2),
                    "y": round(centroid_y / float(cell_size), 2),
                },
                "centroid_px": {
                    "x": int(round(centroid_x)),
                    "y": int(round(centroid_y)),
                },
                "bbox_px": [
                    left,
                    top,
                    right - 1,
                    bottom - 1,
                ],
                "bbox_cell": [
                    int(left // cell_size),
                    int(top // cell_size),
                    int((right - 1) // cell_size),
                    int((bottom - 1) // cell_size),
                ],
            }
        )

    if mesh_nodes:
        old_to_new: dict[str, str] = {}
        for index, node in enumerate(mesh_nodes):
            old_id = str(node["id"])
            new_id = f"N{index}"
            old_to_new[old_id] = new_id
            node["id"] = new_id

        mesh_edges = [
            {
                **edge,
                "id": f"E{index}",
                "source": old_to_new[str(edge["source"])],
                "target": old_to_new[str(edge["target"])],
            }
            for index, edge in enumerate(mesh_edges)
            if str(edge["source"]) in old_to_new and str(edge["target"]) in old_to_new
        ]
        mesh_elements = [
            {
                **element,
                "id": f"Q{index}",
                "nodes": [old_to_new[str(node_id)] for node_id in element["nodes"]],
            }
            for index, element in enumerate(mesh_elements)
            if all(str(node_id) in old_to_new for node_id in element["nodes"])
        ]

    node_degrees = {str(node["id"]): 0 for node in mesh_nodes}
    for edge in mesh_edges:
        node_degrees[str(edge["source"])] += 1
        node_degrees[str(edge["target"])] += 1

    endpoint_count = sum(1 for degree in node_degrees.values() if degree == 1)
    junction_count = sum(1 for degree in node_degrees.values() if degree >= 3)

    components.sort(key=lambda component: int(component["cells"]), reverse=True)
    walkable_cells = len(mesh_nodes)
    metadata = {
        "cell_size_px": int(cell_size),
        "clearance_px": int(clearance_px),
        "grid": {
            "cols": int(cols),
            "rows": int(rows),
            "total_cells": int(rows * cols),
            "raw_walkable_cells": int(raw_candidate_cells),
            "walkable_cells": walkable_cells,
            "blocked_cells": int(rows * cols - walkable_cells),
        },
        "graph_4_neighbor": {
            "node_count": walkable_cells,
            "edge_count": len(mesh_edges),
            "endpoint_cell_count": endpoint_count,
            "junction_like_cell_count": junction_count,
        },
        "mesh": {
            "node_count": len(mesh_nodes),
            "edge_count": len(mesh_edges),
            "element_count": len(mesh_elements),
            "nodes": mesh_nodes,
            "edges": mesh_edges,
            "elements": mesh_elements,
        },
        "components": {
            "count": len(components),
            "min_component_cells": int(min_component_cells),
            "largest": components[:12],
        },
    }
    return grid.astype(bool), metadata


def draw_station_grid_overlay(
    image: np.ndarray,
    grid: np.ndarray,
    cell_size: int,
    components: list[dict[str, Any]],
    mesh: dict[str, Any] | None = None,
) -> np.ndarray:
    """Draw a station mesh grid over the source image."""
    overlay = image.copy()
    grid_color_layer = np.zeros_like(image, dtype=np.uint8)

    if mesh is None:
        mesh = {"nodes": [], "edges": [], "elements": []}

    nodes = {str(node["id"]): node for node in mesh.get("nodes", [])}
    for node in nodes.values():
        left, top, right, bottom = [int(value) for value in node["bbox_px"]]
        grid_color_layer[top : bottom + 1, left : right + 1] = (143, 214, 54)

    overlay = cv2.addWeighted(overlay, 1.0, grid_color_layer, 0.28, 0)

    for element in mesh.get("elements", []):
        points = []
        for node_id in element["nodes"]:
            node = nodes.get(str(node_id))
            if node is not None:
                points.append((int(node["x"]), int(node["y"])))
        if len(points) == 4:
            cv2.polylines(
                overlay,
                [np.array(points, dtype=np.int32)],
                isClosed=True,
                color=(20, 160, 110),
                thickness=1,
                lineType=cv2.LINE_AA,
            )

    for edge in mesh.get("edges", []):
        source = nodes.get(str(edge["source"]))
        target = nodes.get(str(edge["target"]))
        if source is None or target is None:
            continue

        cv2.line(
            overlay,
            (int(source["x"]), int(source["y"])),
            (int(target["x"]), int(target["y"])),
            (0, 210, 255),
            thickness=2,
            lineType=cv2.LINE_AA,
        )

    for node in nodes.values():
        cv2.circle(
            overlay,
            (int(node["x"]), int(node["y"])),
            3,
            (255, 80, 0),
            thickness=-1,
            lineType=cv2.LINE_AA,
        )

    for component in components[:20]:
        centroid = component.get("centroid_px")
        if centroid is None:
            centroid_cell = component["centroid_cell"]
            center_x = int(round((float(centroid_cell["x"]) + 0.5) * cell_size))
            center_y = int(round((float(centroid_cell["y"]) + 0.5) * cell_size))
        else:
            center_x = int(centroid["x"])
            center_y = int(centroid["y"])
        cv2.circle(overlay, (center_x, center_y), 6, (126, 83, 22), thickness=-1)

    return overlay


def draw_station_grid_map(
    grid: np.ndarray,
    image_shape: tuple[int, int, int],
    cell_size: int,
    mesh: dict[str, Any] | None = None,
) -> np.ndarray:
    """Render a clean station mesh map image."""
    height, width = image_shape[:2]
    grid_map = np.full((height, width, 3), (250, 249, 248), dtype=np.uint8)

    if mesh is None:
        mesh = {"nodes": [], "edges": [], "elements": []}

    nodes = {str(node["id"]): node for node in mesh.get("nodes", [])}
    for node in nodes.values():
        left, top, right, bottom = [int(value) for value in node["bbox_px"]]
        grid_map[top : bottom + 1, left : right + 1] = (112, 156, 37)

    for element in mesh.get("elements", []):
        points = []
        for node_id in element["nodes"]:
            node = nodes.get(str(node_id))
            if node is not None:
                points.append((int(node["x"]), int(node["y"])))
        if len(points) == 4:
            cv2.polylines(
                grid_map,
                [np.array(points, dtype=np.int32)],
                isClosed=True,
                color=(80, 130, 65),
                thickness=1,
                lineType=cv2.LINE_AA,
            )

    for edge in mesh.get("edges", []):
        source = nodes.get(str(edge["source"]))
        target = nodes.get(str(edge["target"]))
        if source is None or target is None:
            continue

        cv2.line(
            grid_map,
            (int(source["x"]), int(source["y"])),
            (int(target["x"]), int(target["y"])),
            (28, 145, 185),
            thickness=2,
            lineType=cv2.LINE_AA,
        )

    for node in nodes.values():
        cv2.circle(
            grid_map,
            (int(node["x"]), int(node["y"])),
            3,
            (126, 83, 22),
            thickness=-1,
            lineType=cv2.LINE_AA,
        )

    return grid_map


def export_station_grid_json(
    output_path: str | Path,
    grid: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    """Export station occupancy grid metadata and cell matrix to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    output = {
        **metadata,
        "grid_matrix": grid.astype(int).tolist(),
    }
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


def process_station_grid(
    image_path: str | Path,
    output_dir: str | Path,
    cell_size: int = 24,
    max_size: int = 1800,
    min_component_cells: int = 10,
    clearance_px: int = 2,
    separator_bridge_px: int = 8,
) -> dict[str, Any]:
    """Create an occupancy grid for subway-station style diagram images."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    image = load_image(image_path)
    image = resize_keep_aspect(image, max_size=max_size)
    walkable_mask = detect_station_walkable_mask(
        image,
        separator_bridge_px=separator_bridge_px,
    )
    grid, metadata = create_station_grid(
        walkable_mask,
        cell_size=cell_size,
        min_component_cells=min_component_cells,
        clearance_px=clearance_px,
    )
    metadata = {
        "source": str(image_path),
        "image": {"width": int(image.shape[1]), "height": int(image.shape[0])},
        "separator_bridge_px": int(separator_bridge_px),
        **metadata,
        "note": (
            "Walkable cells are estimated from dark neutral station areas plus "
            "blue/green connector lines. Red emergency arrows and most text "
            "labels are excluded."
        ),
    }
    components = metadata["components"]["largest"]
    mesh = metadata["mesh"]
    overlay = draw_station_grid_overlay(image, grid, cell_size, components, mesh=mesh)
    grid_map = draw_station_grid_map(grid, image.shape, cell_size, mesh=mesh)

    _save_color_image(output_path / "station_grid_overlay.png", overlay)
    _save_color_image(output_path / "station_grid_map.png", grid_map)
    export_station_grid_json(output_path / "station_grid.json", grid, metadata)

    return {
        "grid_overlay": str(output_path / "station_grid_overlay.png"),
        "grid_map": str(output_path / "station_grid_map.png"),
        "grid_json": str(output_path / "station_grid.json"),
        **metadata,
    }


def process_floorplan_from_wall_mask(
    image_path: str | Path,
    wall_mask: np.ndarray,
    output_dir: str | Path,
    remove_outside: bool = True,
    max_size: int = 1200,
) -> dict[str, Any]:
    """Regenerate floorplan outputs from a manually edited wall mask."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    image = load_image(image_path)
    image = resize_keep_aspect(image, max_size=max_size)

    if wall_mask.ndim == 3:
        wall_mask = cv2.cvtColor(wall_mask, cv2.COLOR_BGR2GRAY)

    wall_mask_bool = wall_mask > 0
    image_height, image_width = image.shape[:2]
    if wall_mask_bool.shape[:2] != (image_height, image_width):
        wall_mask_uint8 = wall_mask_bool.astype(np.uint8) * 255
        wall_mask_uint8 = cv2.resize(
            wall_mask_uint8,
            (image_width, image_height),
            interpolation=cv2.INTER_NEAREST,
        )
        wall_mask_bool = wall_mask_uint8 > 0

    walkable_mask = create_walkable_mask(wall_mask_bool, remove_outside=remove_outside)
    skeleton = create_skeleton(walkable_mask)
    pixel_graph = build_pixel_graph(skeleton)
    key_nodes = detect_key_nodes(skeleton)
    overlay = draw_overlay(image, walkable_mask, skeleton, key_nodes)
    confidence_map, confidence_regions = compute_wall_confidence(image, wall_mask_bool)
    confidence_overlay = draw_wall_confidence_overlay(
        image,
        confidence_map,
        confidence_regions,
    )

    _save_mask(output_path / "wall_mask.png", wall_mask_bool)
    _save_mask(output_path / "walkable_mask.png", walkable_mask)
    _save_mask(output_path / "skeleton.png", skeleton)
    _save_confidence_map(output_path / "wall_confidence_map.png", confidence_map)
    _save_color_image(output_path / "walkable_skeleton_overlay.png", overlay)
    _save_color_image(output_path / "wall_confidence_overlay.png", confidence_overlay)
    export_graph_json(output_path / "graph.json", key_nodes, pixel_graph)
    export_wall_confidence_json(
        output_path / "wall_confidence.json",
        confidence_regions,
    )

    return {
        "wall_mask": str(output_path / "wall_mask.png"),
        "walkable_mask": str(output_path / "walkable_mask.png"),
        "skeleton": str(output_path / "skeleton.png"),
        "overlay": str(output_path / "walkable_skeleton_overlay.png"),
        "wall_confidence_map": str(output_path / "wall_confidence_map.png"),
        "wall_confidence_overlay": str(output_path / "wall_confidence_overlay.png"),
        "wall_confidence_json": str(output_path / "wall_confidence.json"),
        "graph_json": str(output_path / "graph.json"),
        "node_count": pixel_graph.number_of_nodes(),
        "edge_count": pixel_graph.number_of_edges(),
        "key_node_count": len(key_nodes),
    }


def process_floorplan(
    image_path: str | Path,
    output_dir: str | Path,
    remove_outside: bool = True,
    max_size: int = 1200,
    min_wall_length: int | None = None,
    min_wall_thickness: float = 1.8,
    use_structure_filter: bool = True,
    remove_door_symbols: bool = True,
    semantic_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the full floorplan processing pipeline and save all MVP outputs."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    image = load_image(image_path)
    image = resize_keep_aspect(image, max_size=max_size)

    wall_mask = detect_wall_mask(
        image,
        min_wall_length=min_wall_length,
        min_wall_thickness=min_wall_thickness,
        use_structure_filter=use_structure_filter,
        remove_door_symbols=remove_door_symbols,
    )
    if semantic_result is not None:
        wall_mask = apply_semantic_wall_corrections(wall_mask, semantic_result)

    walkable_mask = create_walkable_mask(wall_mask, remove_outside=remove_outside)
    skeleton = create_skeleton(walkable_mask)
    pixel_graph = build_pixel_graph(skeleton)
    key_nodes = detect_key_nodes(skeleton)
    overlay = draw_overlay(image, walkable_mask, skeleton, key_nodes)
    confidence_map, confidence_regions = compute_wall_confidence(image, wall_mask)
    confidence_overlay = draw_wall_confidence_overlay(
        image,
        confidence_map,
        confidence_regions,
    )

    _save_mask(output_path / "wall_mask.png", wall_mask)
    _save_mask(output_path / "walkable_mask.png", walkable_mask)
    _save_mask(output_path / "skeleton.png", skeleton)
    _save_confidence_map(output_path / "wall_confidence_map.png", confidence_map)
    _save_color_image(output_path / "walkable_skeleton_overlay.png", overlay)
    _save_color_image(output_path / "wall_confidence_overlay.png", confidence_overlay)
    export_graph_json(output_path / "graph.json", key_nodes, pixel_graph)
    export_wall_confidence_json(
        output_path / "wall_confidence.json",
        confidence_regions,
    )

    semantic_overlay_path = None
    semantic_json_path = None
    if semantic_result is not None:
        semantic_overlay = draw_semantic_overlay(image, semantic_result)
        semantic_overlay_path = output_path / "semantic_overlay.png"
        semantic_json_path = output_path / "semantic_result.json"
        _save_color_image(semantic_overlay_path, semantic_overlay)
        semantic_json_path.write_text(
            json.dumps(semantic_result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return {
        "wall_mask": str(output_path / "wall_mask.png"),
        "walkable_mask": str(output_path / "walkable_mask.png"),
        "skeleton": str(output_path / "skeleton.png"),
        "overlay": str(output_path / "walkable_skeleton_overlay.png"),
        "wall_confidence_map": str(output_path / "wall_confidence_map.png"),
        "wall_confidence_overlay": str(output_path / "wall_confidence_overlay.png"),
        "wall_confidence_json": str(output_path / "wall_confidence.json"),
        "graph_json": str(output_path / "graph.json"),
        "node_count": pixel_graph.number_of_nodes(),
        "edge_count": pixel_graph.number_of_edges(),
        "key_node_count": len(key_nodes),
        "semantic_overlay": str(semantic_overlay_path) if semantic_overlay_path else None,
        "semantic_json": str(semantic_json_path) if semantic_json_path else None,
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the GRIDA floorplan engine."""
    parser = argparse.ArgumentParser(
        description="Extract walkable centerline graph from a simple floorplan image."
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Input floorplan image path. PNG and JPG are supported.",
    )
    parser.add_argument(
        "--output",
        default="output",
        help="Output directory for masks, overlay, and graph JSON.",
    )
    parser.add_argument(
        "--keep-outside",
        action="store_true",
        help="Keep border-connected outside background as walkable area.",
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=1200,
        help="Maximum width or height used for processing.",
    )
    parser.add_argument(
        "--wall-min-length",
        type=int,
        default=None,
        help="Minimum wall candidate component length. Larger values remove short door/symbol lines.",
    )
    parser.add_argument(
        "--wall-min-thickness",
        type=float,
        default=1.8,
        help="Minimum estimated wall candidate thickness. Larger values remove thin annotation lines.",
    )
    parser.add_argument(
        "--disable-structure-filter",
        action="store_true",
        help="Disable component shape filtering and keep more dark linework as walls.",
    )
    parser.add_argument(
        "--disable-door-filter",
        action="store_true",
        help="Disable automatic removal of small door-swing symbols from wall candidates.",
    )
    parser.add_argument(
        "--station-grid",
        action="store_true",
        help="Create a subway-station occupancy grid instead of the wall/skeleton graph.",
    )
    parser.add_argument(
        "--grid-cell-size",
        type=int,
        default=24,
        help="Cell size in pixels for --station-grid.",
    )
    parser.add_argument(
        "--grid-min-component-cells",
        type=int,
        default=10,
        help="Minimum connected walkable cells kept for --station-grid.",
    )
    parser.add_argument(
        "--grid-clearance-px",
        type=int,
        default=2,
        help="Pixels eroded from walkable station areas before placing mesh nodes.",
    )
    parser.add_argument(
        "--grid-separator-bridge-px",
        type=int,
        default=8,
        help="Maximum thin separator gap in pixels to bridge inside station walkable areas.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    if args.station_grid:
        result = process_station_grid(
            image_path=args.image,
            output_dir=args.output,
            max_size=args.max_size,
            cell_size=args.grid_cell_size,
            min_component_cells=args.grid_min_component_cells,
            clearance_px=args.grid_clearance_px,
            separator_bridge_px=args.grid_separator_bridge_px,
        )

        grid_summary = result["grid"]
        graph_summary = result["graph_4_neighbor"]
        print("GRIDA station grid processing complete.")
        print(f"Saved station grid overlay: {result['grid_overlay']}")
        print(f"Saved station grid map: {result['grid_map']}")
        print(f"Saved station grid JSON: {result['grid_json']}")
        print(
            "Station grid: "
            f"{grid_summary['cols']}x{grid_summary['rows']} cells, "
            f"{grid_summary['walkable_cells']} walkable cells"
        )
        print(
            "Grid graph: "
            f"{graph_summary['node_count']} nodes, "
            f"{graph_summary['edge_count']} edges"
        )
        print(f"Mesh elements: {result['mesh']['element_count']}")
        return

    result = process_floorplan(
        image_path=args.image,
        output_dir=args.output,
        remove_outside=not args.keep_outside,
        max_size=args.max_size,
        min_wall_length=args.wall_min_length,
        min_wall_thickness=args.wall_min_thickness,
        use_structure_filter=not args.disable_structure_filter,
        remove_door_symbols=not args.disable_door_filter,
    )

    print("GRIDA floorplan processing complete.")
    print(f"Saved wall mask: {result['wall_mask']}")
    print(f"Saved wall confidence map: {result['wall_confidence_map']}")
    print(f"Saved wall confidence overlay: {result['wall_confidence_overlay']}")
    print(f"Saved wall confidence JSON: {result['wall_confidence_json']}")
    print(f"Saved walkable mask: {result['walkable_mask']}")
    print(f"Saved skeleton: {result['skeleton']}")
    print(f"Saved overlay: {result['overlay']}")
    print(f"Saved graph JSON: {result['graph_json']}")
    print(
        "Pixel graph: "
        f"{result['node_count']} nodes, {result['edge_count']} edges, "
        f"{result['key_node_count']} key node candidates"
    )


if __name__ == "__main__":
    main()
