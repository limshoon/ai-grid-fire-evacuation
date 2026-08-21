"""Convert legacy plan specifications into a shared semantic vector model."""

from __future__ import annotations

from dataclasses import replace
import math
import re
from typing import Any

from .programs import profile_for_plan
from .semantic_model import (
    BuildingProgramInput,
    ModelTransform,
    SemanticBuildingModel,
    SemanticObject,
    StairCoreGenerator,
    rect_polygon,
)


MM_PER_SOURCE_UNIT = 25.0
WALL_THICKNESS_MM = {
    "exterior": 250.0,
    "fire": 200.0,
    "core": 200.0,
    "partition": 125.0,
}


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Z0-9]+", "_", value.upper()).strip("_")
    return cleaned or "OBJECT"


def _mm_point(point: tuple[int, int]) -> tuple[float, float]:
    return point[0] * MM_PER_SOURCE_UNIT, point[1] * MM_PER_SOURCE_UNIT


def _mm_polygon(points: list[tuple[int, int]] | tuple[tuple[int, int], ...]) -> list[tuple[float, float]]:
    return [_mm_point(point) for point in points]


def _polygon_area_mm2(points: list[tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    return abs(
        sum(
            points[index][0] * points[(index + 1) % len(points)][1]
            - points[(index + 1) % len(points)][0] * points[index][1]
            for index in range(len(points))
        )
    ) / 2.0


def _wall_polygon(
    start: tuple[float, float],
    end: tuple[float, float],
    thickness_mm: float,
) -> list[tuple[float, float]]:
    half = thickness_mm / 2.0
    if abs(start[1] - end[1]) < 0.01:
        return rect_polygon(
            min(start[0], end[0]) - half,
            start[1] - half,
            max(start[0], end[0]) + half,
            start[1] + half,
        )
    return rect_polygon(
        start[0] - half,
        min(start[1], end[1]) - half,
        start[0] + half,
        max(start[1], end[1]) + half,
    )


def _room_contains_wall(room: Any, candidate: Any) -> bool:
    x1, y1, x2, y2 = room.bounds
    sx, sy = candidate.start
    ex, ey = candidate.end
    if sy == ey:
        return (
            sy in (y1, y2)
            and min(sx, ex) <= x2
            and max(sx, ex) >= x1
        )
    return (
        sx in (x1, x2)
        and min(sy, ey) <= y2
        and max(sy, ey) >= y1
    )


def _wall_contains_door(candidate: Any, door_item: Any) -> bool:
    half_width = door_item.width / 2.0
    x, y = door_item.center
    if door_item.orientation == "horizontal":
        if candidate.start[1] != candidate.end[1] or candidate.start[1] != y:
            return False
        low, high = sorted((candidate.start[0], candidate.end[0]))
        return low <= x - half_width and x + half_width <= high
    if candidate.start[0] != candidate.end[0] or candidate.start[0] != x:
        return False
    low, high = sorted((candidate.start[1], candidate.end[1]))
    return low <= y - half_width and y + half_width <= high


def _footprint_polygon(plan: Any) -> list[tuple[float, float]]:
    exterior = [item for item in plan.walls if item.kind == "exterior"]
    if not exterior:
        points = [
            point
            for item in plan.walls
            for point in (item.start, item.end)
        ]
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        return _mm_polygon(
            [
                (min(xs), min(ys)),
                (max(xs), min(ys)),
                (max(xs), max(ys)),
                (min(xs), max(ys)),
            ]
        )

    unused = list(range(len(exterior)))
    loops: list[list[tuple[int, int]]] = []
    while unused:
        first_index = unused.pop(0)
        first = exterior[first_index]
        loop = [first.start, first.end]
        current = first.end
        while unused and current != loop[0]:
            found_position = None
            next_point = None
            for position, edge_index in enumerate(unused):
                edge = exterior[edge_index]
                if edge.start == current:
                    found_position = position
                    next_point = edge.end
                    break
                if edge.end == current:
                    found_position = position
                    next_point = edge.start
                    break
            if found_position is None or next_point is None:
                break
            unused.pop(found_position)
            loop.append(next_point)
            current = next_point
        if len(loop) >= 4 and loop[-1] == loop[0]:
            loop.pop()
        loops.append(loop)
    longest = max(
        loops,
        key=lambda points: _polygon_area_mm2(_mm_polygon(points)),
    )
    return _mm_polygon(longest)


def _bounds(points: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _select_technical_scale(
    model_bounds: tuple[float, float, float, float],
) -> str:
    width = model_bounds[2] - model_bounds[0]
    height = model_bounds[3] - model_bounds[1]
    for denominator in (50, 100, 200, 250):
        if width / denominator <= 740 and height / denominator <= 500:
            return f"1:{denominator}"
    return "1:500"


def _door_side(room: Any, door_item: Any) -> str:
    x1, y1, x2, y2 = room.bounds
    x, y = door_item.center
    distances = {
        "left": abs(x - x1),
        "right": abs(x - x2),
        "top": abs(y - y1),
        "bottom": abs(y - y2),
    }
    return min(distances, key=distances.get)


def _support_zone_objects(
    *,
    room: Any,
    room_id: str,
    source_doors: list[Any],
    floor_id: str,
    include_bathroom: bool,
) -> list[SemanticObject]:
    """Create real entry/bath/storage zones inside units and hotel rooms."""
    room_doors = [
        item
        for item in source_doors
        if room.label in (item.space_a, item.space_b)
    ]
    if not room_doors:
        return []
    entry_door = room_doors[0]
    side = _door_side(room, entry_door)
    x1, y1, x2, y2 = (
        coordinate * MM_PER_SOURCE_UNIT
        for coordinate in room.bounds
    )
    width = x2 - x1
    height = y2 - y1
    zone_depth = min(1800.0, max(1200.0, (height if side in {"top", "bottom"} else width) * 0.34))
    zone_width = min(2100.0, max(1500.0, (width if side in {"top", "bottom"} else height) * 0.36))
    entry_x, entry_y = _mm_point(entry_door.center)

    if side in {"top", "bottom"}:
        use_left = entry_x >= (x1 + x2) / 2.0
        bath_x1 = x1 if use_left else x2 - zone_width
        bath_x2 = bath_x1 + zone_width
        bath_y1 = y1 if side == "top" else y2 - zone_depth
        bath_y2 = bath_y1 + zone_depth
        partition_segment = (
            (bath_x1, bath_y2) if side == "top" else (bath_x1, bath_y1),
            (bath_x2, bath_y2) if side == "top" else (bath_x2, bath_y1),
        )
        internal_door_center = (
            (bath_x1 + bath_x2) / 2.0,
            partition_segment[0][1],
        )
        partition_orientation = "horizontal"
    else:
        use_top = entry_y >= (y1 + y2) / 2.0
        bath_y1 = y1 if use_top else y2 - zone_width
        bath_y2 = bath_y1 + zone_width
        bath_x1 = x1 if side == "left" else x2 - zone_depth
        bath_x2 = bath_x1 + zone_depth
        partition_segment = (
            (bath_x2, bath_y1) if side == "left" else (bath_x1, bath_y1),
            (bath_x2, bath_y2) if side == "left" else (bath_x1, bath_y2),
        )
        internal_door_center = (
            partition_segment[0][0],
            (bath_y1 + bath_y2) / 2.0,
        )
        partition_orientation = "vertical"

    prefix = room_id
    objects: list[SemanticObject] = []
    if include_bathroom:
        bathroom_id = f"{prefix}_BATHROOM"
        objects.extend(
            [
                SemanticObject(
                    id=bathroom_id,
                    object_type="Room",
                    geometry_mm={
                        "polygon": rect_polygon(
                            bath_x1,
                            bath_y1,
                            bath_x2,
                            bath_y2,
                        )
                    },
                    floor_id=floor_id,
                    category="bathroom",
                    material_or_type="private_bathroom",
                    parent_id=room_id,
                    connected_space_ids=[room_id],
                    blocks_navigation=False,
                    display_style="wet_room",
                    attributes={"label": f"{room.label} BATHROOM"},
                ),
                SemanticObject(
                    id=f"{bathroom_id}_PARTITION",
                    object_type="InteriorWall",
                    geometry_mm={
                        "polygon": _wall_polygon(
                            partition_segment[0],
                            partition_segment[1],
                            100.0,
                        ),
                        "centerline": list(partition_segment),
                        "thickness_mm": 100.0,
                    },
                    floor_id=floor_id,
                    category="wet_room_partition",
                    material_or_type="moisture_resistant_partition",
                    parent_id=bathroom_id,
                    blocks_navigation=True,
                    display_style="partition_wall",
                ),
                SemanticObject(
                    id=f"{bathroom_id}_DOOR",
                    object_type="DoorOpening",
                    geometry_mm={
                        "center": internal_door_center,
                        "orientation": partition_orientation,
                        "width_mm": 800.0,
                    },
                    floor_id=floor_id,
                    category="door",
                    material_or_type="single_swing",
                    parent_id=f"{bathroom_id}_PARTITION",
                    connected_space_ids=[room_id, bathroom_id],
                    blocks_navigation=False,
                    display_style="door",
                    attributes={
                        "swing": 1,
                        "hinge": -1,
                        "clear_width_mm": 800.0,
                    },
                ),
                SemanticObject(
                    id=f"{bathroom_id}_WC",
                    object_type="SanitaryFixture",
                    geometry_mm={
                        "polygon": rect_polygon(
                            bath_x1 + 250,
                            bath_y1 + 250,
                            bath_x1 + 950,
                            bath_y1 + 950,
                        )
                    },
                    floor_id=floor_id,
                    category="water_closet",
                    material_or_type="floor_mounted_wc",
                    parent_id=bathroom_id,
                    blocks_navigation=True,
                    display_style="sanitary_fixture",
                ),
            ]
        )

    vestibule_size = 1300.0
    storage_size = 700.0
    vx1 = max(x1, entry_x - vestibule_size / 2)
    vy1 = max(y1, entry_y - vestibule_size / 2)
    vx2 = min(x2, vx1 + vestibule_size)
    vy2 = min(y2, vy1 + vestibule_size)
    storage_left = vx1 - x1 >= storage_size
    if storage_left:
        storage_x1 = vx1 - storage_size
        storage_x2 = vx1
    else:
        storage_x1 = vx2
        storage_x2 = min(x2, vx2 + storage_size)
    objects.extend(
        [
            SemanticObject(
                id=f"{prefix}_VESTIBULE",
                object_type="Room",
                geometry_mm={"polygon": rect_polygon(vx1, vy1, vx2, vy2)},
                floor_id=floor_id,
                category="vestibule",
                material_or_type="entry_transition_zone",
                parent_id=room_id,
                connected_space_ids=[room_id],
                blocks_navigation=False,
                display_style="program_zone",
                attributes={"label": f"{room.label} VESTIBULE"},
            ),
            SemanticObject(
                id=f"{prefix}_STORAGE",
                object_type="Furniture",
                geometry_mm={
                    "polygon": rect_polygon(
                        storage_x1,
                        vy1,
                        storage_x2,
                        min(y2, vy1 + 1400.0),
                    )
                },
                floor_id=floor_id,
                category="storage",
                material_or_type="built_in_closet",
                parent_id=room_id,
                blocks_navigation=True,
                display_style="built_in_storage",
                attributes={"label": f"{room.label} STORAGE"},
            ),
        ]
    )
    return objects


def build_semantic_model(plan: Any) -> SemanticBuildingModel:
    """Build one millimeter semantic model from a legacy plan definition."""
    profile = profile_for_plan(plan.name)
    floor_id = "F01"
    footprint_polygon = _footprint_polygon(plan)
    model_bounds = _bounds(footprint_polygon)
    floor_area_m2 = _polygon_area_mm2(footprint_polygon) / 1_000_000.0
    occupant_load = max(
        1,
        int(math.ceil(floor_area_m2 / profile.occupant_area_factor_m2)),
    )
    program_input = BuildingProgramInput(
        building_use=profile.building_use,
        floor_level=1,
        total_floor_count=profile.total_floor_count,
        is_evacuation_floor=True,
        floor_to_floor_height_mm=profile.floor_to_floor_height_mm,
        target_floor_area_m2=round(floor_area_m2, 2),
        occupant_load=occupant_load,
        sprinkler_installed=False,
        fire_resistant_structure=False,
        accessibility_required=True,
        site_access_directions=[],
        required_spaces=[
            requirement.code
            for requirement in profile.required_spaces
        ],
        municipality="",
        legal_profile="KR_RESEARCH_REVIEW",
        output_sheet="A1",
        technical_scale=_select_technical_scale(model_bounds),
        guidance_resolution=(1920, 1080),
    )
    transform = ModelTransform.fit_contain(model_bounds)
    model_key = plan.name.rsplit(".", 1)[0]
    building_id = f"BLDG_{_slug(model_key)}"
    building = SemanticObject(
        id=building_id,
        object_type="Building",
        geometry_mm={"footprint_ref": f"{building_id}_FOOTPRINT"},
        floor_id=floor_id,
        category="building",
        material_or_type=profile.building_use,
        attributes={
            "title": plan.title,
            "total_floor_count": profile.total_floor_count,
            "research_use_only": True,
        },
    )
    floor = SemanticObject(
        id=f"{building_id}_{floor_id}",
        object_type="Floor",
        geometry_mm={
            "elevation_mm": 0,
            "floor_to_floor_height_mm": profile.floor_to_floor_height_mm,
        },
        floor_id=floor_id,
        category="floor",
        material_or_type="target_floor",
        parent_id=building_id,
        attributes={
            "level": 1,
            "is_evacuation_floor": True,
            "technical_scale": program_input.technical_scale,
            "output_sheet": program_input.output_sheet,
            "source_min_corridor_width_mm": plan.min_corridor_width_mm,
        },
    )
    footprint = SemanticObject(
        id=f"{building_id}_FOOTPRINT",
        object_type="BuildingFootprint",
        geometry_mm={"polygon": footprint_polygon},
        floor_id=floor_id,
        category="building_footprint",
        material_or_type="enclosed_floor_plate",
        parent_id=building_id,
        blocks_navigation=False,
        display_style="footprint",
        attributes={"area_m2": round(floor_area_m2, 2)},
    )

    grid_objects: list[SemanticObject] = []
    min_x, min_y, max_x, max_y = model_bounds
    grid_spacing = 6000.0
    x = math.ceil(min_x / grid_spacing) * grid_spacing
    grid_index = 1
    while x <= max_x:
        grid_objects.append(
            SemanticObject(
                id=f"GRID_X_{grid_index:02d}",
                object_type="StructuralGrid",
                geometry_mm={"line": [(x, min_y), (x, max_y)]},
                floor_id=floor_id,
                category="structural_grid",
                material_or_type="grid_axis",
                blocks_navigation=False,
                display_style="grid_line",
                attributes={"axis": chr(64 + grid_index), "spacing_module_mm": 6000},
            )
        )
        grid_index += 1
        x += grid_spacing
    y = math.ceil(min_y / grid_spacing) * grid_spacing
    grid_index = 1
    while y <= max_y:
        grid_objects.append(
            SemanticObject(
                id=f"GRID_Y_{grid_index:02d}",
                object_type="StructuralGrid",
                geometry_mm={"line": [(min_x, y), (max_x, y)]},
                floor_id=floor_id,
                category="structural_grid",
                material_or_type="grid_axis",
                blocks_navigation=False,
                display_style="grid_line",
                attributes={"axis": str(grid_index), "spacing_module_mm": 6000},
            )
        )
        grid_index += 1
        y += grid_spacing

    stair_rooms = [room for room in plan.rooms if room.kind == "stair"]
    synthetic_stair_labels: dict[str, str] = {}
    if not stair_rooms and profile.total_floor_count > 1:
        candidates = [
            room
            for room in plan.rooms
            if not room.circulation
            and (room.bounds[2] - room.bounds[0]) * MM_PER_SOURCE_UNIT >= 5000
            and (room.bounds[3] - room.bounds[1]) * MM_PER_SOURCE_UNIT >= 4200
        ]
        if candidates:
            west = min(candidates, key=lambda room: room.center[0])
            east = max(candidates, key=lambda room: room.center[0])
            stair_rooms = [west]
            synthetic_stair_labels[west.label] = "WEST EXIT STAIR"
            if east.label != west.label:
                stair_rooms.append(east)
                synthetic_stair_labels[east.label] = "EAST EXIT STAIR"
    objects: list[SemanticObject] = []
    room_ids = {
        room.label: f"{floor_id}_SPACE_{_slug(room.label)}"
        for room in plan.rooms
    }
    for stair_index, stair_room in enumerate(stair_rooms, start=1):
        room_ids[stair_room.label] = f"{floor_id}_STAIR_{stair_index:02d}"
    for room in plan.rooms:
        if room in stair_rooms:
            continue
        object_type = "Corridor" if room.circulation else "Room"
        objects.append(
            SemanticObject(
                id=room_ids[room.label],
                object_type=object_type,
                geometry_mm={"polygon": _mm_polygon(room.points)},
                floor_id=floor_id,
                category=room.kind,
                material_or_type="circulation" if room.circulation else "occupied_space",
                parent_id=floor.id,
                connected_space_ids=[],
                blocks_navigation=False,
                display_style="corridor" if room.circulation else "room",
                attributes={
                    "label": room.label,
                    "area_m2": round(
                        _polygon_area_mm2(_mm_polygon(room.points)) / 1_000_000.0,
                        2,
                    ),
                    "source_bounds": list(room.bounds),
                },
            )
        )

    wall_ids: list[str] = []
    for index, item in enumerate(plan.walls, start=1):
        start = _mm_point(item.start)
        end = _mm_point(item.end)
        core_wall = any(
            _room_contains_wall(room, item)
            for room in stair_rooms
        )
        if item.kind == "exterior":
            object_type = "ExteriorWall"
            thickness = WALL_THICKNESS_MM["exterior"]
            fire_rating = None
            style = "cut_exterior_wall"
        elif core_wall:
            object_type = "FireRatedWall"
            thickness = WALL_THICKNESS_MM["core"]
            fire_rating = "60_MIN_RESEARCH_ASSUMPTION"
            style = "cut_core_wall"
        else:
            object_type = "InteriorWall"
            thickness = WALL_THICKNESS_MM["partition"]
            fire_rating = None
            style = "cut_partition_wall"
        wall_id = f"{floor_id}_WALL_{index:03d}"
        wall_ids.append(wall_id)
        objects.append(
            SemanticObject(
                id=wall_id,
                object_type=object_type,
                geometry_mm={
                    "polygon": _wall_polygon(start, end, thickness),
                    "centerline": [start, end],
                    "thickness_mm": thickness,
                },
                floor_id=floor_id,
                category=item.kind,
                material_or_type=(
                    "reinforced_concrete"
                    if object_type in {"ExteriorWall", "FireRatedWall"}
                    else "gypsum_partition"
                ),
                parent_id=floor.id,
                blocks_navigation=True,
                fire_rating=fire_rating,
                display_style=style,
            )
        )

    door_objects: list[SemanticObject] = []
    exterior_exit_objects: list[SemanticObject] = []
    safe_area_objects: list[SemanticObject] = []
    for index, item in enumerate(plan.doors, start=1):
        center = _mm_point(item.center)
        width_mm = item.width * MM_PER_SOURCE_UNIT
        connected = [
            room_ids.get(space, space)
            for space in (item.space_a, item.space_b)
            if space
        ]
        door_id = f"{floor_id}_DOOR_{index:03d}"
        parent_wall_id = next(
            (
                wall_ids[wall_index]
                for wall_index, candidate in enumerate(plan.walls)
                if _wall_contains_door(candidate, item)
            ),
            None,
        )
        opening = SemanticObject(
            id=door_id,
            object_type="DoorOpening",
            geometry_mm={
                "center": center,
                "orientation": item.orientation,
                "width_mm": width_mm,
            },
            floor_id=floor_id,
            category=item.kind,
            material_or_type="single_swing",
            parent_id=parent_wall_id,
            connected_space_ids=connected,
            blocks_navigation=False,
            fire_rating=(
                "60_MIN_RESEARCH_ASSUMPTION"
                if any(
                    "STAIR" in space.upper()
                    or space in synthetic_stair_labels
                    for space in (item.space_a, item.space_b)
                )
                else None
            ),
            display_style="door_opening",
            legal_metadata={"requires_professional_review": True},
            attributes={
                "swing": item.swing,
                "hinge": item.hinge,
                "clear_width_mm": width_mm,
                "state": "OPEN",
            },
        )
        door_objects.append(opening)
        door_objects.append(
            SemanticObject(
                id=f"{door_id}_LEAF",
                object_type="DoorLeaf",
                geometry_mm={
                    "center": center,
                    "orientation": item.orientation,
                    "width_mm": width_mm,
                },
                floor_id=floor_id,
                category="door_leaf",
                material_or_type="single_leaf",
                parent_id=door_id,
                connected_space_ids=connected,
                blocks_navigation=False,
                display_style="door_leaf_and_swing",
                attributes={"swing": item.swing, "hinge": item.hinge},
            )
        )
        if "OUTSIDE" in (item.space_a, item.space_b):
            exit_id = f"{door_id}_EXTERIOR_EXIT"
            safe_id = f"{exit_id}_SAFE_AREA"
            exterior_exit_objects.append(
                SemanticObject(
                    id=exit_id,
                    object_type="Exit",
                    geometry_mm={"point": center},
                    floor_id=floor_id,
                    category="exterior_exit",
                    material_or_type="exterior_door",
                    parent_id=door_id,
                    connected_space_ids=connected + [safe_id],
                    blocks_navigation=False,
                    display_style="exit",
                    attributes={
                        "label": f"EXTERIOR EXIT {len(exterior_exit_objects) + 1}",
                        "exit_type": "exterior",
                        "is_default": True,
                        "available": True,
                        "safe_area_id": safe_id,
                    },
                )
            )
            safe_area_objects.append(
                SemanticObject(
                    id=safe_id,
                    object_type="ExteriorSafeArea",
                    geometry_mm={"point": center},
                    floor_id=floor_id,
                    category="safe_area",
                    material_or_type="exterior_assembly_area",
                    parent_id=building_id,
                    connected_space_ids=[exit_id],
                    blocks_navigation=False,
                    display_style="safe_area",
                    legal_metadata={"requires_site_plan_review": True},
                )
            )
    objects.extend(door_objects)

    window_index = 1
    exterior_doors = [
        item
        for item in plan.doors
        if "OUTSIDE" in (item.space_a, item.space_b)
    ]
    for wall_source_index, wall_item in enumerate(plan.walls):
        if wall_item.kind != "exterior":
            continue
        start = _mm_point(wall_item.start)
        end = _mm_point(wall_item.end)
        length = math.dist(start, end)
        if length < 4000:
            continue
        count = max(1, min(3, int(length // 6500)))
        for window_number in range(1, count + 1):
            ratio = window_number / (count + 1)
            center = (
                start[0] + (end[0] - start[0]) * ratio,
                start[1] + (end[1] - start[1]) * ratio,
            )
            if any(
                math.dist(center, _mm_point(door_item.center)) < 1800
                for door_item in exterior_doors
            ):
                continue
            objects.append(
                SemanticObject(
                    id=f"{floor_id}_WINDOW_{window_index:03d}",
                    object_type="WindowOpening",
                    geometry_mm={
                        "center": center,
                        "orientation": (
                            "horizontal"
                            if abs(start[1] - end[1]) < 0.01
                            else "vertical"
                        ),
                        "width_mm": 1200.0,
                    },
                    floor_id=floor_id,
                    category="exterior_window",
                    material_or_type="fixed_and_operable_window",
                    parent_id=wall_ids[wall_source_index],
                    blocks_navigation=True,
                    display_style="window",
                    attributes={"emergency_escape_window": False},
                )
            )
            window_index += 1

    stair_generator = StairCoreGenerator()
    stair_core_objects: list[SemanticObject] = []
    stair_exit_objects: list[SemanticObject] = []
    for index, stair_room in enumerate(stair_rooms, start=1):
        core_id = f"{floor_id}_STAIR_{index:02d}"
        linked_spaces = [
            room_ids.get(space, space)
            for door_item in plan.doors
            if stair_room.label in (door_item.space_a, door_item.space_b)
            for space in (door_item.space_a, door_item.space_b)
            if space and space != stair_room.label
        ]
        core_bounds = tuple(
            coordinate * MM_PER_SOURCE_UNIT
            for coordinate in stair_room.bounds
        )
        generated = stair_generator.generate(
            core_id=core_id,
            floor_id=floor_id,
            core_bounds_mm=core_bounds,
            label=synthetic_stair_labels.get(stair_room.label, stair_room.label),
            floor_to_floor_height_mm=profile.floor_to_floor_height_mm,
            floor_level=1,
            total_floor_count=profile.total_floor_count,
            discharge_floor=True,
            connected_space_ids=linked_spaces,
            target_clear_width_mm=(
                1500.0 if profile.building_use == "학교" else 1300.0
            ),
            target_riser_height_mm=(
                155.0 if profile.building_use == "학교" else 170.0
            ),
            maximum_riser_height_mm=(
                160.0 if profile.building_use == "학교" else 175.0
            ),
        )
        stair_core_objects.extend(generated)
        matching_door = next(
            (
                door_item
                for door_item in plan.doors
                if stair_room.label in (door_item.space_a, door_item.space_b)
            ),
            None,
        )
        x1, y1, x2, y2 = core_bounds
        target = (
            _mm_point(matching_door.center)
            if matching_door is not None
            else ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        )
        exit_id = f"{core_id}_DISCHARGE_EXIT"
        safe_id = f"{exit_id}_SAFE_AREA"
        stair_exit_objects.append(
            SemanticObject(
                id=exit_id,
                object_type="Exit",
                geometry_mm={"point": target},
                floor_id=floor_id,
                category="stair_discharge",
                material_or_type="enclosed_stair_discharge",
                parent_id=core_id,
                connected_space_ids=[core_id, safe_id] + linked_spaces,
                blocks_navigation=False,
                display_style="exit",
                attributes={
                    "label": synthetic_stair_labels.get(stair_room.label, stair_room.label),
                    "exit_type": "stair",
                    "is_default": True,
                    "available": True,
                    "safe_area_id": safe_id,
                },
            )
        )
        safe_area_objects.append(
            SemanticObject(
                id=safe_id,
                object_type="ExteriorSafeArea",
                geometry_mm={"point": target},
                floor_id=floor_id,
                category="safe_area",
                material_or_type="stair_discharge_safe_area",
                parent_id=building_id,
                connected_space_ids=[exit_id],
                blocks_navigation=False,
                display_style="safe_area",
                legal_metadata={"requires_site_plan_review": True},
            )
        )
    objects.extend(stair_core_objects)
    objects.extend(exterior_exit_objects)
    objects.extend(stair_exit_objects)
    objects.extend(safe_area_objects)

    furniture_type_map = {
        "shelf": "StorageRack",
        "lab_bench": "FixedEquipment",
        "counter": "FixedEquipment",
    }
    for index, item in enumerate(plan.furniture, start=1):
        if item.space in synthetic_stair_labels:
            continue
        x1, y1, x2, y2 = (
            coordinate * MM_PER_SOURCE_UNIT
            for coordinate in item.bounds
        )
        object_type = furniture_type_map.get(item.kind, "Furniture")
        objects.append(
            SemanticObject(
                id=f"{floor_id}_FURN_{index:03d}",
                object_type=object_type,
                geometry_mm={"polygon": rect_polygon(x1, y1, x2, y2)},
                floor_id=floor_id,
                category=item.kind,
                material_or_type=item.kind,
                parent_id=room_ids.get(item.space),
                connected_space_ids=[],
                blocks_navigation=True,
                display_style="furniture",
                attributes={"rotation": item.rotation, "space_label": item.space},
            )
        )

    if profile.key in {"sample_floorplan", "hotel"}:
        for room in plan.rooms:
            if not (
                room.label.startswith("UNIT")
                or room.label.startswith("GUEST ROOM")
            ):
                continue
            objects.extend(
                _support_zone_objects(
                    room=room,
                    room_id=room_ids[room.label],
                    source_doors=plan.doors,
                    floor_id=floor_id,
                    include_bathroom=True,
                )
            )

    # Columns are located on footprint corners, where they reinforce rather
    # than obstruct the middle of a corridor or a door opening.
    unique_corners: list[tuple[float, float]] = []
    for point in footprint_polygon:
        if point not in unique_corners:
            unique_corners.append(point)
    for index, point in enumerate(unique_corners, start=1):
        half = 200.0
        objects.append(
            SemanticObject(
                id=f"{floor_id}_COLUMN_{index:02d}",
                object_type="Column",
                geometry_mm={
                    "polygon": rect_polygon(
                        point[0] - half,
                        point[1] - half,
                        point[0] + half,
                        point[1] + half,
                    )
                },
                floor_id=floor_id,
                category="structural_column",
                material_or_type="reinforced_concrete",
                parent_id=floor.id,
                blocks_navigation=True,
                fire_rating="STRUCTURAL_REVIEW_REQUIRED",
                display_style="cut_column",
            )
        )

    objects.append(
        SemanticObject(
            id=f"{floor_id}_NORTH_ARROW",
            object_type="Annotation",
            geometry_mm={"point": (max_x, min_y)},
            floor_id=floor_id,
            category="north_arrow",
            attributes={"text": "N", "direction_degrees": 0},
        )
    )
    objects.append(
        SemanticObject(
            id=f"{floor_id}_OVERALL_DIMENSION",
            object_type="Dimension",
            geometry_mm={
                "start": (min_x, min_y),
                "end": (max_x, min_y),
            },
            floor_id=floor_id,
            category="overall_dimension",
            attributes={"value_mm": max_x - min_x},
        )
    )

    model = SemanticBuildingModel(
        model_id=f"SBM_{_slug(model_key)}",
        program_input=program_input,
        building=building,
        floor=floor,
        footprint=footprint,
        structural_grid=grid_objects,
        objects=objects,
        transform=transform,
        source_plan_name=plan.name,
    )
    return replace(model, program_input=program_input)


def build_spatial_graph(model: SemanticBuildingModel) -> dict[str, Any]:
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    graph_types = {
        "Room",
        "Corridor",
        "DoorOpening",
        "StairCore",
        "StairLanding",
        "Exit",
        "ExteriorSafeArea",
    }
    for item in model.objects:
        if item.object_type not in graph_types:
            continue
        nodes.append(
            {
                "id": item.id,
                "type": item.object_type,
                "floor_id": item.floor_id,
                "available": item.attributes.get("available", True),
                "geometry_mm": item.geometry_mm,
            }
        )
        for connected_id in item.connected_space_ids:
            if not connected_id:
                continue
            edges.append(
                {
                    "source": item.id,
                    "target": connected_id,
                    "available": True,
                    "edge_type": "semantic_connection",
                }
            )
    for core in model.objects_of_type("StairCore"):
        attributes = core.attributes
        if attributes.get("connected_floor_above"):
            virtual_upper = f"{core.id}_{attributes['connected_floor_above']}_LANDING"
            nodes.append(
                {
                    "id": virtual_upper,
                    "type": "StairLanding",
                    "floor_id": attributes["connected_floor_above"],
                    "available": True,
                    "virtual": True,
                }
            )
            edges.append(
                {
                    "source": attributes["upper_landing_id"],
                    "target": virtual_upper,
                    "available": True,
                    "edge_type": "vertical_stair_connection",
                }
            )
        discharge_exit = attributes.get("discharge_exit_id")
        if discharge_exit:
            edges.append(
                {
                    "source": core.id,
                    "target": discharge_exit,
                    "available": True,
                    "edge_type": "stair_discharge",
                }
            )
    return {
        "schema_version": "1.0.0",
        "model_id": model.model_id,
        "nodes": nodes,
        "edges": edges,
    }


def routing_metadata(model: SemanticBuildingModel) -> dict[str, Any]:
    transform = model.transform

    def point_node(item: SemanticObject) -> dict[str, Any]:
        point = tuple(item.geometry_mm["point"])
        return {
            "id": item.id,
            "label": item.attributes.get("label", item.id),
            "exit_type": item.attributes.get("exit_type"),
            "model_mm": list(point),
            "pixel": list(transform.to_pixel(point)),
            "is_default": item.attributes.get("is_default", False),
            "available": item.attributes.get("available", True),
        }

    door_nodes = []
    for item in model.objects_of_type("DoorOpening"):
        center = tuple(item.geometry_mm["center"])
        door_nodes.append(
            {
                "id": item.id,
                "model_mm": list(center),
                "pixel": list(transform.to_pixel(center)),
                "connected_space_ids": item.connected_space_ids,
                "clear_width_mm": item.attributes.get("clear_width_mm"),
                "state": item.attributes.get("state", "OPEN"),
            }
        )
    stair_nodes = []
    for item in model.objects_of_type("StairCore"):
        polygon = item.geometry_mm["polygon"]
        center = (
            sum(point[0] for point in polygon) / len(polygon),
            sum(point[1] for point in polygon) / len(polygon),
        )
        stair_nodes.append(
            {
                "id": item.id,
                "model_mm": list(center),
                "pixel": list(transform.to_pixel(center)),
                **item.attributes,
            }
        )
    room_nodes = []
    for item in model.objects_of_type("Room", "Corridor"):
        polygon = item.geometry_mm["polygon"]
        center = (
            sum(point[0] for point in polygon) / len(polygon),
            sum(point[1] for point in polygon) / len(polygon),
        )
        room_nodes.append(
            {
                "id": item.id,
                "label": item.attributes.get("label", item.id),
                "model_mm": list(center),
                "pixel": list(transform.to_pixel(center)),
                "type": item.object_type,
            }
        )
    safe_nodes = [
        {
            "id": item.id,
            "model_mm": list(item.geometry_mm["point"]),
            "pixel": list(transform.to_pixel(tuple(item.geometry_mm["point"]))),
        }
        for item in model.objects_of_type("ExteriorSafeArea")
    ]
    return {
        "schema_version": "1.0.0",
        **transform.to_dict(),
        "door_nodes": door_nodes,
        "exit_nodes": [
            point_node(item)
            for item in model.objects_of_type("Exit")
        ],
        "stair_nodes": stair_nodes,
        "room_nodes": room_nodes,
        "safe_area_nodes": safe_nodes,
    }
