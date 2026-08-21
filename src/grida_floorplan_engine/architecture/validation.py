"""Automated architecture, egress, layer, and output validation.

These checks are research QA.  They deliberately report REVIEW instead of
claiming legal approval when project or municipal inputs are incomplete.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from .programs import find_requirement_matches, profile_for_plan
from .semantic_model import SemanticBuildingModel, SemanticObject


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    validator: str
    code: str
    message: str
    object_id: str | None = None
    source_rule: str | None = None


def issue(
    severity: str,
    validator: str,
    code: str,
    message: str,
    object_id: str | None = None,
    source_rule: str | None = None,
) -> ValidationIssue:
    return ValidationIssue(
        severity,
        validator,
        code,
        message,
        object_id,
        source_rule,
    )


def _polygon_area(points: list[list[float]] | list[tuple[float, float]]) -> float:
    return abs(
        sum(
            float(points[index][0]) * float(points[(index + 1) % len(points)][1])
            - float(points[(index + 1) % len(points)][0]) * float(points[index][1])
            for index in range(len(points))
        )
    ) / 2.0


def _bounds(points: list[list[float]] | list[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _center(item: SemanticObject) -> tuple[float, float] | None:
    if "point" in item.geometry_mm:
        point = item.geometry_mm["point"]
        return float(point[0]), float(point[1])
    if "center" in item.geometry_mm:
        point = item.geometry_mm["center"]
        return float(point[0]), float(point[1])
    if "polygon" in item.geometry_mm:
        points = item.geometry_mm["polygon"]
        return (
            sum(float(point[0]) for point in points) / len(points),
            sum(float(point[1]) for point in points) / len(points),
        )
    return None


def _adjacency(model: SemanticBuildingModel) -> dict[str, set[str]]:
    graph: dict[str, set[str]] = {}
    valid_ids = {item.id for item in model.all_objects()}
    for item in model.objects:
        graph.setdefault(item.id, set())
        connected = [
            connected_id
            for connected_id in item.connected_space_ids
            if connected_id in valid_ids
        ]
        for target in connected:
            graph.setdefault(target, set()).add(item.id)
            graph[item.id].add(target)
        if item.object_type == "DoorOpening":
            for source in connected:
                for target in connected:
                    if source != target:
                        graph.setdefault(source, set()).add(target)
    return graph


def _reachable(graph: dict[str, set[str]], start: str) -> set[str]:
    seen = {start}
    stack = [start]
    while stack:
        current = stack.pop()
        for target in graph.get(current, set()):
            if target in seen:
                continue
            seen.add(target)
            stack.append(target)
    return seen


def validate_building_footprint(model: SemanticBuildingModel) -> list[ValidationIssue]:
    polygon = model.footprint.geometry_mm.get("polygon", [])
    if len(polygon) < 3 or _polygon_area(polygon) <= 0:
        return [issue("ERROR", "validate_building_footprint", "FOOTPRINT_INVALID", "건물 외곽 Polygon이 유효하지 않습니다.", model.footprint.id)]
    return []


def validate_closed_room_polygons(model: SemanticBuildingModel) -> list[ValidationIssue]:
    results = []
    for room in model.objects_of_type("Room", "Corridor"):
        polygon = room.geometry_mm.get("polygon", [])
        if len(polygon) < 3 or _polygon_area(polygon) <= 0:
            results.append(issue("ERROR", "validate_closed_room_polygons", "ROOM_POLYGON_INVALID", "실 Polygon이 닫힌 유효 면적을 만들지 못합니다.", room.id))
    return results


def validate_wall_topology(model: SemanticBuildingModel) -> list[ValidationIssue]:
    results = []
    for wall in model.objects_of_type("ExteriorWall", "InteriorWall", "FireRatedWall"):
        line = wall.geometry_mm.get("centerline", [])
        if len(line) != 2:
            results.append(issue("ERROR", "validate_wall_topology", "WALL_CENTERLINE_MISSING", "벽 중심선 정보가 없습니다.", wall.id))
            continue
        if line[0][0] != line[1][0] and line[0][1] != line[1][1]:
            results.append(issue("ERROR", "validate_wall_topology", "WALL_NOT_ORTHOGONAL", "현재 직교형 생성기에서 사선 벽이 발견되었습니다.", wall.id))
    return results


def validate_wall_thickness(model: SemanticBuildingModel) -> list[ValidationIssue]:
    results = []
    for wall in model.objects_of_type("ExteriorWall", "InteriorWall", "FireRatedWall"):
        thickness = float(wall.geometry_mm.get("thickness_mm", 0))
        minimum = 180 if wall.object_type in {"ExteriorWall", "FireRatedWall"} else 100
        if thickness < minimum:
            results.append(issue("ERROR", "validate_wall_thickness", "WALL_TOO_THIN", f"벽 두께 {thickness:.0f}mm가 연구 검토 최소값 {minimum}mm보다 작습니다.", wall.id))
    return results


def validate_structural_grid(model: SemanticBuildingModel) -> list[ValidationIssue]:
    if not model.structural_grid:
        return [issue("ERROR", "validate_structural_grid", "GRID_MISSING", "구조 그리드가 없습니다.")]
    return []


def validate_column_positions(model: SemanticBuildingModel) -> list[ValidationIssue]:
    results = []
    door_centers = [
        _center(item)
        for item in model.objects_of_type("DoorOpening")
    ]
    for column in model.objects_of_type("Column"):
        center = _center(column)
        if center is None:
            continue
        if any(point and math.dist(center, point) < 600 for point in door_centers):
            results.append(issue("ERROR", "validate_column_positions", "COLUMN_DOOR_COLLISION", "기둥이 문 개구부와 너무 가깝습니다.", column.id))
    return results


def validate_door_openings(model: SemanticBuildingModel) -> list[ValidationIssue]:
    results = []
    wall_ids = {
        item.id
        for item in model.objects_of_type("ExteriorWall", "InteriorWall", "FireRatedWall")
    }
    for door in model.objects_of_type("DoorOpening"):
        if door.parent_id not in wall_ids:
            results.append(issue("ERROR", "validate_door_openings", "DOOR_NOT_BOUND_TO_WALL", "DoorOpening이 실제 Wall 객체에 종속되지 않았습니다.", door.id))
        if len(door.connected_space_ids) < 2:
            results.append(issue("ERROR", "validate_door_openings", "DOOR_SPACE_LINK_MISSING", "문 양쪽 공간 연결정보가 부족합니다.", door.id))
        if float(door.attributes.get("clear_width_mm", 0)) < 800:
            results.append(issue("WARNING", "validate_door_openings", "DOOR_CLEAR_WIDTH_LOW", "문 유효폭이 800mm 미만입니다.", door.id))
    return results


def validate_window_on_exterior_wall(model: SemanticBuildingModel) -> list[ValidationIssue]:
    exterior_ids = {item.id for item in model.objects_of_type("ExteriorWall")}
    return [
        issue("ERROR", "validate_window_on_exterior_wall", "WINDOW_NOT_ON_EXTERIOR", "일반 창호가 외벽에 종속되지 않았습니다.", window.id)
        for window in model.objects_of_type("WindowOpening")
        if window.parent_id not in exterior_ids
    ]


def validate_room_area(model: SemanticBuildingModel) -> list[ValidationIssue]:
    results = []
    for room in model.objects_of_type("Room"):
        area = _polygon_area(room.geometry_mm["polygon"]) / 1_000_000.0
        if area < 1.2:
            results.append(issue("WARNING", "validate_room_area", "ROOM_AREA_SMALL", f"실 면적이 {area:.2f}㎡로 매우 작습니다.", room.id))
    return results


def validate_room_aspect_ratio(model: SemanticBuildingModel) -> list[ValidationIssue]:
    results = []
    for room in model.objects_of_type("Room", "Corridor"):
        x1, y1, x2, y2 = _bounds(room.geometry_mm["polygon"])
        short = max(1.0, min(x2 - x1, y2 - y1))
        ratio = max(x2 - x1, y2 - y1) / short
        if room.object_type == "Room" and ratio > 5.0:
            results.append(issue("WARNING", "validate_room_aspect_ratio", "ROOM_ASPECT_EXTREME", f"실 장단변비가 {ratio:.1f}:1입니다.", room.id))
    return results


def validate_required_spaces_by_use(model: SemanticBuildingModel) -> list[ValidationIssue]:
    profile = profile_for_plan(model.source_plan_name)
    labels = [
        str(item.attributes.get("label", item.category))
        for item in model.objects_of_type("Room", "Corridor", "Furniture", "FixedEquipment", "StorageRack", "ElevatorCore", "Shaft", "StairCore")
    ]
    matches = find_requirement_matches(labels, profile)
    return [
        issue("WARNING", "validate_required_spaces_by_use", "REQUIRED_SPACE_MISSING", f"{profile.building_use} 필수 공간 '{requirement.label}'이 도면에 확인되지 않습니다.", source_rule=requirement.code)
        for requirement in profile.required_spaces
        if requirement.required and not matches[requirement.code]
    ]


def validate_service_core(model: SemanticBuildingModel) -> list[ValidationIssue]:
    results = []
    if not model.objects_of_type("StairCore") and model.program_input.total_floor_count > 1:
        results.append(issue("ERROR", "validate_service_core", "STAIR_CORE_MISSING", "다층 건물에 계단 코어가 없습니다."))
    if not model.objects_of_type("ElevatorCore") and model.program_input.total_floor_count > 1:
        results.append(issue("WARNING", "validate_service_core", "ELEVATOR_CORE_MISSING", "다층 건물의 승강기 코어가 모델에 없습니다."))
    if not model.objects_of_type("Shaft"):
        results.append(issue("WARNING", "validate_service_core", "SERVICE_SHAFT_MISSING", "설비 샤프트가 모델에 없습니다."))
    return results


def validate_restrooms(model: SemanticBuildingModel) -> list[ValidationIssue]:
    labels = " ".join(str(item.attributes.get("label", "")) for item in model.objects_of_type("Room")).upper()
    if any(token in labels for token in ("BATH", "TOILET", "WC")):
        return []
    return [issue("WARNING", "validate_restrooms", "RESTROOM_MISSING", "화장실 또는 욕실 공간이 확인되지 않습니다.")]


def validate_accessible_spaces(model: SemanticBuildingModel) -> list[ValidationIssue]:
    if not model.program_input.accessibility_required:
        return []
    labels = " ".join(str(item.attributes.get("label", "")) for item in model.objects).upper()
    if "ACCESSIBLE" in labels or "BF WC" in labels:
        return []
    return [issue("REVIEW", "validate_accessible_spaces", "ACCESSIBILITY_REVIEW", "장애인 편의시설 적용 대상이지만 상세 접근성 공간이 확인되지 않습니다.")]


def validate_mechanical_electrical_spaces(model: SemanticBuildingModel) -> list[ValidationIssue]:
    labels = " ".join(str(item.attributes.get("label", item.category)) for item in model.objects).upper()
    missing = []
    if not any(token in labels for token in ("ELECTRICAL", "ELEC", "MDF", "TELECOM")):
        missing.append("전기·통신실")
    if not any(token in labels for token in ("MECHANICAL", "UTILITY", "SHAFT", "PS", "EPS")):
        missing.append("기계·설비 공간")
    return [
        issue("WARNING", "validate_mechanical_electrical_spaces", "MEP_SPACE_MISSING", f"{label}이 확인되지 않습니다.")
        for label in missing
    ]


def validate_space_adjacency(model: SemanticBuildingModel) -> list[ValidationIssue]:
    graph = _adjacency(model)
    return [
        issue("WARNING", "validate_space_adjacency", "SPACE_NOT_CONNECTED", "사용 공간에 문 또는 인접 공간 연결정보가 없습니다.", room.id)
        for room in model.objects_of_type("Room")
        if room.parent_id == model.floor.id and not graph.get(room.id)
    ]


def validate_program_area_schedule(model: SemanticBuildingModel) -> list[ValidationIssue]:
    gross = float(model.footprint.attributes.get("area_m2", 0))
    primary_rooms = [
        item
        for item in model.objects_of_type("Room", "Corridor")
        if item.parent_id == model.floor.id
    ]
    scheduled = sum(_polygon_area(item.geometry_mm["polygon"]) for item in primary_rooms) / 1_000_000.0
    if scheduled > gross * 1.15:
        return [issue("WARNING", "validate_program_area_schedule", "AREA_SCHEDULE_OVERLAP", f"공간 면적 합계 {scheduled:.1f}㎡가 외곽 면적 {gross:.1f}㎡를 초과합니다.")]
    return []


def validate_stair_geometry(model: SemanticBuildingModel) -> list[ValidationIssue]:
    results = []
    for core in model.objects_of_type("StairCore"):
        children = [item.object_type for item in model.objects if item.parent_id == core.id]
        for required in ("StairFlight", "StairLanding", "StairVoid", "Annotation"):
            if required not in children:
                results.append(issue("ERROR", "validate_stair_geometry", "STAIR_COMPONENT_MISSING", f"계단 코어에 {required} 객체가 없습니다.", core.id))
    return results


def validate_stair_riser_count(model: SemanticBuildingModel) -> list[ValidationIssue]:
    results = []
    for core in model.objects_of_type("StairCore"):
        if int(core.attributes.get("total_riser_count", 0)) < 2:
            results.append(
                issue(
                    "ERROR",
                    "validate_stair_riser_count",
                    "STAIR_RISER_INVALID",
                    "계단 총 단수가 2 미만입니다.",
                    core.id,
                )
            )
        riser_height = float(core.attributes.get("riser_height_mm", 0))
        maximum_riser = float(
            core.attributes.get("maximum_riser_height_mm", 175)
        )
        if riser_height > maximum_riser:
            results.append(
                issue(
                    "ERROR",
                    "validate_stair_riser_count",
                    "STAIR_RISER_TOO_HIGH",
                    (
                        f"계단 단높이 {riser_height:.1f}mm가 적용 기준 "
                        f"{maximum_riser:.1f}mm를 초과합니다."
                    ),
                    core.id,
                )
            )
    return results


def validate_stair_tread_depth(model: SemanticBuildingModel) -> list[ValidationIssue]:
    return [
        issue("ERROR", "validate_stair_tread_depth", "STAIR_TREAD_BELOW_DESIGN_DEFAULT", f"계단 단너비 {float(core.attributes.get('tread_depth_mm', 0)):.1f}mm가 DESIGN_DEFAULT 280mm보다 작습니다.", core.id)
        for core in model.objects_of_type("StairCore")
        if float(core.attributes.get("tread_depth_mm", 0)) < 280
    ]


def validate_stair_clear_width(model: SemanticBuildingModel) -> list[ValidationIssue]:
    return [
        issue(
            "ERROR",
            "validate_stair_clear_width",
            "STAIR_WIDTH_BELOW_REQUIRED",
            (
                f"계단 유효폭 {float(core.attributes.get('clear_width_mm', 0)):.1f}mm가 "
                f"적용 기준 {float(core.attributes.get('required_clear_width_mm', 1200)):.1f}mm보다 작습니다."
            ),
            core.id,
        )
        for core in model.objects_of_type("StairCore")
        if float(core.attributes.get("clear_width_mm", 0))
        < float(core.attributes.get("required_clear_width_mm", 1200))
    ]


def validate_stair_landing(model: SemanticBuildingModel) -> list[ValidationIssue]:
    return [
        issue("ERROR", "validate_stair_landing", "STAIR_LANDING_TOO_SHORT", "계단참 깊이가 계단 유효폭보다 작습니다.", core.id)
        for core in model.objects_of_type("StairCore")
        if float(core.attributes.get("landing_depth_mm", 0)) < float(core.attributes.get("clear_width_mm", 0))
    ]


def validate_stair_headroom(model: SemanticBuildingModel) -> list[ValidationIssue]:
    return [
        issue("ERROR", "validate_stair_headroom", "STAIR_HEADROOM_LOW", "계단 유효높이가 2,100mm 미만입니다.", core.id)
        for core in model.objects_of_type("StairCore")
        if float(core.attributes.get("headroom_mm", 0)) < 2100
    ]


def validate_stair_door_clearance(model: SemanticBuildingModel) -> list[ValidationIssue]:
    stair_ids = {item.id for item in model.objects_of_type("StairCore")}
    results = []
    for door in model.objects_of_type("DoorOpening"):
        if any("STAIR" in value for value in door.connected_space_ids) and float(door.attributes.get("clear_width_mm", 0)) < 900:
            results.append(issue("WARNING", "validate_stair_door_clearance", "STAIR_DOOR_WIDTH_REVIEW", "계단실 출입문 유효폭이 900mm 미만입니다.", door.id))
    if stair_ids and not any(any("STAIR" in value for value in door.connected_space_ids) for door in model.objects_of_type("DoorOpening")):
        results.append(issue("ERROR", "validate_stair_door_clearance", "STAIR_DOOR_MISSING", "계단 코어와 연결된 출입문이 없습니다."))
    return results


def validate_stair_vertical_connection(model: SemanticBuildingModel) -> list[ValidationIssue]:
    results = []
    for core in model.objects_of_type("StairCore"):
        if model.program_input.total_floor_count > 1 and not (
            core.attributes.get("connected_floor_above")
            or core.attributes.get("connected_floor_below")
        ):
            results.append(issue("ERROR", "validate_stair_vertical_connection", "STAIR_VERTICAL_LINK_MISSING", "다층 계단에 상하층 연결 노드가 없습니다.", core.id))
    return results


def validate_stair_discharge_path(model: SemanticBuildingModel) -> list[ValidationIssue]:
    exit_ids = {item.id for item in model.objects_of_type("Exit")}
    return [
        issue("ERROR", "validate_stair_discharge_path", "STAIR_DISCHARGE_MISSING", "피난층 계단이 실제 discharge exit에 연결되지 않았습니다.", core.id)
        for core in model.objects_of_type("StairCore")
        if core.attributes.get("discharge_floor") and core.attributes.get("discharge_exit_id") not in exit_ids
    ]


def validate_stair_enclosure(model: SemanticBuildingModel) -> list[ValidationIssue]:
    return [
        issue("REVIEW", "validate_stair_enclosure", "STAIR_FIRE_RATING_REVIEW", "계단실 방화구획 등급은 연구 가정이며 전문가 검토가 필요합니다.", core.id)
        for core in model.objects_of_type("StairCore")
        if not core.fire_rating or "RESEARCH_ASSUMPTION" in core.fire_rating
    ]


def validate_stair_separation(model: SemanticBuildingModel) -> list[ValidationIssue]:
    stairs = model.objects_of_type("StairCore")
    if len(stairs) < 2:
        return [issue("REVIEW", "validate_stair_separation", "TWO_STAIR_APPLICABILITY_REVIEW", "2개 직통계단 필요 여부와 이격 기준 적용 여부를 수용인원·용도별로 검토해야 합니다.")]
    centers = [center for center in (_center(item) for item in stairs) if center]
    max_distance = max(math.dist(a, b) for a in centers for b in centers)
    min_x, min_y, max_x, max_y = model.transform.model_bounds_mm
    diagonal = math.hypot(max_x - min_x, max_y - min_y)
    ratio = 1 / 3 if model.program_input.sprinkler_installed else 1 / 2
    if max_distance < diagonal * ratio:
        return [issue("ERROR", "validate_stair_separation", "STAIR_SEPARATION_LOW", f"계단 이격 {max_distance / 1000:.1f}m가 평면 대각선의 요구 연구비율 {ratio:.3f}에 미달합니다.")]
    return []


def _load_rules() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[1] / "rules" / "kr_research_review_2026-07-27.json"
    return json.loads(path.read_text(encoding="utf-8"))


def validate_corridor_width(model: SemanticBuildingModel) -> list[ValidationIssue]:
    rules = _load_rules()["rules"]
    profile = profile_for_plan(model.source_plan_name)
    rule = next(item for item in rules if item["rule_name"] == profile.corridor_rule_id)
    value = rule["value_mm"]
    if isinstance(value, list):
        area = model.program_input.target_floor_area_m2
        required = value[0] if area < 500 else value[1] if area < 1000 else value[2]
    else:
        required = value
    provided = int(model.floor.attributes.get("source_min_corridor_width_mm", 0))
    if provided < required:
        return [issue("ERROR", "validate_corridor_width", "CORRIDOR_WIDTH_LOW", f"표시 복도폭 {provided}mm가 연구 검토값 {required}mm보다 작습니다.", source_rule=rule["rule_name"])]
    return []


def validate_corridor_continuity(model: SemanticBuildingModel) -> list[ValidationIssue]:
    if model.objects_of_type("Corridor"):
        return []
    return [issue("ERROR", "validate_corridor_continuity", "CORRIDOR_MISSING", "공용 보행 복도가 모델에 없습니다.")]


def validate_dead_end_corridor(model: SemanticBuildingModel) -> list[ValidationIssue]:
    results = []
    for corridor in model.objects_of_type("Corridor"):
        x1, y1, x2, y2 = _bounds(corridor.geometry_mm["polygon"])
        length = max(x2 - x1, y2 - y1)
        if length > 30000:
            results.append(issue("REVIEW", "validate_dead_end_corridor", "DEAD_END_REVIEW", f"복도 장변이 {length / 1000:.1f}m이므로 막다른 복도 여부를 그래프에서 수동 검토해야 합니다.", corridor.id))
    return results


def validate_room_to_corridor_path(model: SemanticBuildingModel) -> list[ValidationIssue]:
    graph = _adjacency(model)
    corridor_ids = {item.id for item in model.objects_of_type("Corridor")}
    results = []
    for room in model.objects_of_type("Room"):
        if room.parent_id != model.floor.id:
            continue
        if not (_reachable(graph, room.id) & corridor_ids):
            results.append(issue("ERROR", "validate_room_to_corridor_path", "ROOM_NO_CORRIDOR_PATH", "실에서 공용복도로 연결되는 의미 그래프 경로가 없습니다.", room.id))
    return results


def validate_room_to_exit_path(model: SemanticBuildingModel) -> list[ValidationIssue]:
    graph = _adjacency(model)
    exit_ids = {item.id for item in model.objects_of_type("Exit")}
    results = []
    for room in model.objects_of_type("Room", "Corridor"):
        if room.parent_id not in {model.floor.id, None}:
            continue
        if not (_reachable(graph, room.id) & exit_ids):
            results.append(issue("ERROR", "validate_room_to_exit_path", "ROOM_NO_EXIT_PATH", "사용 공간에서 안전 출구까지 의미 그래프 경로가 없습니다.", room.id))
    return results


def validate_travel_distance(model: SemanticBuildingModel) -> list[ValidationIssue]:
    exits = [_center(item) for item in model.objects_of_type("Exit")]
    exits = [point for point in exits if point]
    if not exits:
        return [issue("ERROR", "validate_travel_distance", "EXIT_MISSING", "보행거리 검토 대상 출구가 없습니다.")]
    results = []
    for room in model.objects_of_type("Room"):
        center = _center(room)
        if center and min(math.dist(center, exit_point) for exit_point in exits) > 30000:
            results.append(issue("REVIEW", "validate_travel_distance", "TRAVEL_DISTANCE_REVIEW", "직선거리도 30m를 넘으므로 실제 보행경로 30m 기준 검토가 필요합니다.", room.id))
    return results


def validate_two_way_egress(model: SemanticBuildingModel) -> list[ValidationIssue]:
    exits = model.objects_of_type("Exit")
    if model.program_input.occupant_load and model.program_input.occupant_load >= 50 and len(exits) < 2:
        return [issue("ERROR", "validate_two_way_egress", "SECOND_EXIT_MISSING", "예상 수용인원 50명 이상인 연구 모델에 독립 출구 후보가 2개 미만입니다.")]
    return []


def validate_exit_to_safe_area(model: SemanticBuildingModel) -> list[ValidationIssue]:
    safe_ids = {item.id for item in model.objects_of_type("ExteriorSafeArea")}
    return [
        issue("ERROR", "validate_exit_to_safe_area", "EXIT_SAFE_AREA_LINK_MISSING", "출구가 외부 안전영역 노드와 연결되지 않았습니다.", exit_item.id)
        for exit_item in model.objects_of_type("Exit")
        if not (set(exit_item.connected_space_ids) & safe_ids)
    ]


def validate_door_swing_clearance(model: SemanticBuildingModel) -> list[ValidationIssue]:
    return [
        issue("REVIEW", "validate_door_swing_clearance", "DOOR_SWING_DYNAMIC_REVIEW", "문 회전영역과 이동식 가구의 현장 상태는 별도 검토가 필요합니다.", door.id)
        for door in model.objects_of_type("DoorOpening")
        if door.attributes.get("state") != "OPEN"
    ]


def validate_furniture_clearance(model: SemanticBuildingModel) -> list[ValidationIssue]:
    results = []
    for furniture in model.objects_of_type("Furniture", "FixedEquipment", "StorageRack"):
        polygon = furniture.geometry_mm.get("polygon")
        if polygon and _polygon_area(polygon) <= 0:
            results.append(issue("ERROR", "validate_furniture_clearance", "FURNITURE_GEOMETRY_INVALID", "가구 또는 설비 Polygon의 면적이 0입니다.", furniture.id))
    return results


def validate_shared_transform(model: SemanticBuildingModel) -> list[ValidationIssue]:
    matrix = model.transform.model_to_pixel_matrix
    inverse = model.transform.pixel_to_model_matrix
    product = np.asarray(matrix) @ np.asarray(inverse)
    if not np.allclose(product, np.eye(3), atol=1e-9):
        return [issue("ERROR", "validate_shared_transform", "TRANSFORM_INVERSE_MISMATCH", "공통 좌표변환 행렬과 역행렬이 일치하지 않습니다.")]
    return []


def validate_layer_alignment(routing_mask: np.ndarray, display_reference: np.ndarray) -> list[ValidationIssue]:
    if routing_mask.shape != display_reference.shape:
        return [issue("ERROR", "validate_layer_alignment", "LAYER_SIZE_MISMATCH", "Routing과 Display 참조 레이어의 크기가 다릅니다.")]
    mismatch = int(np.count_nonzero(routing_mask != display_reference))
    if mismatch:
        return [issue("ERROR", "validate_layer_alignment", "LAYER_PIXEL_MISMATCH", f"레이어 정합 불일치 픽셀이 {mismatch}개입니다.")]
    return []


def validate_door_alignment(model: SemanticBuildingModel) -> list[ValidationIssue]:
    metadata_points = [model.transform.to_pixel(tuple(item.geometry_mm["center"])) for item in model.objects_of_type("DoorOpening")]
    if len(metadata_points) != len(model.objects_of_type("DoorOpening")):
        return [issue("ERROR", "validate_door_alignment", "DOOR_COORDINATE_MISSING", "문 좌표 변환이 누락되었습니다.")]
    return []


def validate_exit_alignment(model: SemanticBuildingModel) -> list[ValidationIssue]:
    for exit_item in model.objects_of_type("Exit"):
        point = model.transform.to_pixel(tuple(exit_item.geometry_mm["point"]))
        round_trip = model.transform.to_model(point)
        if math.dist(round_trip, tuple(exit_item.geometry_mm["point"])) > 1 / model.transform.scale_px_per_mm:
            return [issue("ERROR", "validate_exit_alignment", "EXIT_ALIGNMENT_ERROR", "출구 왕복 좌표 오차가 1pixel을 초과합니다.", exit_item.id)]
    return []


def validate_mask_connectivity(routing_mask: np.ndarray) -> list[ValidationIssue]:
    components, labels = cv2.connectedComponents((routing_mask > 0).astype(np.uint8))
    if components <= 1:
        return [issue("ERROR", "validate_mask_connectivity", "MASK_NO_WALKABLE_AREA", "Routing mask에 보행 가능 영역이 없습니다.")]
    areas = [int(np.count_nonzero(labels == index)) for index in range(1, components)]
    if len([area for area in areas if area > 100]) > 5:
        return [issue("WARNING", "validate_mask_connectivity", "MASK_FRAGMENTED", "보행 가능 영역이 다수의 큰 컴포넌트로 분절되어 있습니다.")]
    return []


def validate_mask_no_artifacts(routing_mask: np.ndarray) -> list[ValidationIssue]:
    values = set(np.unique(routing_mask).tolist())
    if not values <= {0, 255}:
        return [issue("ERROR", "validate_mask_no_artifacts", "MASK_NOT_BINARY", f"Routing mask에 0/255 외 값 {sorted(values - {0, 255})}이 있습니다.")]
    return []


def validate_route_collision(routing_mask: np.ndarray, route_pixels: list[tuple[int, int]]) -> list[ValidationIssue]:
    collisions = sum(
        1
        for x, y in route_pixels
        if not (0 <= x < routing_mask.shape[1] and 0 <= y < routing_mask.shape[0])
        or routing_mask[y, x] == 0
    )
    if collisions:
        return [issue("ERROR", "validate_route_collision", "ROUTE_BLOCKED_INTERSECTION", f"경로 점 중 BLOCKED 교차가 {collisions}개입니다.")]
    return []


def validate_route_clearance(routing_mask: np.ndarray, route_pixels: list[tuple[int, int]], minimum_px: float = 2.0) -> list[ValidationIssue]:
    distance = cv2.distanceTransform((routing_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    values = [float(distance[y, x]) for x, y in route_pixels if 0 <= x < routing_mask.shape[1] and 0 <= y < routing_mask.shape[0]]
    if values and min(values) < minimum_px:
        return [issue("WARNING", "validate_route_clearance", "ROUTE_CLEARANCE_LOW", f"경로 최소 벽 이격이 {min(values):.1f}px입니다.")]
    return []


def validate_technical_sheet_scale(model: SemanticBuildingModel) -> list[ValidationIssue]:
    if not model.program_input.technical_scale.startswith("1:"):
        return [issue("ERROR", "validate_technical_sheet_scale", "TECHNICAL_SCALE_INVALID", "기술 도면 축척이 AUTO 계산값으로 확정되지 않았습니다.")]
    return [issue("REVIEW", "validate_technical_sheet_scale", "PRINT_CALIBRATION_REQUIRED", "PDF 출력 장치의 실제 용지 배율은 인쇄 전 전문가가 교정해야 합니다.")]


def validate_dimension_chain(model: SemanticBuildingModel) -> list[ValidationIssue]:
    dimensions = model.objects_of_type("Dimension")
    if not dimensions:
        return [issue("ERROR", "validate_dimension_chain", "DIMENSION_MISSING", "전체 치수 객체가 없습니다.")]
    return []


def validate_16_9_output(image: np.ndarray) -> list[ValidationIssue]:
    height, width = image.shape[:2]
    if (width, height) != (1920, 1080):
        return [issue("ERROR", "validate_16_9_output", "GUIDANCE_SIZE_INVALID", f"안내 지도 크기가 {width}×{height}입니다.")]
    return []


def validate_text_readability(image: np.ndarray) -> list[ValidationIssue]:
    if image.shape[1] < 1280:
        return [issue("WARNING", "validate_text_readability", "OUTPUT_RESOLUTION_LOW", "표시 해상도가 화면용 텍스트 가독성 기준보다 낮습니다.")]
    return []


def validate_title_block(model: SemanticBuildingModel) -> list[ValidationIssue]:
    if model.program_input.output_sheet == "AUTO":
        return [issue("ERROR", "validate_title_block", "SHEET_NOT_RESOLVED", "출력 용지가 AUTO 상태로 남아 있습니다.")]
    return []


def validate_no_clipping(model: SemanticBuildingModel) -> list[ValidationIssue]:
    left, top, right, bottom = model.transform.viewport_px
    if left < 0 or top < 0 or right > model.transform.canvas_width or bottom > model.transform.canvas_height:
        return [issue("ERROR", "validate_no_clipping", "VIEWPORT_OUTSIDE_CANVAS", "공통 viewport가 캔버스를 벗어납니다.")]
    return []


def legal_review_issues(model: SemanticBuildingModel) -> list[ValidationIssue]:
    program = model.program_input
    required_fields = {
        "building_use": program.building_use,
        "floor_level": program.floor_level,
        "total_floor_count": program.total_floor_count,
        "target_floor_area_m2": program.target_floor_area_m2,
        "occupant_load": program.occupant_load,
        "is_evacuation_floor": program.is_evacuation_floor,
        "fire_resistant_structure": program.fire_resistant_structure,
        "sprinkler_installed": program.sprinkler_installed,
        "accessibility_required": program.accessibility_required,
        "municipality": program.municipality,
    }
    results = []
    for name, value in required_fields.items():
        if value is None or value == "":
            results.append(issue("REVIEW", "legal_review_issues", "LEGAL_INPUT_MISSING", f"법규 검토 입력 '{name}'이 없습니다."))
    results.append(issue("REVIEW", "legal_review_issues", "LOCAL_ORDINANCE_REVIEW", "지방자치단체 조례와 소방 적용 조건을 전문가가 확인해야 합니다."))
    results.append(issue("REVIEW", "legal_review_issues", "NO_AUTOMATIC_APPROVAL", "본 결과는 연구 검토이며 건축 인허가 적합성을 자동 보증하지 않습니다."))
    return results


MODEL_VALIDATORS = (
    validate_building_footprint,
    validate_closed_room_polygons,
    validate_wall_topology,
    validate_wall_thickness,
    validate_structural_grid,
    validate_column_positions,
    validate_door_openings,
    validate_window_on_exterior_wall,
    validate_room_area,
    validate_room_aspect_ratio,
    validate_required_spaces_by_use,
    validate_service_core,
    validate_restrooms,
    validate_accessible_spaces,
    validate_mechanical_electrical_spaces,
    validate_space_adjacency,
    validate_program_area_schedule,
    validate_stair_geometry,
    validate_stair_riser_count,
    validate_stair_tread_depth,
    validate_stair_clear_width,
    validate_stair_landing,
    validate_stair_headroom,
    validate_stair_door_clearance,
    validate_stair_vertical_connection,
    validate_stair_discharge_path,
    validate_stair_enclosure,
    validate_stair_separation,
    validate_corridor_width,
    validate_corridor_continuity,
    validate_dead_end_corridor,
    validate_room_to_corridor_path,
    validate_room_to_exit_path,
    validate_travel_distance,
    validate_two_way_egress,
    validate_exit_to_safe_area,
    validate_door_swing_clearance,
    validate_furniture_clearance,
    validate_shared_transform,
    validate_door_alignment,
    validate_exit_alignment,
    validate_technical_sheet_scale,
    validate_dimension_chain,
    validate_title_block,
    validate_no_clipping,
)


def summarize_issues(items: Iterable[ValidationIssue]) -> dict[str, int]:
    counts = {"ERROR": 0, "WARNING": 0, "REVIEW": 0}
    for item in items:
        counts[item.severity] = counts.get(item.severity, 0) + 1
    return counts


def run_validations(
    model: SemanticBuildingModel,
    *,
    routing_mask: np.ndarray,
    display_reference: np.ndarray,
    route_pixels: list[tuple[int, int]],
    guidance_image: np.ndarray,
) -> dict[str, Any]:
    items: list[ValidationIssue] = []
    for validator in MODEL_VALIDATORS:
        items.extend(validator(model))
    items.extend(validate_layer_alignment(routing_mask, display_reference))
    items.extend(validate_mask_connectivity(routing_mask))
    items.extend(validate_mask_no_artifacts(routing_mask))
    items.extend(validate_route_collision(routing_mask, route_pixels))
    items.extend(validate_route_clearance(routing_mask, route_pixels))
    items.extend(validate_16_9_output(guidance_image))
    items.extend(validate_text_readability(guidance_image))
    items.extend(legal_review_issues(model))
    counts = summarize_issues(items)
    status = (
        "FAILED"
        if counts["ERROR"]
        else "NEEDS_MANUAL_REVIEW"
        if counts["WARNING"] or counts["REVIEW"]
        else "RESEARCH_VALIDATED"
    )
    return {
        "model_id": model.model_id,
        "status": status,
        "counts": counts,
        "issues": [asdict(item) for item in items],
        "legal_disclaimer": (
            "연구 및 화재 대피 시뮬레이션용 결과이며 "
            "건축 인허가나 실제 시공용 도면 인증이 아닙니다."
        ),
    }
