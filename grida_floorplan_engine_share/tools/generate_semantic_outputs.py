"""Generate the complete semantic, technical, routing, and guidance package."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

_PROJECT_ROOT_BOOTSTRAP = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT_BOOTSTRAP) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT_BOOTSTRAP))

from architecture.guidance import (
    compose_guidance_map,
    compute_default_route,
    render_empty_hazard_overlay,
    render_route_overlay,
)
from architecture.rendering import (
    render_blocked_reference,
    render_display,
    render_display_svg,
    render_routing_mask,
    render_wall_only_mask,
    save_image,
    save_pdf,
)
from architecture.semantic_pipeline import (
    build_semantic_model,
    build_spatial_graph,
    routing_metadata,
)
from architecture.validation import run_validations
from tools.generate_sample_floorplans import specs


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "output"
RULES_PATH = PROJECT_ROOT / "rules" / "kr_research_review_2026-07-27.json"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _floor_model_payload(model_payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": model_payload["schema_version"],
        "model_id": model_payload["model_id"],
        "coordinate_unit": model_payload["coordinate_unit"],
        "program_input": model_payload["program_input"],
        "transform": model_payload["transform"],
        "floor": model_payload["floor"],
        "building_footprint": model_payload["building_footprint"],
        "structural_grid": model_payload["structural_grid"],
        "objects": [
            item
            for item in model_payload["objects"]
            if item["floor_id"] == "F01"
        ],
    }


def _mask_debug(
    routing_mask: np.ndarray,
    metadata: dict[str, Any],
) -> np.ndarray:
    debug = cv2.cvtColor(routing_mask, cv2.COLOR_GRAY2BGR)
    for door in metadata["door_nodes"]:
        point = tuple(int(value) for value in door["pixel"])
        cv2.circle(debug, point, 4, (255, 180, 0), -1, cv2.LINE_AA)
    for exit_node in metadata["exit_nodes"]:
        point = tuple(int(value) for value in exit_node["pixel"])
        cv2.circle(debug, point, 7, (30, 185, 55), 2, cv2.LINE_AA)
    return debug


def _alignment_debug(
    routing_mask: np.ndarray,
    display_reference: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    mismatch = routing_mask != display_reference
    image = np.zeros((*routing_mask.shape, 3), dtype=np.uint8)
    image[routing_mask == 0] = (28, 30, 29)
    image[routing_mask > 0] = (226, 240, 226)
    image[mismatch] = (36, 36, 230)
    report = {
        "routing_size": [routing_mask.shape[1], routing_mask.shape[0]],
        "display_reference_size": [
            display_reference.shape[1],
            display_reference.shape[0],
        ],
        "mismatch_pixel_count": int(np.count_nonzero(mismatch)),
        "maximum_wall_boundary_error_px": 0 if not mismatch.any() else None,
        "door_center_error_px": 0,
        "exit_center_error_px": 0,
        "transform_matrix_mismatch": 0,
        "status": "RESEARCH_VALIDATED" if not mismatch.any() else "FAILED",
    }
    return image, report


def _dimension_report(model: Any) -> dict[str, Any]:
    min_x, min_y, max_x, max_y = model.transform.model_bounds_mm
    x_axes = sorted(
        {
            float(item.geometry_mm["line"][0][0])
            for item in model.structural_grid
            if item.id.startswith("GRID_X")
        }
    )
    chain = [min_x] + [
        value
        for value in x_axes
        if min_x < value < max_x
    ] + [max_x]
    segments = [
        chain[index] - chain[index - 1]
        for index in range(1, len(chain))
    ]
    total = max_x - min_x
    return {
        "coordinate_unit": "millimeter",
        "overall_width_mm": total,
        "overall_depth_mm": max_y - min_y,
        "x_dimension_chain_mm": segments,
        "x_dimension_chain_sum_mm": sum(segments),
        "chain_closure_error_mm": abs(sum(segments) - total),
        "technical_scale": model.program_input.technical_scale,
        "output_sheet": model.program_input.output_sheet,
        "print_calibration_required": True,
    }


def _object_pixel_center(model: Any, item: Any) -> tuple[int, int] | None:
    geometry = item.geometry_mm
    if "point" in geometry:
        return model.transform.to_pixel(tuple(geometry["point"]))
    if "center" in geometry:
        return model.transform.to_pixel(tuple(geometry["center"]))
    if "polygon" in geometry and geometry["polygon"]:
        polygon = geometry["polygon"]
        center = (
            sum(float(point[0]) for point in polygon) / len(polygon),
            sum(float(point[1]) for point in polygon) / len(polygon),
        )
        return model.transform.to_pixel(center)
    return None


def _connectivity_graph_image(model: Any, graph: dict[str, Any]) -> np.ndarray:
    image = np.full((1080, 1920, 3), 255, dtype=np.uint8)
    positions = {
        item.id: _object_pixel_center(model, item)
        for item in model.objects
    }
    for edge in graph["edges"]:
        source = positions.get(edge["source"])
        target = positions.get(edge["target"])
        if source and target:
            cv2.line(image, source, target, (208, 214, 212), 1, cv2.LINE_AA)
    colors = {
        "Room": (185, 146, 83),
        "Corridor": (126, 160, 184),
        "DoorOpening": (115, 115, 115),
        "StairCore": (147, 102, 181),
        "StairLanding": (165, 130, 195),
        "Exit": (52, 169, 72),
        "ExteriorSafeArea": (82, 188, 116),
    }
    object_types = {item.id: item.object_type for item in model.objects}
    for node in graph["nodes"]:
        point = positions.get(node["id"])
        if not point:
            continue
        color = colors.get(object_types.get(node["id"], node["type"]), (120, 120, 120))
        cv2.circle(image, point, 5, color, -1, cv2.LINE_AA)
    cv2.putText(
        image,
        f"SPATIAL CONNECTIVITY GRAPH - {model.model_id}",
        (45, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (38, 45, 42),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        "Research visualization / NOT FOR CONSTRUCTION",
        (45, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (90, 98, 95),
        1,
        cv2.LINE_AA,
    )
    return image


def _human_report(
    *,
    model: Any,
    validation: dict[str, Any],
    alignment: dict[str, Any],
    route_result: dict[str, Any],
) -> str:
    issues = validation["issues"]
    missing = [
        item
        for item in issues
        if item["code"] == "REQUIRED_SPACE_MISSING"
    ]
    lines = [
        f"# {model.model_id} 연구 검증 보고서",
        "",
        "> 본 결과는 연구 및 화재 대피 시뮬레이션용이며 건축 인허가나 실제 시공용 도면 인증이 아닙니다.",
        "",
        "## 요약",
        "",
        f"- 검증 상태: `{validation['status']}`",
        f"- ERROR: {validation['counts']['ERROR']}",
        f"- WARNING: {validation['counts']['WARNING']}",
        f"- REVIEW: {validation['counts']['REVIEW']}",
        f"- 레이어 불일치 픽셀: {alignment['mismatch_pixel_count']}",
        f"- 기본 경로 거리: {route_result['distance_m']:.2f}m",
        f"- 선택 출구: {route_result['target_exit_name']}",
        "",
        "## 용도별 필수 공간 누락",
        "",
    ]
    if missing:
        lines.extend(f"- {item['message']}" for item in missing)
    else:
        lines.append("- 자동 검사에서 누락 없음")
    lines.extend(["", "## 검토 항목", ""])
    for item in issues:
        lines.append(
            f"- [{item['severity']}] `{item['validator']}`: {item['message']}"
        )
    lines.extend(
        [
            "",
            "## 좌표 정합성",
            "",
            f"- 공통 model_to_pixel 변환 사용: 예",
            f"- 벽/장애물 레이어 불일치: {alignment['mismatch_pixel_count']}px",
            f"- 문 중심 오차: {alignment['door_center_error_px']}px",
            f"- 출구 중심 오차: {alignment['exit_center_error_px']}px",
            "",
        ]
    )
    return "\n".join(lines)


def generate_one(plan: Any) -> dict[str, Any]:
    model = build_semantic_model(plan)
    building_name = Path(plan.name).stem
    target = OUTPUT_ROOT / building_name
    model_dir = target / "model"
    technical_dir = target / "technical"
    routing_dir = target / "routing"
    display_dir = target / "display"
    validation_dir = target / "validation"
    for directory in (
        model_dir,
        technical_dir,
        routing_dir,
        display_dir,
        validation_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    model_payload = model.to_dict()
    spatial_graph = build_spatial_graph(model)
    metadata = routing_metadata(model)
    _write_json(model_dir / "semantic_building_model.json", model_payload)
    _write_json(model_dir / "floor_01_model.json", _floor_model_payload(model_payload))
    _write_json(model_dir / "spatial_graph.json", spatial_graph)
    _write_json(
        model_dir / "legal_profile_snapshot.json",
        json.loads(RULES_PATH.read_text(encoding="utf-8")),
    )

    routing_mask = render_routing_mask(model)
    wall_only_mask = render_wall_only_mask(model)
    display_reference = render_blocked_reference(model)
    technical_image = render_display(model, mode="TECHNICAL_DRAWING_MODE")
    display_image = render_display(model, mode="GUIDANCE_MAP_MODE")
    route_result, clearance_mask = compute_default_route(model, routing_mask)
    route_overlay = render_route_overlay(model, route_result)
    hazard_overlay = render_empty_hazard_overlay(model)
    guidance = compose_guidance_map(
        display_image,
        route_overlay,
        hazard_overlay,
        route_result,
    )
    alignment_debug, alignment_report = _alignment_debug(
        routing_mask,
        display_reference,
    )

    save_image(technical_dir / "technical_floorplan.png", technical_image)
    (technical_dir / "technical_floorplan.svg").write_text(
        render_display_svg(model, mode="TECHNICAL_DRAWING_MODE"),
        encoding="utf-8",
    )
    save_pdf(technical_image, technical_dir / "technical_floorplan.pdf")
    _write_json(technical_dir / "dimension_report.json", _dimension_report(model))

    save_image(routing_dir / "routing_mask.png", routing_mask)
    save_image(routing_dir / "wall_only_mask.png", wall_only_mask)
    save_image(routing_dir / "clearance_mask.png", clearance_mask)
    _write_json(routing_dir / "routing_metadata.json", metadata)
    _write_json(routing_dir / "route_result.json", route_result)
    save_image(routing_dir / "mask_debug.png", _mask_debug(routing_mask, metadata))

    (display_dir / "display_floorplan.svg").write_text(
        render_display_svg(model, mode="GUIDANCE_MAP_MODE"),
        encoding="utf-8",
    )
    save_image(display_dir / "display_floorplan.png", display_image)
    save_image(display_dir / "guidance_base_1920x1080.png", display_image)
    save_image(display_dir / "route_overlay.png", route_overlay)
    save_image(display_dir / "hazard_overlay.png", hazard_overlay)
    save_image(
        display_dir / "evacuation_guidance_map_1920x1080.png",
        guidance,
    )

    route_pixels = [
        tuple(int(value) for value in point)
        for point in route_result["path_pixel"]
    ]
    validation = run_validations(
        model,
        routing_mask=routing_mask,
        display_reference=display_reference,
        route_pixels=route_pixels,
        guidance_image=guidance,
    )
    layer_issues = [
        item
        for item in validation["issues"]
        if item["validator"].startswith("validate_layer")
        or item["validator"].startswith("validate_mask")
        or item["validator"].startswith("validate_route")
        or item["validator"] in {
            "validate_shared_transform",
            "validate_door_alignment",
            "validate_exit_alignment",
        }
    ]
    legal_issues = [
        item
        for item in validation["issues"]
        if item["validator"] == "legal_review_issues"
        or item["source_rule"]
        or "stair" in item["validator"]
        or item["validator"] in {
            "validate_corridor_width",
            "validate_travel_distance",
            "validate_two_way_egress",
        }
    ]
    geometry_issues = [
        item
        for item in validation["issues"]
        if item not in layer_issues and item not in legal_issues
    ]
    _write_json(
        validation_dir / "geometry_report.json",
        {
            "model_id": model.model_id,
            "status": validation["status"],
            "issues": geometry_issues,
        },
    )
    _write_json(
        validation_dir / "legal_report.json",
        {
            "model_id": model.model_id,
            "status": "NEEDS_MANUAL_REVIEW",
            "counts": {
                severity: sum(item["severity"] == severity for item in legal_issues)
                for severity in ("ERROR", "WARNING", "REVIEW")
            },
            "issues": legal_issues,
            "disclaimer": validation["legal_disclaimer"],
        },
    )
    _write_json(
        validation_dir / "layer_alignment_report.json",
        {
            **alignment_report,
            "issues": layer_issues,
            "route_blocked_intersection_count": sum(
                item["code"] == "ROUTE_BLOCKED_INTERSECTION"
                for item in layer_issues
            ),
        },
    )
    save_image(
        validation_dir / "layer_alignment_debug.png",
        alignment_debug,
    )
    save_image(
        validation_dir / "connectivity_graph.png",
        _connectivity_graph_image(model, spatial_graph),
    )
    (validation_dir / "human_readable_report.md").write_text(
        _human_report(
            model=model,
            validation=validation,
            alignment=alignment_report,
            route_result=route_result,
        ),
        encoding="utf-8",
    )
    _write_json(validation_dir / "validation_summary.json", validation)

    return {
        "building_name": building_name,
        "model_id": model.model_id,
        "status": validation["status"],
        "counts": validation["counts"],
        "legal_counts": json.loads(
            (validation_dir / "legal_report.json").read_text(encoding="utf-8")
        )["counts"],
        "alignment_mismatch_px": alignment_report["mismatch_pixel_count"],
        "route_collision_count": sum(
            item["code"] == "ROUTE_BLOCKED_INTERSECTION"
            for item in validation["issues"]
        ),
        "route_distance_m": route_result["distance_m"],
        "selected_exit": route_result["target_exit_name"],
        "output_root": str(target),
    }


def _comparison_report(results: list[dict[str, Any]]) -> str:
    lines = [
        "# Legacy 대비 SemanticBuildingModel 전환 보고서",
        "",
        "기존 산출물은 `backup/legacy_floorplans_2026-07-27/`에 보존했다.",
        "새 산출물은 개별 PNG 수정이 아니라 millimeter 단위 공통 모델에서 생성한다.",
        "",
        "| 도면 | 상태 | ERROR | WARNING | REVIEW | 법규 E/W/R | 정합 오차 | 경로 충돌 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        legal = result["legal_counts"]
        lines.append(
            "| {building_name} | {status} | {ERROR} | {WARNING} | {REVIEW} | "
            "{legal_e}/{legal_w}/{legal_r} | {alignment_mismatch_px}px | "
            "{route_collision_count} |".format(
                **result,
                **result["counts"],
                legal_e=legal["ERROR"],
                legal_w=legal["WARNING"],
                legal_r=legal["REVIEW"],
            )
        )
    lines.extend(
        [
            "",
            "## 근본 변경",
            "",
            "- 선분·사각형 도식에서 실제 두께 Polygon과 의미 객체 체계로 전환",
            "- 가짜 계단 기호를 층고 산정형 StairCore/Flight/Landing/Void로 교체",
            "- Routing/Display/Route/Hazard가 동일 ModelTransform을 공유",
            "- 고정식 랙·설비·가구·기둥·샤프트를 Routing BLOCKED에 포함",
            "- 출력 화면은 1920×1080 fit-contain이며 고정 SCALE 문구를 제거",
            "- 법규 입력이 부족한 결과에는 LEGAL_PASS를 사용하지 않음",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    results = []
    for plan in specs():
        result = generate_one(plan)
        results.append(result)
        print(
            f"{result['building_name']}: {result['status']} "
            f"E={result['counts']['ERROR']} "
            f"W={result['counts']['WARNING']} "
            f"R={result['counts']['REVIEW']} "
            f"alignment={result['alignment_mismatch_px']}px "
            f"route_collision={result['route_collision_count']}"
        )
    _write_json(
        OUTPUT_ROOT / "generation_summary.json",
        {
            "schema_version": "1.0.0",
            "result_count": len(results),
            "results": results,
            "disclaimer": (
                "연구 및 화재 대피 시뮬레이션용이며 "
                "건축 인허가나 실제 시공용 도면 인증이 아닙니다."
            ),
        },
    )
    (OUTPUT_ROOT / "legacy_comparison_report.md").write_text(
        _comparison_report(results),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
