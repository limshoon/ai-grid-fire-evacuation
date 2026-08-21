"""Report Showcase Mode routes for capture-ready project screens."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from flask import Blueprint, abort, jsonify, render_template, send_file, url_for

from runtime_paths import DATA_ROOT, RESOURCE_ROOT


BASE_DIR = RESOURCE_ROOT
WEB_OUTPUT_DIR = DATA_ROOT / "web_output"
UPLOAD_DIR = DATA_ROOT / "uploads"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
JSON_EXTENSIONS = {".json"}
ASSET_EXTENSIONS = IMAGE_EXTENSIONS | JSON_EXTENSIONS

SEARCH_ROOTS = [
    BASE_DIR / "static",
    UPLOAD_DIR,
    BASE_DIR / "output",
    WEB_OUTPUT_DIR,
    BASE_DIR / "input",
    BASE_DIR / "results",
    BASE_DIR / "generated",
    BASE_DIR / "data",
    BASE_DIR,
]

report_bp = Blueprint("report", __name__, url_prefix="/report")


FEATURES: list[dict[str, Any]] = [
    {
        "id": "upload_analysis",
        "title": "Floorplan Upload & OpenCV Analysis",
        "description": "도면 이미지를 업로드하고 OpenCV 전처리 파이프라인으로 분석 결과를 생성합니다.",
        "input": "PNG/JPG floorplan image",
        "process": "grayscale -> thresholding -> morphology -> wall detection",
        "output": "Wall mask, walkable mask, skeleton, pixel graph summary",
        "media": [
            {"label": "Original Floorplan", "key": "original"},
            {
                "label": "OpenCV Preprocessing Pipeline",
                "diagram": "pipeline",
                "items": ["Grayscale", "Threshold", "Morphology", "Wall Detection"],
            },
            {"label": "Wall Mask", "key": "wall_mask"},
            {"label": "Walkable / Skeleton Overlay", "key": "overlay"},
        ],
        "summary": ["node_count", "edge_count", "key_node_count"],
    },
    {
        "id": "wall_walkable",
        "title": "Wall Mask & Walkable Area Extraction",
        "description": "Automatic separation of blocked and walkable areas from a floorplan image.",
        "input": "Detected or edited wall mask",
        "process": "Wall candidate filtering -> walkable inversion -> skeleton extraction",
        "output": "Blocked area, walkable area, and overlay image",
        "media": [
            {"label": "Before", "key": "original"},
            {"label": "Wall Mask", "key": "wall_mask"},
            {"label": "Walkable Mask", "key": "walkable_mask"},
            {"label": "Overlay", "key": "overlay"},
        ],
    },
    {
        "id": "pixel_wall_editor",
        "title": "Pixel Wall Editor Correction",
        "description": "자동 인식된 벽 마스크를 사용자가 직접 보정하고 재분석할 수 있습니다.",
        "input": "Auto-detected wall mask",
        "process": "Brush / Erase / Save Mask / Re-run Path",
        "output": "Corrected wall mask and regenerated graph outputs",
        "media": [
            {"label": "Auto-detected Wall Mask", "key": "wall_mask"},
            {"label": "Pixel Wall Editor UI", "diagram": "editor"},
            {"label": "Corrected Wall Mask", "key": "wall_mask"},
        ],
        "toolbar": ["Brush", "Erase", "Save Mask", "Re-run Path"],
    },
    {
        "id": "point_selection",
        "title": "Start, Exit & Fire Point Selection",
        "description": "출발점, 출입구, 화재지점을 선택하고 pixel 좌표를 grid 좌표로 변환합니다.",
        "input": "User-selected pixel points",
        "process": "Pixel coordinate -> nearest walkable grid cell -> route planning input",
        "output": "Start, exit, and fire point payloads",
        "media": [
            {"label": "Point Selection Overlay", "key": "overlay", "markers": True},
            {"label": "Pixel to Grid Conversion", "diagram": "coordinate"},
        ],
        "summary": ["start", "selected_exit", "fires"],
    },
    {
        "id": "risk_map",
        "title": "Fire Risk Map Generation",
        "description": "화재지점과 이벤트 입력을 기반으로 0~100 위험도 필드를 생성합니다.",
        "input": "Grid map, fire point, sensor/blockage events",
        "process": "Fire proximity + sensor risk + spread/blockage penalties",
        "output": "Risk map heat distribution and danger zones",
        "media": [
            {"label": "Grid Map", "diagram": "grid"},
            {"label": "Fire Source", "diagram": "fire"},
            {"label": "Risk Map", "key": "risk_map", "fallback_diagram": "risk"},
        ],
        "scale": True,
    },
    {
        "id": "risk_weighted_path",
        "title": "Risk-weighted Evacuation Pathfinding",
        "description": "DEADCAT 위험도 가중 A*로 안전성이 높은 대피 경로를 선택합니다.",
        "input": "Grid map, risk map, start point, exit candidates",
        "process": "Movement cost + heuristic + risk weight + danger penalty",
        "output": "Selected exit, safe path, safety metrics",
        "media": [
            {"label": "Final Safe Route", "key": "final_route", "fallback_diagram": "path"},
            {"label": "Risk Context", "key": "risk_map", "fallback_diagram": "risk"},
        ],
        "summary": [
            "selected_exit",
            "total_distance",
            "total_cost",
            "average_risk",
            "max_risk",
            "safety_grade",
        ],
    },
    {
        "id": "shortest_vs_safest",
        "title": "Shortest Path vs Safest Path Comparison",
        "description": "The shortest path is not always the safest path in a fire emergency.",
        "input": "Shortest baseline path and risk-weighted path",
        "process": "Run distance-only A* and DEADCAT risk-aware A*",
        "output": "Route comparison image and metric table",
        "media": [
            {
                "label": "Shortest vs Safest Comparison",
                "key": "route_comparison",
                "fallback_diagram": "comparison",
            }
        ],
        "comparison": True,
    },
    {
        "id": "guidance_data",
        "title": "Evacuation Guidance Data Generation",
        "description": "최종 경로를 LCD/LED/IoT 장치가 사용할 방향 안내 JSON으로 변환합니다.",
        "input": "Selected safe route path",
        "process": "Grid path -> direction sequence -> guidance.json",
        "output": "Direction steps and hardware-ready guidance payload",
        "media": [
            {"label": "Final Route", "key": "final_route", "fallback_diagram": "path"},
            {"label": "Guidance Arrow Sequence", "diagram": "guidance"},
        ],
        "json_preview": "guidance",
        "footer": "Ready for LCD / LED / IoT Guide Device",
    },
    {
        "id": "gpt_semantic",
        "title": "GPT API Semantic Floorplan Analysis",
        "description": "AI-assisted semantic interpretation improves floorplan understanding beyond pixel-level image processing.",
        "input": "Original floorplan image",
        "process": "Vision parsing -> wall/door/exit/stair/ignore region JSON",
        "output": "Semantic overlay and AI-detected structure JSON",
        "media": [
            {"label": "Original Floorplan", "key": "original"},
            {"label": "Semantic Overlay", "key": "semantic_overlay"},
        ],
        "json_preview": "semantic",
    },
    {
        "id": "dynamic_rerouting",
        "title": "Dynamic Re-routing for Emergency Changes",
        "description": "돌발 이벤트로 위험도가 바뀌면 기존 경로를 검증하고 대체 경로를 다시 계산합니다.",
        "input": "New fire, blocked corridor, or increased risk event",
        "process": "Event detected -> Risk map updated -> Previous path validation -> New path calculated",
        "output": "Scenario-based re-routing structure and updated route result when available",
        "media": [
            {"label": "Initial Safe Path", "key": "final_route", "fallback_diagram": "path"},
            {"label": "Emergency Event", "diagram": "event"},
            {"label": "Re-routed Safe Path", "key": "route_comparison", "fallback_diagram": "reroute"},
        ],
        "timeline": ["Event detected", "Risk map updated", "Path validation", "New path calculated"],
    },
]


ASSET_QUERIES: dict[str, dict[str, Any]] = {
    "original": {"keywords": ["original", "uploaded", "floorplan", "sample", "dangsan"], "extensions": IMAGE_EXTENSIONS},
    "wall_mask": {"keywords": ["wall_mask"], "extensions": IMAGE_EXTENSIONS},
    "walkable_mask": {"keywords": ["walkable_mask"], "extensions": IMAGE_EXTENSIONS},
    "skeleton": {"keywords": ["skeleton"], "extensions": IMAGE_EXTENSIONS},
    "overlay": {"keywords": ["walkable_skeleton_overlay", "overlay"], "extensions": IMAGE_EXTENSIONS},
    "wall_confidence": {"keywords": ["wall_confidence_overlay", "confidence"], "extensions": IMAGE_EXTENSIONS},
    "risk_map": {"keywords": ["risk_map"], "extensions": IMAGE_EXTENSIONS},
    "final_route": {"keywords": ["final_route"], "extensions": IMAGE_EXTENSIONS},
    "route_comparison": {"keywords": ["route_comparison", "comparison"], "extensions": IMAGE_EXTENSIONS},
    "semantic_overlay": {"keywords": ["semantic_overlay"], "extensions": IMAGE_EXTENSIONS},
    "route_result_json": {"keywords": ["route_result"], "extensions": JSON_EXTENSIONS},
    "guidance_json": {"keywords": ["guidance"], "extensions": JSON_EXTENSIONS},
    "semantic_json": {"keywords": ["semantic_result", "semantic_json", "gpt_result", "ai_result", "vision_result"], "extensions": JSON_EXTENSIONS},
    "graph_json": {"keywords": ["graph"], "extensions": JSON_EXTENSIONS},
}


def _existing_search_roots() -> list[Path]:
    return [root for root in SEARCH_ROOTS if root.exists()]


def _is_relative_to(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _iter_asset_files(extensions: set[str]) -> list[Path]:
    files: list[Path] = []
    for root in _existing_search_roots():
        if root == BASE_DIR:
            candidates = [path for path in root.iterdir() if path.is_file()]
        else:
            candidates = [path for path in root.rglob("*") if path.is_file()]
        for path in candidates:
            if path.suffix.lower() in extensions:
                files.append(path)
    return files


def _asset_key(path: Path) -> str:
    resolved = path.resolve()
    for prefix, root in (("runtime", DATA_ROOT), ("bundle", RESOURCE_ROOT)):
        try:
            relative = resolved.relative_to(root.resolve())
            return f"{prefix}/{relative.as_posix()}"
        except ValueError:
            continue
    raise ValueError(f"Asset is outside configured roots: {path}")


def _asset_path(asset_key: str) -> Path:
    prefix, separator, relative = asset_key.partition("/")
    if not separator or prefix not in {"runtime", "bundle"}:
        raise ValueError("Invalid report asset key.")
    root = DATA_ROOT if prefix == "runtime" else RESOURCE_ROOT
    requested = (root / relative).resolve()
    if not _is_relative_to(requested, root):
        raise ValueError("Asset path escapes its configured root.")
    return requested


def _asset_url(path: Path) -> str:
    return url_for("report.report_asset", asset_path=_asset_key(path))


def _asset_info(path: Path) -> dict[str, Any]:
    return {
        "name": path.name,
        "relative_path": _asset_key(path),
        "url": _asset_url(path),
        "mtime": path.stat().st_mtime,
        "kind": "json" if path.suffix.lower() in JSON_EXTENSIONS else "image",
    }


def _latest_analysis_job_dir() -> Path | None:
    if not WEB_OUTPUT_DIR.exists():
        return None
    job_dirs = [path for path in WEB_OUTPUT_DIR.iterdir() if path.is_dir()]
    if not job_dirs:
        return None
    job_dirs.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return job_dirs[0]


def _latest_original_upload_asset() -> dict[str, Any] | None:
    latest_job_dir = _latest_analysis_job_dir()
    if latest_job_dir is not None:
        settings_path = latest_job_dir / "analysis_settings.json"
        if settings_path.exists():
            try:
                settings = json.loads(settings_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                settings = {}
            input_name = settings.get("input_name")
            if isinstance(input_name, str):
                candidate = UPLOAD_DIR / latest_job_dir.name / input_name
                if candidate.exists() and candidate.suffix.lower() in IMAGE_EXTENSIONS:
                    return _asset_info(candidate)

        upload_dir = UPLOAD_DIR / latest_job_dir.name
        if upload_dir.exists():
            candidates = [
                path
                for path in upload_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ]
            if candidates:
                candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
                return _asset_info(candidates[0])

    if UPLOAD_DIR.exists():
        candidates = [
            path
            for path in UPLOAD_DIR.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if candidates:
            candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
            return _asset_info(candidates[0])
    return None


def find_report_asset(
    keywords: list[str],
    extensions: set[str] | None = None,
) -> dict[str, Any] | None:
    """Find the newest report asset whose filename contains any keyword."""
    allowed_extensions = extensions or ASSET_EXTENSIONS
    normalized_keywords = [keyword.lower() for keyword in keywords]
    matches: list[tuple[int, Path]] = []
    for path in _iter_asset_files(allowed_extensions):
        stem = path.stem.lower()
        name = path.name.lower()
        best_score: int | None = None
        for keyword in normalized_keywords:
            if stem == keyword:
                score = 0
            elif stem.startswith(keyword) or stem.endswith(keyword):
                score = 1
            elif keyword in name:
                score = 2
            else:
                continue
            best_score = score if best_score is None else min(best_score, score)
        if best_score is not None:
            matches.append((best_score, path))
    if not matches:
        return None
    matches.sort(key=lambda item: (item[0], -item[1].stat().st_mtime))
    return _asset_info(matches[0][1])


def collect_report_assets() -> dict[str, dict[str, Any] | None]:
    """Return a stable asset map for all report views and APIs."""
    assets: dict[str, dict[str, Any] | None] = {}
    for key, query in ASSET_QUERIES.items():
        assets[key] = find_report_asset(query["keywords"], query["extensions"])
    assets["original"] = _latest_original_upload_asset() or assets.get("original")
    return assets


def _read_json_asset(asset: dict[str, Any] | None) -> Any:
    if not asset:
        return None
    try:
        path = _asset_path(str(asset["relative_path"]))
    except ValueError:
        return None
    if not path.exists() or path.suffix.lower() not in JSON_EXTENSIONS:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _get_flexible(data: dict[str, Any], names: list[str], default: Any = None) -> Any:
    for name in names:
        if name in data:
            return data[name]
    lowered = {key.lower(): value for key, value in data.items()}
    for name in names:
        if name.lower() in lowered:
            return lowered[name.lower()]
    return default


def build_summary(assets: dict[str, dict[str, Any] | None]) -> dict[str, Any]:
    """Summarize route_result.json and guidance.json when available."""
    route_result = _read_json_asset(assets.get("route_result_json"))
    guidance = _read_json_asset(assets.get("guidance_json"))
    graph = _read_json_asset(assets.get("graph_json"))

    route_summary: dict[str, Any] | None = None
    if isinstance(route_result, dict):
        path = _get_flexible(route_result, ["path", "safe_path"], [])
        route_summary = {
            "selected_exit": _get_flexible(route_result, ["selected_exit", "selectedExit"]),
            "start": _get_flexible(route_result, ["start"]),
            "fires": _get_flexible(route_result, ["fires", "fire_points"], []),
            "total_distance": _get_flexible(route_result, ["total_distance", "totalDistance", "distance"]),
            "total_cost": _get_flexible(route_result, ["total_cost", "totalCost", "cost"]),
            "average_risk": _get_flexible(route_result, ["average_risk", "avg_risk", "averageRisk"]),
            "max_risk": _get_flexible(route_result, ["max_risk", "maximum_risk", "maximumRisk", "maxRisk"]),
            "safety_grade": _get_flexible(route_result, ["safety_grade", "safetyGrade", "grade"]),
            "path_length": len(path) if isinstance(path, list) else None,
            "dynamic_reroute": _get_flexible(route_result, ["dynamic_reroute", "dynamicReroute"], {}),
            "comparison": _get_flexible(route_result, ["comparison"], {}),
        }

    guidance_summary: dict[str, Any] | None = None
    if isinstance(guidance, list):
        directions = [
            str(step.get("direction", "UNKNOWN"))
            for step in guidance
            if isinstance(step, dict)
        ]
        guidance_summary = {
            "direction_count": len(guidance),
            "first_steps": guidance[:10],
            "directions": sorted(set(directions)),
        }
    elif isinstance(guidance, dict):
        steps = _get_flexible(guidance, ["steps", "guidance"], [])
        guidance_summary = {
            "direction_count": len(steps) if isinstance(steps, list) else 0,
            "first_steps": steps[:10] if isinstance(steps, list) else [],
            "directions": [],
        }

    graph_summary: dict[str, Any] | None = None
    if isinstance(graph, dict):
        pixel_graph = graph.get("pixel_graph", {})
        graph_summary = {
            "node_count": pixel_graph.get("node_count"),
            "edge_count": pixel_graph.get("edge_count"),
            "key_node_count": len(graph.get("nodes", [])),
        }

    return {
        "route": route_summary,
        "guidance": guidance_summary,
        "graph": graph_summary,
    }


def _json_preview(data: Any, fallback: str = "Run analysis to generate this result") -> str:
    if data is None:
        return fallback
    text = json.dumps(data, ensure_ascii=False, indent=2)
    lines = text.splitlines()
    if len(lines) > 20:
        lines = lines[:20] + ["  ..."]
    return "\n".join(lines)


def build_report_context(feature_id: str | None = None) -> dict[str, Any]:
    assets = collect_report_assets()
    summary = build_summary(assets)
    semantic = _read_json_asset(assets.get("semantic_json"))
    json_previews = {
        "route": _json_preview(summary.get("route")),
        "guidance": _json_preview(summary.get("guidance")),
        "semantic": _json_preview(semantic),
    }
    feature_map = {feature["id"]: feature for feature in FEATURES}
    return {
        "features": FEATURES,
        "feature_map": feature_map,
        "feature": feature_map.get(feature_id) if feature_id else None,
        "assets": assets,
        "summary": summary,
        "json_previews": json_previews,
        "kpis": [
            "Floorplan Analysis",
            "Grid Conversion",
            "Risk Map",
            "Safe Path",
            "JSON Guidance",
            "H/W Ready Output",
        ],
    }


@report_bp.get("")
@report_bp.get("/")
def dashboard():
    """Render the report showcase dashboard."""
    return render_template("report/dashboard.html", **build_report_context())


@report_bp.get("/cards")
def cards():
    """Render every capture-ready feature card."""
    return render_template("report/cards.html", **build_report_context())


@report_bp.get("/card/<feature_id>")
def card(feature_id: str):
    """Render one capture-ready feature card."""
    context = build_report_context(feature_id)
    if context["feature"] is None:
        abort(404)
    return render_template("report/card.html", **context)


@report_bp.get("/api/assets")
def api_assets():
    """Return currently generated report assets with missing items as null."""
    return jsonify(collect_report_assets())


@report_bp.get("/api/summary")
def api_summary():
    """Return route and guidance summaries when JSON outputs exist."""
    assets = collect_report_assets()
    return jsonify(build_summary(assets))


@report_bp.get("/assets/<path:asset_path>")
def report_asset(asset_path: str):
    """Serve report assets from safe project-local folders."""
    try:
        requested = _asset_path(asset_path)
    except ValueError:
        abort(404)
    if requested.suffix.lower() not in ASSET_EXTENSIONS:
        abort(404)
    if not requested.exists() or not requested.is_file():
        abort(404)
    if not any(_is_relative_to(requested, root) for root in _existing_search_roots()):
        abort(404)
    if ".." in Path(asset_path).parts or os.path.isabs(asset_path):
        abort(404)
    return send_file(requested)
