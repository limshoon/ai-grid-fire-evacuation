"""Flask web UI for the GRIDA floorplan engine MVP."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage.morphology import skeletonize
from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    render_template,
    request,
    send_from_directory,
)
from werkzeug.utils import secure_filename

from ai_semantic_helper import analyze_floorplan_semantics
from floorplan_engine import (
    create_semantic_region_mask,
    process_floorplan,
    process_floorplan_from_wall_mask,
    process_station_grid,
)
from image_io import read_image, write_image
from pathfinding.astar import AStarConfig, find_paths_to_exits
from pathfinding.grid_adapter import build_grid_from_wall_mask, load_wall_mask
from pathfinding.guidance import path_to_guidance
from pathfinding.risk_model import RiskParameters, compute_risk_map
from pathfinding.route_analyzer import choose_best_route, route_metrics_to_dict
from pathfinding.visualization import load_base_image, save_route_visualizations
from routes.report_routes import report_bp
from runtime_paths import (
    DATA_ROOT,
    FROZEN_BUNDLE,
    RESOURCE_ROOT,
    ensure_runtime_directories,
)


BASE_DIR = RESOURCE_ROOT
UPLOAD_DIR = DATA_ROOT / "uploads"
WEB_OUTPUT_DIR = DATA_ROOT / "web_output"
SAMPLE_DIR = RESOURCE_ROOT / "input"
SEMANTIC_OUTPUT_DIR = RESOURCE_ROOT / "output"
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
SAMPLE_FLOORPLANS = {
    "sample_floorplan.png": SAMPLE_DIR / "samples" / "sample_floorplan.png",
    "office.png": SAMPLE_DIR / "samples" / "office.png",
    "classrooms.png": SAMPLE_DIR / "samples" / "classrooms.png",
    "hospital.png": SAMPLE_DIR / "samples" / "hospital.png",
    "retail.png": SAMPLE_DIR / "samples" / "retail.png",
    "warehouse.png": SAMPLE_DIR / "samples" / "warehouse.png",
    "hotel.png": SAMPLE_DIR / "samples" / "hotel.png",
    "library.png": SAMPLE_DIR / "samples" / "library.png",
    "laboratory.png": SAMPLE_DIR / "samples" / "laboratory.png",
    "community_center.png": SAMPLE_DIR / "samples" / "community_center.png",
}
SAMPLE_LABELS = {
    "sample_floorplan.png": "기본 평면도",
    "office.png": "사무실",
    "classrooms.png": "교실",
    "hospital.png": "병원",
    "retail.png": "상가",
    "warehouse.png": "창고",
    "hotel.png": "호텔",
    "library.png": "도서관",
    "laboratory.png": "연구실",
    "community_center.png": "커뮤니티 센터",
}
EVACUATION_SAMPLE_LABELS = {
    "sample_floorplan": "Residential Unit Floor Plan",
    "office": "U-Shaped Office Floor Plan",
    "classrooms": "H-Shaped School Floor Plan",
    "hospital": "T-Shaped Medical Floor Plan",
    "retail": "Retail Mall Floor Plan",
    "warehouse": "Distribution Warehouse Plan",
    "hotel": "L-Shaped Hotel Floor Plan",
    "library": "U-Shaped Public Library Plan",
    "laboratory": "T-Shaped Research Lab Plan",
    "community_center": "Community Arts Center Plan",
}
SAMPLE_PRESENTATIONS = {}
for _sample_name in SAMPLE_FLOORPLANS:
    _semantic_display = (
        SEMANTIC_OUTPUT_DIR
        / Path(_sample_name).stem
        / "display"
        / "display_floorplan.png"
    )
    SAMPLE_PRESENTATIONS[_sample_name] = (
        _semantic_display
        if _semantic_display.exists()
        else SAMPLE_DIR / "presentations" / _sample_name
    )
SAMPLE_ROUTING_METADATA_DIR = SAMPLE_DIR / "routing_metadata"

app = Flask(
    __name__,
    template_folder=str(RESOURCE_ROOT / "templates"),
    static_folder=str(RESOURCE_ROOT / "static"),
    static_url_path="/static",
)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
app.register_blueprint(report_bp)


@app.context_processor
def inject_sample_floorplans() -> dict[str, Any]:
    """Expose the safe sample list to every index render path."""
    return {
        "sample_floorplans": [
            {"name": name, "label": SAMPLE_LABELS[name]}
            for name in SAMPLE_FLOORPLANS
        ],
        "offline_bundle": FROZEN_BUNDLE,
    }


@app.get("/healthz")
def healthz():
    """Health endpoint used by the Windows launcher and offline smoke tests."""
    return jsonify(
        {
            "status": "ok",
            "offline_ready": True,
            "frozen_bundle": FROZEN_BUNDLE,
            "sample_count": len(SAMPLE_FLOORPLANS),
        }
    )


def _is_allowed_image(filename: str) -> bool:
    """Return whether the uploaded filename has a supported image extension."""
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def _relative_output_url(job_id: str, filename: str) -> str:
    """Build a browser URL for a generated output file."""
    return f"/results/{job_id}/{filename}"


def _versioned_output_url(job_id: str, filename: str, version: str) -> str:
    """Build a browser URL that bypasses cached generated output."""
    return f"{_relative_output_url(job_id, filename)}?v={version}"


def _load_graph_summary(graph_json_path: Path) -> dict[str, Any]:
    """Load graph JSON output for display in the web UI."""
    if not graph_json_path.exists():
        return {"nodes": [], "pixel_graph": {"node_count": 0, "edge_count": 0}}
    return json.loads(graph_json_path.read_text(encoding="utf-8"))


def _routing_metadata_for_client(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    """Return browser-ready default exit points from stored routing metadata."""
    exits: list[dict[str, Any]] = []
    for index, item in enumerate(metadata.get("exits", []), start=1):
        point = item.get("point")
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        exits.append(
            {
                "id": str(item.get("id", f"DEFAULT_EXIT_{index:02d}")),
                "label": str(item.get("label", f"기본 출구 {index}")),
                "exit_type": str(item.get("exit_type", "exit")),
                "x": int(round(float(point[0]))),
                "y": int(round(float(point[1]))),
                "is_default": True,
            }
        )
    return exits


def _load_job_routing_metadata(output_job_dir: Path) -> dict[str, Any]:
    """Load persisted default-exit metadata for one analysis job."""
    path = output_job_dir / "routing_metadata.json"
    if not path.exists():
        return {"exits": []}
    return json.loads(path.read_text(encoding="utf-8"))


def _semantic_sample_routing_metadata(sample_name: str) -> dict[str, Any] | None:
    """Load browser-compatible exits from the generated semantic package."""
    metadata_path = (
        SEMANTIC_OUTPUT_DIR
        / Path(sample_name).stem
        / "routing"
        / "routing_metadata.json"
    )
    if not metadata_path.exists():
        return None
    source = json.loads(metadata_path.read_text(encoding="utf-8"))
    canvas_size = source.get("canvas_size", [1920, 1080])
    exits = []
    for index, item in enumerate(source.get("exit_nodes", []), start=1):
        point = item.get("pixel")
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        exits.append(
            {
                "id": str(item.get("id", f"DEFAULT_EXIT_{index:02d}")),
                "label": str(item.get("label", f"기본 출구 {index}")),
                "exit_type": str(item.get("exit_type", "exit")),
                "point": [
                    int(round(float(point[0]))),
                    int(round(float(point[1]))),
                ],
                "model_mm": item.get("model_mm"),
                "is_default": bool(item.get("is_default", True)),
                "available": bool(item.get("available", True)),
            }
        )
    return {
        "drawing": sample_name,
        "canvas_width": int(canvas_size[0]),
        "canvas_height": int(canvas_size[1]),
        "coordinate_space": "shared_model_pixel",
        "model_to_pixel_matrix": source.get("model_to_pixel_matrix"),
        "pixel_to_model_matrix": source.get("pixel_to_model_matrix"),
        "source": "semantic_building_model",
        "exits": exits,
    }


def _apply_semantic_sample_layers(
    output_job_dir: Path,
    sample_name: str,
) -> bool:
    """Replace CV-derived sample masks with authoritative semantic layers."""
    sample_root = SEMANTIC_OUTPUT_DIR / Path(sample_name).stem
    routing_path = sample_root / "routing" / "routing_mask.png"
    display_path = sample_root / "display" / "display_floorplan.png"
    if not routing_path.exists() or not display_path.exists():
        return False
    routing_mask = read_image(routing_path, cv2.IMREAD_GRAYSCALE)
    if routing_mask is None:
        raise ValueError(f"Failed to read semantic routing mask: {routing_path}")
    wall_mask = cv2.bitwise_not(routing_mask)
    if not write_image(output_job_dir / "wall_mask.png", wall_mask):
        raise IOError("Failed to save semantic wall mask.")
    if not write_image(output_job_dir / "walkable_mask.png", routing_mask):
        raise IOError("Failed to save semantic walkable mask.")
    shutil.copy2(display_path, output_job_dir / "presentation_floorplan.png")
    shutil.copy2(
        sample_root / "routing" / "mask_debug.png",
        output_job_dir / "semantic_routing_debug.png",
    )
    return True


def _semantic_routing_metadata(
    semantic_result: dict[str, Any],
    presentation_path: Path,
) -> dict[str, Any]:
    """Convert AI-recognized exterior exits and stairs into canvas coordinates."""
    presentation = read_image(presentation_path, cv2.IMREAD_COLOR)
    if presentation is None:
        raise ValueError(f"Failed to read presentation image: {presentation_path}")
    canvas_height, canvas_width = presentation.shape[:2]
    source_width = max(1, int(semantic_result.get("image_width", canvas_width)))
    source_height = max(1, int(semantic_result.get("image_height", canvas_height)))
    exits: list[dict[str, Any]] = []

    def append_regions(region_key: str, exit_type: str, label_prefix: str) -> None:
        for item in semantic_result.get(region_key, []):
            if float(item.get("confidence", 0.0)) < 0.5:
                continue
            bbox = item.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
                continue
            center = (
                int(round((float(bbox[0]) + float(bbox[2])) / 2.0)),
                int(round((float(bbox[1]) + float(bbox[3])) / 2.0)),
            )
            canvas_point = _scale_pixel_point(
                center,
                (source_width, source_height),
                (canvas_width, canvas_height),
            )
            if any(
                (canvas_point[0] - int(existing["point"][0])) ** 2
                + (canvas_point[1] - int(existing["point"][1])) ** 2
                < 40**2
                for existing in exits
            ):
                continue
            index = 1 + sum(
                existing["exit_type"] == exit_type for existing in exits
            )
            exits.append(
                {
                    "id": f"{exit_type.upper()}_{index:02d}",
                    "label": str(item.get("label") or f"{label_prefix} {index}"),
                    "exit_type": exit_type,
                    "point": [canvas_point[0], canvas_point[1]],
                    "is_default": True,
                    "confidence": float(item.get("confidence", 0.0)),
                }
            )

    append_regions("exits", "exterior", "외부 출입구")
    append_regions("stairs", "stair", "피난계단")
    return {
        "drawing": presentation_path.name,
        "canvas_width": canvas_width,
        "canvas_height": canvas_height,
        "coordinate_space": "presentation_pixel",
        "source": "semantic_recognition",
        "exits": exits,
    }


def _save_job_routing_metadata(
    output_job_dir: Path,
    sample_name: str,
    semantic_result: dict[str, Any] | None,
    presentation_path: Path,
) -> dict[str, Any]:
    """Persist authoritative sample exits or recognized upload exits for routing."""
    semantic_sample_metadata = (
        _semantic_sample_routing_metadata(sample_name)
        if sample_name in SAMPLE_FLOORPLANS
        else None
    )
    sample_metadata_path = SAMPLE_ROUTING_METADATA_DIR / (
        f"{Path(sample_name).stem}.json"
    )
    if semantic_sample_metadata is not None:
        metadata = semantic_sample_metadata
    elif sample_name in SAMPLE_FLOORPLANS and sample_metadata_path.exists():
        metadata = json.loads(sample_metadata_path.read_text(encoding="utf-8"))
        metadata["source"] = "shared_floorplan_model"
    elif semantic_result is not None:
        metadata = _semantic_routing_metadata(semantic_result, presentation_path)
    else:
        presentation = read_image(presentation_path, cv2.IMREAD_COLOR)
        if presentation is None:
            raise ValueError(f"Failed to read presentation image: {presentation_path}")
        height, width = presentation.shape[:2]
        metadata = {
            "drawing": presentation_path.name,
            "canvas_width": width,
            "canvas_height": height,
            "coordinate_space": "presentation_pixel",
            "source": "manual_required",
            "exits": [],
        }

    if not metadata.get("pixel_to_model_matrix"):
        canvas_width = max(1, int(metadata.get("canvas_width", 1)))
        canvas_height = max(1, int(metadata.get("canvas_height", 1)))
        millimeters_per_pixel = 20.0
        pixels_per_millimeter = 1.0 / millimeters_per_pixel
        metadata.update(
            {
                "coordinate_space": "shared_model_pixel",
                "model_bounds_mm": [
                    0.0,
                    0.0,
                    round(canvas_width * millimeters_per_pixel, 3),
                    round(canvas_height * millimeters_per_pixel, 3),
                ],
                "scale_px_per_mm": pixels_per_millimeter,
                "model_to_pixel_matrix": [
                    [pixels_per_millimeter, 0.0, 0.0],
                    [0.0, pixels_per_millimeter, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                "pixel_to_model_matrix": [
                    [millimeters_per_pixel, 0.0, 0.0],
                    [0.0, millimeters_per_pixel, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                "estimated_scale": True,
            }
        )

    (output_job_dir / "routing_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metadata


def _build_saved_result(job_id: str) -> dict[str, Any]:
    """Build a result payload for a previously generated analysis job."""
    output_job_dir = WEB_OUTPUT_DIR / job_id
    if not output_job_dir.exists():
        raise FileNotFoundError("Analysis job was not found.")

    settings_path = output_job_dir / "analysis_settings.json"
    settings: dict[str, Any] = {}
    if settings_path.exists():
        settings = json.loads(settings_path.read_text(encoding="utf-8"))

    graph_data = _load_graph_summary(output_job_dir / "graph.json")
    pixel_graph = graph_data.get("pixel_graph", {})
    nodes = graph_data.get("nodes", [])
    result: dict[str, Any] = {
        "job_id": job_id,
        "input_name": settings.get("input_name", f"{job_id} analysis"),
        "sample_id": Path(str(settings.get("sample_name", ""))).stem,
        "node_count": int(pixel_graph.get("node_count", 0)),
        "edge_count": int(pixel_graph.get("edge_count", 0)),
        "key_node_count": len(nodes),
        "images": {
            "wall_mask": _relative_output_url(job_id, "wall_mask.png"),
            "walkable_mask": _relative_output_url(job_id, "walkable_mask.png"),
            "skeleton": _relative_output_url(job_id, "skeleton.png"),
            "overlay": _relative_output_url(
                job_id,
                (
                    "presentation_floorplan.png"
                    if (output_job_dir / "presentation_floorplan.png").exists()
                    else "walkable_skeleton_overlay.png"
                ),
            ),
            "analysis_overlay": _relative_output_url(
                job_id, "walkable_skeleton_overlay.png"
            ),
            "wall_confidence_map": _relative_output_url(
                job_id,
                "wall_confidence_map.png",
            ),
            "wall_confidence_overlay": _relative_output_url(
                job_id,
                "wall_confidence_overlay.png",
            ),
        },
        "graph_json_url": _relative_output_url(job_id, "graph.json"),
        "wall_confidence_json_url": _relative_output_url(
            job_id,
            "wall_confidence.json",
        ),
        "semantic_json_url": (
            _relative_output_url(job_id, "semantic_result.json")
            if (output_job_dir / "semantic_result.json").exists()
            else None
        ),
        "use_ai_semantics": (output_job_dir / "semantic_result.json").exists(),
        "use_station_grid": (output_job_dir / "station_grid.json").exists(),
        "nodes": nodes[:80],
        "default_exits": _routing_metadata_for_client(
            _load_job_routing_metadata(output_job_dir)
        ),
        "saved_route_url": (
            _relative_output_url(job_id, "route_result.json")
            if (output_job_dir / "route_result.json").exists()
            else ""
        ),
        "saved_guidance_url": (
            _relative_output_url(job_id, "guidance.json")
            if (output_job_dir / "guidance.json").exists()
            else ""
        ),
    }

    if (output_job_dir / "semantic_overlay.png").exists():
        result["images"]["semantic_overlay"] = _relative_output_url(
            job_id,
            "semantic_overlay.png",
        )

    station_grid_path = output_job_dir / "station_grid.json"
    if station_grid_path.exists():
        station_grid_data = json.loads(station_grid_path.read_text(encoding="utf-8"))
        result["station_grid"] = {
            "grid": station_grid_data["grid"],
            "graph": station_grid_data["graph_4_neighbor"],
            "mesh": station_grid_data["mesh"],
            "components": station_grid_data["components"],
            "images": {
                "overlay": _relative_output_url(job_id, "station_grid_overlay.png"),
                "map": _relative_output_url(job_id, "station_grid_map.png"),
            },
            "json_url": _relative_output_url(job_id, "station_grid.json"),
        }

    return result


def _decode_mask_data_url(mask_data_url: str) -> np.ndarray:
    """Decode a browser-sent PNG data URL into a boolean wall mask."""
    if "," not in mask_data_url:
        raise ValueError("Invalid wall mask payload.")

    encoded_mask = mask_data_url.split(",", 1)[1]
    image_bytes = base64.b64decode(encoded_mask, validate=True)
    encoded_array = np.frombuffer(image_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(encoded_array, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError("Failed to decode edited wall mask image.")

    if decoded.ndim == 3 and decoded.shape[2] == 4:
        gray = cv2.cvtColor(decoded, cv2.COLOR_BGRA2GRAY)
    elif decoded.ndim == 3:
        gray = cv2.cvtColor(decoded, cv2.COLOR_BGR2GRAY)
    else:
        gray = decoded

    return gray > 127


def _find_job_input_path(job_id: str, settings: dict[str, Any]) -> Path:
    """Find the original uploaded image for a saved analysis job."""
    upload_job_dir = UPLOAD_DIR / job_id
    input_name = settings.get("input_name")
    if isinstance(input_name, str) and input_name:
        input_path = upload_job_dir / secure_filename(input_name)
        if input_path.exists():
            return input_path

    if upload_job_dir.exists():
        for candidate in upload_job_dir.iterdir():
            if candidate.is_file() and _is_allowed_image(candidate.name):
                return candidate

    raise FileNotFoundError("Original uploaded image was not found.")


def _find_presentation_path(output_job_dir: Path, fallback: Path) -> Path:
    """Return the user-facing drawing paired with an analysis image."""
    presentation_path = output_job_dir / "presentation_floorplan.png"
    return presentation_path if presentation_path.exists() else fallback


def _parse_pixel_point(value: Any, label: str) -> tuple[int, int]:
    """Parse a browser-sent point object into an integer pixel tuple."""
    if not isinstance(value, dict):
        raise ValueError(f"{label} 좌표가 올바르지 않습니다.")
    if "x" not in value or "y" not in value:
        raise ValueError(f"{label} 좌표가 올바르지 않습니다.")
    return int(round(float(value["x"]))), int(round(float(value["y"])))


def _parse_pixel_points(values: Any, label: str) -> list[tuple[int, int]]:
    """Parse a browser-sent point list."""
    if values is None:
        return []
    if not isinstance(values, list):
        raise ValueError(f"{label} 좌표 목록이 올바르지 않습니다.")
    return [_parse_pixel_point(value, label) for value in values]


def _parse_sensor_events(values: Any) -> list[dict[str, Any]]:
    """Parse browser-sent sensor events into pixel-space payloads."""
    if values is None:
        return []
    if not isinstance(values, list):
        raise ValueError("센서 이벤트 목록이 올바르지 않습니다.")

    events: list[dict[str, Any]] = []
    for value in values:
        if not isinstance(value, dict):
            raise ValueError("센서 이벤트가 올바르지 않습니다.")
        point = _parse_pixel_point(value, "센서")
        event: dict[str, Any] = {
            "point": point,
            "severity": float(value.get("severity", 75.0)),
            "radius": float(value.get("radius", 6.0)),
        }
        for key in ("temperature", "smoke", "co", "light_loss"):
            if key in value:
                event[key] = float(value[key])
        events.append(event)
    return events


def _scale_pixel_point(
    point: tuple[int, int],
    source_size: tuple[int, int],
    target_size: tuple[int, int],
) -> tuple[int, int]:
    """Scale one point between coordinate-aligned image layers."""
    source_width, source_height = source_size
    target_width, target_height = target_size
    if min(source_width, source_height, target_width, target_height) <= 0:
        raise ValueError("Image coordinate dimensions must be positive.")
    x = int(round(point[0] * target_width / source_width))
    y = int(round(point[1] * target_height / source_height))
    return (
        min(max(x, 0), target_width - 1),
        min(max(y, 0), target_height - 1),
    )


def _load_semantic_result(output_job_dir: Path) -> dict[str, Any] | None:
    """Load optional semantic analysis output for grid correction."""
    semantic_path = output_job_dir / "semantic_result.json"
    if not semantic_path.exists():
        return None
    return json.loads(semantic_path.read_text(encoding="utf-8"))


def _point_payload(
    adapter,
    point: tuple[int, int],
    canvas_size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Serialize one grid point with its matching pixel center."""
    pixel = adapter.grid_to_pixel(point[0], point[1])
    result = {
        "grid": [int(point[0]), int(point[1])],
        "pixel": [int(pixel[0]), int(pixel[1])],
    }
    if canvas_size is not None:
        canvas_pixel = _scale_pixel_point(
            pixel,
            (adapter.image_width, adapter.image_height),
            canvas_size,
        )
        result["canvas_pixel"] = [int(canvas_pixel[0]), int(canvas_pixel[1])]
    return result


def _path_pixels(adapter, path: list[tuple[int, int]]) -> list[list[int]]:
    """Convert a grid path into pixel-center points."""
    return [list(adapter.grid_to_pixel(row, col)) for row, col in path]


def _analysis_pixels_to_model_mm(
    points: list[tuple[int, int]],
    analysis_size: tuple[int, int],
    routing_metadata: dict[str, Any],
) -> list[list[float]]:
    """Map analysis pixels through the stored shared inverse model transform."""
    matrix = routing_metadata.get("pixel_to_model_matrix")
    if (
        not isinstance(matrix, list)
        or len(matrix) < 2
        or not all(isinstance(row, list) and len(row) >= 3 for row in matrix[:2])
    ):
        return []
    metadata_size = (
        max(1, int(routing_metadata.get("canvas_width", analysis_size[0]))),
        max(1, int(routing_metadata.get("canvas_height", analysis_size[1]))),
    )
    model_points = []
    for point in points:
        px, py = _scale_pixel_point(point, analysis_size, metadata_size)
        model_points.append(
            [
                round(float(matrix[0][0]) * px + float(matrix[0][1]) * py + float(matrix[0][2]), 3),
                round(float(matrix[1][0]) * px + float(matrix[1][1]) * py + float(matrix[1][2]), 3),
            ]
        )
    return model_points


def _save_analysis_settings(
    output_job_dir: Path,
    input_name: str,
    max_size: int,
    remove_outside: bool,
    sample_name: str = "",
) -> None:
    """Persist settings needed to regenerate outputs after wall-mask edits."""
    settings = {
        "input_name": input_name,
        "max_size": max_size,
        "remove_outside": remove_outside,
        "sample_name": sample_name,
    }
    (output_job_dir / "analysis_settings.json").write_text(
        json.dumps(settings, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


@app.get("/")
def index() -> str:
    """Render the upload page."""
    return render_template("index.html", result=None, error=None)


@app.get("/job/<job_id>")
def view_job(job_id: str) -> str:
    """Render a previously generated analysis result."""
    if not job_id.isalnum():
        abort(404)
    try:
        result = _build_saved_result(job_id)
    except FileNotFoundError:
        abort(404)
    return render_template("index.html", result=result, error=None)


@app.post("/analyze")
def analyze() -> str:
    """Receive an uploaded floorplan image, run analysis, and render results."""
    uploaded_file = request.files.get("image")
    sample_name = request.form.get("sample_image", "").strip()
    sample_path = SAMPLE_FLOORPLANS.get(sample_name)
    has_upload = uploaded_file is not None and uploaded_file.filename != ""
    if not has_upload and sample_path is None:
        return render_template("index.html", result=None, error="분석할 평면도 이미지를 선택해주세요.")

    if has_upload and not _is_allowed_image(uploaded_file.filename):
        return render_template(
            "index.html",
            result=None,
            error="PNG, JPG, JPEG 파일만 업로드할 수 있습니다.",
        )

    job_id = uuid.uuid4().hex[:12]
    upload_job_dir = UPLOAD_DIR / job_id
    output_job_dir = WEB_OUTPUT_DIR / job_id
    upload_job_dir.mkdir(parents=True, exist_ok=True)
    output_job_dir.mkdir(parents=True, exist_ok=True)

    safe_name = secure_filename(uploaded_file.filename) if has_upload else sample_name
    input_path = upload_job_dir / safe_name
    if has_upload:
        uploaded_file.save(input_path)
        presentation_source = input_path
    else:
        shutil.copy2(sample_path, input_path)
        presentation_source = SAMPLE_PRESENTATIONS[sample_name]

    try:
        max_size = int(request.form.get("max_size", "1200"))
        min_wall_length_raw = request.form.get("min_wall_length", "").strip()
        min_wall_length = int(min_wall_length_raw) if min_wall_length_raw else None
        min_wall_thickness = float(request.form.get("min_wall_thickness", "1.8"))
        remove_outside = request.form.get("keep_outside", "on") != "on"
        use_structure_filter = request.form.get("disable_structure_filter") != "on"
        remove_door_symbols = request.form.get("remove_door_symbols", "on") == "on"
        use_ai_semantics = request.form.get("use_ai_semantics") == "on"
        use_station_grid = request.form.get("use_station_grid") == "on"
        grid_cell_size = int(request.form.get("grid_cell_size", "24"))
        grid_min_component_cells = int(
            request.form.get("grid_min_component_cells", "10")
        )
        grid_clearance_px = int(request.form.get("grid_clearance_px", "2"))
        grid_separator_bridge_px = int(
            request.form.get("grid_separator_bridge_px", "8")
        )
        ai_model = request.form.get("ai_model", "gpt-5.5").strip() or "gpt-5.5"
        semantic_result = None

        if use_ai_semantics:
            semantic_result = analyze_floorplan_semantics(
                input_path,
                model=ai_model,
                max_size=max_size,
            )

        process_result = process_floorplan(
            image_path=input_path,
            output_dir=output_job_dir,
            remove_outside=remove_outside,
            max_size=max_size,
            min_wall_length=min_wall_length,
            min_wall_thickness=min_wall_thickness,
            use_structure_filter=use_structure_filter,
            remove_door_symbols=remove_door_symbols,
            semantic_result=semantic_result,
        )
        shutil.copy2(presentation_source, output_job_dir / "presentation_floorplan.png")
        if sample_name in SAMPLE_FLOORPLANS:
            _apply_semantic_sample_layers(output_job_dir, sample_name)
        routing_metadata = _save_job_routing_metadata(
            output_job_dir=output_job_dir,
            sample_name=sample_name,
            semantic_result=semantic_result,
            presentation_path=output_job_dir / "presentation_floorplan.png",
        )
        station_grid_result = None
        if use_station_grid:
            station_grid_result = process_station_grid(
                image_path=input_path,
                output_dir=output_job_dir,
                max_size=max_size,
                cell_size=grid_cell_size,
                min_component_cells=grid_min_component_cells,
                clearance_px=grid_clearance_px,
                separator_bridge_px=grid_separator_bridge_px,
            )

        _save_analysis_settings(
            output_job_dir=output_job_dir,
            input_name=safe_name,
            max_size=max_size,
            remove_outside=remove_outside,
            sample_name=sample_name,
        )
    except Exception as exc:
        return render_template(
            "index.html",
            result=None,
            error=f"평면도 분석 중 오류가 발생했습니다: {exc}",
        )

    graph_data = _load_graph_summary(output_job_dir / "graph.json")
    result = {
        "job_id": job_id,
        "input_name": safe_name,
        "sample_id": Path(sample_name).stem,
        "node_count": process_result["node_count"],
        "edge_count": process_result["edge_count"],
        "key_node_count": process_result["key_node_count"],
        "images": {
            "wall_mask": _relative_output_url(job_id, "wall_mask.png"),
            "walkable_mask": _relative_output_url(job_id, "walkable_mask.png"),
            "skeleton": _relative_output_url(job_id, "skeleton.png"),
            "overlay": _relative_output_url(job_id, "presentation_floorplan.png"),
            "analysis_overlay": _relative_output_url(
                job_id, "walkable_skeleton_overlay.png"
            ),
            "wall_confidence_map": _relative_output_url(
                job_id,
                "wall_confidence_map.png",
            ),
            "wall_confidence_overlay": _relative_output_url(
                job_id,
                "wall_confidence_overlay.png",
            ),
        },
        "graph_json_url": _relative_output_url(job_id, "graph.json"),
        "wall_confidence_json_url": _relative_output_url(
            job_id,
            "wall_confidence.json",
        ),
        "semantic_json_url": (
            _relative_output_url(job_id, "semantic_result.json")
            if process_result.get("semantic_json")
            else None
        ),
        "use_ai_semantics": use_ai_semantics,
        "use_station_grid": use_station_grid,
        "nodes": graph_data.get("nodes", [])[:80],
        "default_exits": _routing_metadata_for_client(routing_metadata),
    }

    if station_grid_result is not None:
        result["station_grid"] = {
            "grid": station_grid_result["grid"],
            "graph": station_grid_result["graph_4_neighbor"],
            "mesh": station_grid_result["mesh"],
            "components": station_grid_result["components"],
            "images": {
                "overlay": _relative_output_url(job_id, "station_grid_overlay.png"),
                "map": _relative_output_url(job_id, "station_grid_map.png"),
            },
            "json_url": _relative_output_url(job_id, "station_grid.json"),
        }

    if process_result.get("semantic_overlay"):
        result["images"]["semantic_overlay"] = _relative_output_url(
            job_id, "semantic_overlay.png"
        )

    return render_template("index.html", result=result, error=None)


@app.get("/sample-floorplans/<sample_name>")
def sample_floorplan(sample_name: str):
    """Serve the presentation layer while keeping analysis layers private."""
    if sample_name not in SAMPLE_FLOORPLANS:
        abort(404)
    sample_path = SAMPLE_PRESENTATIONS[sample_name]
    return send_from_directory(sample_path.parent, sample_path.name)


def _evacuation_sample_ids() -> set[str]:
    return {Path(name).stem for name in SAMPLE_FLOORPLANS}


def _load_semantic_output_json(
    sample_id: str,
    relative_path: str,
) -> dict[str, Any]:
    if sample_id not in _evacuation_sample_ids():
        raise FileNotFoundError(sample_id)
    path = SEMANTIC_OUTPUT_DIR / sample_id / relative_path
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _wall_polygon_from_line(
    start: tuple[float, float],
    end: tuple[float, float],
    thickness_mm: float,
) -> list[list[float]]:
    """Return a rectangular wall footprint around one centerline."""
    dx = float(end[0]) - float(start[0])
    dy = float(end[1]) - float(start[1])
    length = float(np.hypot(dx, dy))
    if length <= 0:
        return []
    half = max(60.0, float(thickness_mm) / 2.0)
    offset_x = -dy / length * half
    offset_y = dx / length * half
    return [
        [round(start[0] + offset_x, 3), round(start[1] + offset_y, 3)],
        [round(end[0] + offset_x, 3), round(end[1] + offset_y, 3)],
        [round(end[0] - offset_x, 3), round(end[1] - offset_y, 3)],
        [round(start[0] - offset_x, 3), round(start[1] - offset_y, 3)],
    ]


def _build_uploaded_job_model(
    job_id: str,
    output_job_dir: Path,
    settings: dict[str, Any],
    routing: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Extrude CV-recognized wall centerlines into a job-scoped 3D model."""
    wall_mask = load_wall_mask(output_job_dir / "wall_mask.png")
    height, width = wall_mask.shape[:2]
    metadata_width = max(1, int(routing.get("canvas_width", width)))
    metadata_height = max(1, int(routing.get("canvas_height", height)))
    matrix = routing.get("pixel_to_model_matrix") or [
        [20.0, 0.0, 0.0],
        [0.0, 20.0, 0.0],
        [0.0, 0.0, 1.0],
    ]

    def to_model(x: float, y: float) -> tuple[float, float]:
        metadata_x = x * metadata_width / max(1, width)
        metadata_y = y * metadata_height / max(1, height)
        return (
            float(matrix[0][0]) * metadata_x
            + float(matrix[0][1]) * metadata_y
            + float(matrix[0][2]),
            float(matrix[1][0]) * metadata_x
            + float(matrix[1][1]) * metadata_y
            + float(matrix[1][2]),
        )

    skeleton = skeletonize(wall_mask.astype(bool))
    skeleton_image = (skeleton.astype(np.uint8) * 255)
    minimum_dimension = max(1, min(width, height))
    lines = cv2.HoughLinesP(
        skeleton_image,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(18, minimum_dimension // 55),
        minLineLength=max(12, minimum_dimension // 42),
        maxLineGap=max(3, minimum_dimension // 180),
    )
    raw_segments: list[tuple[int, int, int, int]] = []
    if lines is not None:
        raw_segments = [
            tuple(int(value) for value in line)
            for line in np.asarray(lines).reshape(-1, 4)
        ]
    raw_segments.sort(
        key=lambda line: -float(
            np.hypot(line[2] - line[0], line[3] - line[1])
        )
    )

    accepted: list[tuple[int, int, int, int]] = []
    signatures: set[tuple[int, int, int, int]] = set()
    for x1, y1, x2, y2 in raw_segments:
        if (x2, y2) < (x1, y1):
            x1, y1, x2, y2 = x2, y2, x1, y1
        signature = (
            round(x1 / 5),
            round(y1 / 5),
            round(x2 / 5),
            round(y2 / 5),
        )
        if signature in signatures:
            continue
        signatures.add(signature)
        accepted.append((x1, y1, x2, y2))
        if len(accepted) >= 420:
            break

    if not accepted:
        contours, _ = cv2.findContours(
            (wall_mask.astype(np.uint8) * 255),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        for contour in contours[:120]:
            x, y, contour_width, contour_height = cv2.boundingRect(contour)
            if contour_width >= contour_height:
                accepted.append((x, y + contour_height // 2, x + contour_width, y + contour_height // 2))
            else:
                accepted.append((x + contour_width // 2, y, x + contour_width // 2, y + contour_height))

    wall_objects: list[dict[str, Any]] = []
    scale_mm_per_px = (
        abs(float(matrix[0][0])) * metadata_width / max(1, width)
        or 20.0
    )
    thickness_mm = max(140.0, min(260.0, scale_mm_per_px * 8.0))
    for index, (x1, y1, x2, y2) in enumerate(accepted, start=1):
        start_model = to_model(x1, y1)
        end_model = to_model(x2, y2)
        wall_objects.append(
            {
                "id": f"UPLOAD_WALL_{index:04d}",
                "object_type": "InteriorWall",
                "geometry_mm": {
                    "centerline": [
                        [round(start_model[0], 3), round(start_model[1], 3)],
                        [round(end_model[0], 3), round(end_model[1], 3)],
                    ],
                    "polygon": _wall_polygon_from_line(
                        start_model,
                        end_model,
                        thickness_mm,
                    ),
                    "thickness_mm": thickness_mm,
                },
                "parent_id": None,
                "attributes": {
                    "source": "cv_wall_mask",
                    "estimated_geometry": True,
                },
            }
        )

    wall_pixels = np.argwhere(wall_mask)
    if wall_pixels.size:
        min_y, min_x = wall_pixels.min(axis=0)
        max_y, max_x = wall_pixels.max(axis=0)
        padding = max(8, minimum_dimension // 80)
        min_x = max(0, int(min_x) - padding)
        min_y = max(0, int(min_y) - padding)
        max_x = min(width - 1, int(max_x) + padding)
        max_y = min(height - 1, int(max_y) + padding)
    else:
        min_x, min_y, max_x, max_y = 0, 0, width - 1, height - 1
    footprint = [
        list(to_model(min_x, min_y)),
        list(to_model(max_x, min_y)),
        list(to_model(max_x, max_y)),
        list(to_model(min_x, max_y)),
    ]
    model_bounds = routing.get("model_bounds_mm") or [
        0.0,
        0.0,
        round(width * scale_mm_per_px, 3),
        round(height * scale_mm_per_px, 3),
    ]
    model_id = f"UPLOAD_{job_id.upper()}"
    model = {
        "schema_version": "1.0.0",
        "model_id": model_id,
        "coordinate_unit": "millimeter",
        "source_plan_name": str(settings.get("input_name", "uploaded_floorplan")),
        "program_input": {
            "building_use": "업로드 도면",
            "floor_level": 1,
            "floor_to_floor_height_mm": 3600,
        },
        "transform": {
            "canvas_size": [metadata_width, metadata_height],
            "model_bounds_mm": model_bounds,
            "model_to_pixel_matrix": routing.get("model_to_pixel_matrix"),
            "pixel_to_model_matrix": matrix,
            "estimated_scale": True,
        },
        "building_footprint": {
            "id": f"{model_id}_FOOTPRINT",
            "object_type": "BuildingFootprint",
            "geometry_mm": {
                "polygon": [
                    [round(point[0], 3), round(point[1], 3)]
                    for point in footprint
                ]
            },
        },
        "objects": wall_objects,
    }
    geometry_hash = hashlib.sha256(
        json.dumps(
            [
                {
                    "id": item["id"],
                    "type": item["object_type"],
                    "geometry_mm": item["geometry_mm"],
                }
                for item in wall_objects
            ],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return model, geometry_hash


@app.get("/api/evacuation/samples")
def evacuation_samples():
    """Return semantic plans available to the procedural 3D viewer."""
    samples = []
    for index, sample_name in enumerate(SAMPLE_FLOORPLANS):
        sample_id = Path(sample_name).stem
        model_path = (
            SEMANTIC_OUTPUT_DIR
            / sample_id
            / "model"
            / "semantic_building_model.json"
        )
        samples.append(
            {
                "id": sample_id,
                "label": EVACUATION_SAMPLE_LABELS[sample_id],
                "thumbnail_url": (
                    f"/semantic-output/{sample_id}/display/display_floorplan.png"
                ),
                "model_url": f"/api/evacuation/models/{sample_id}",
                "status": "ready" if model_path.exists() else "validation_error",
                "index": index,
            }
        )
    return jsonify({"samples": samples, "count": len(samples)})


@app.get("/api/evacuation/models/<sample_id>")
def evacuation_model(sample_id: str):
    """Load current semantic data; the browser creates fresh meshes per load."""
    try:
        model = _load_semantic_output_json(
            sample_id,
            "model/semantic_building_model.json",
        )
        route = _load_semantic_output_json(
            sample_id,
            "routing/route_result.json",
        )
        routing = _load_semantic_output_json(
            sample_id,
            "routing/routing_metadata.json",
        )
        validation = _load_semantic_output_json(
            sample_id,
            "validation/validation_summary.json",
        )
    except FileNotFoundError:
        abort(404)

    job_id = request.args.get("job_id", "").strip()
    route_sync = {
        "job_id": "",
        "sample_id": sample_id,
        "status": "preview",
        "source": "semantic_sample_route",
    }
    assets = {
        "final_route": (
            f"/semantic-output/{sample_id}/display/"
            "evacuation_guidance_map_1920x1080.png"
        ),
        "route_comparison": (
            f"/api/evacuation/views/{sample_id}/route_comparison.png"
        ),
        "risk_map": f"/api/evacuation/views/{sample_id}/risk_map.png",
        "display_floorplan": (
            f"/semantic-output/{sample_id}/display/display_floorplan.png"
        ),
    }
    if job_id:
        if not job_id.isalnum():
            return jsonify({"error": "Invalid job id."}), 400
        output_job_dir = WEB_OUTPUT_DIR / job_id
        settings_path = output_job_dir / "analysis_settings.json"
        if not settings_path.exists():
            abort(404)
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        job_sample_id = Path(str(settings.get("sample_name", ""))).stem
        if job_sample_id != sample_id:
            return (
                jsonify(
                    {
                        "error": (
                            "The requested 3D model does not match the "
                            "floorplan analyzed by this job."
                        )
                    }
                ),
                409,
            )

        route_path = output_job_dir / "route_result.json"
        presentation_url = _relative_output_url(
            job_id,
            "presentation_floorplan.png",
        )
        route = (
            json.loads(route_path.read_text(encoding="utf-8"))
            if route_path.exists()
            else {
                "job_id": job_id,
                "sample_id": sample_id,
                "path_model_mm": [],
                "shortest_path_model_mm": [],
                "fire_model_mm": [],
            }
        )
        route_status = "calculated" if route_path.exists() else "pending"
        version = (
            str(route_path.stat().st_mtime_ns)
            if route_path.exists()
            else "pending"
        )
        assets = {
            "final_route": (
                _versioned_output_url(job_id, "final_route.png", version)
                if route_path.exists()
                else presentation_url
            ),
            "route_comparison": (
                _versioned_output_url(
                    job_id,
                    "route_comparison.png",
                    version,
                )
                if route_path.exists()
                else presentation_url
            ),
            "risk_map": (
                _versioned_output_url(job_id, "risk_map.png", version)
                if route_path.exists()
                else presentation_url
            ),
            "display_floorplan": presentation_url,
        }
        route_sync = {
            "job_id": job_id,
            "sample_id": sample_id,
            "status": route_status,
            "source": "analysis_job_route",
        }

    geometry_payload = [
        {
            "id": item.get("id"),
            "type": item.get("object_type"),
            "geometry_mm": item.get("geometry_mm"),
            "parent_id": item.get("parent_id"),
        }
        for item in model.get("objects", [])
    ]
    geometry_hash = hashlib.sha256(
        json.dumps(
            geometry_payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    response = jsonify(
        {
            "sample_id": sample_id,
            "label": EVACUATION_SAMPLE_LABELS[sample_id],
            "build_token": uuid.uuid4().hex,
            "geometry_hash": geometry_hash,
            "generated_from_current_plan": True,
            "model": model,
            "route": route,
            "routing_metadata": routing,
            "validation": validation,
            "route_sync": route_sync,
            "hazards": [
                {
                    "point_model_mm": point,
                    "severity": 100,
                    "radius_m": float(route.get("fire_radius_m", 4.0)),
                }
                for point in route.get("fire_model_mm", [])
            ],
            "assets": assets,
        }
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/evacuation/jobs/<job_id>/model")
def evacuation_job_model(job_id: str):
    """Build a synchronized procedural 3D model for an uploaded floorplan."""
    if not job_id.isalnum():
        return jsonify({"error": "Invalid job id."}), 400
    output_job_dir = WEB_OUTPUT_DIR / job_id
    settings_path = output_job_dir / "analysis_settings.json"
    routing_path = output_job_dir / "routing_metadata.json"
    if not settings_path.exists() or not routing_path.exists():
        abort(404)
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    sample_id = Path(str(settings.get("sample_name", ""))).stem
    if sample_id in _evacuation_sample_ids():
        return (
            jsonify(
                {
                    "error": (
                        "Sample analyses use the authoritative semantic "
                        "building model endpoint."
                    )
                }
            ),
            409,
        )

    routing = json.loads(routing_path.read_text(encoding="utf-8"))
    if not routing.get("pixel_to_model_matrix"):
        wall_mask = load_wall_mask(output_job_dir / "wall_mask.png")
        height, width = wall_mask.shape[:2]
        routing.update(
            {
                "coordinate_space": "shared_model_pixel",
                "model_bounds_mm": [0.0, 0.0, width * 20.0, height * 20.0],
                "scale_px_per_mm": 0.05,
                "model_to_pixel_matrix": [
                    [0.05, 0.0, 0.0],
                    [0.0, 0.05, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                "pixel_to_model_matrix": [
                    [20.0, 0.0, 0.0],
                    [0.0, 20.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                "estimated_scale": True,
            }
        )
        routing_path.write_text(
            json.dumps(routing, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    linked_sample_id = f"upload_{job_id}"
    model, geometry_hash = _build_uploaded_job_model(
        job_id,
        output_job_dir,
        settings,
        routing,
    )
    route_path = output_job_dir / "route_result.json"
    route = (
        json.loads(route_path.read_text(encoding="utf-8"))
        if route_path.exists()
        else {
            "job_id": job_id,
            "sample_id": linked_sample_id,
            "path_model_mm": [],
            "shortest_path_model_mm": [],
            "fire_model_mm": [],
        }
    )
    route["job_id"] = job_id
    route["sample_id"] = linked_sample_id
    route_status = "calculated" if route_path.exists() else "pending"
    version = (
        str(route_path.stat().st_mtime_ns)
        if route_path.exists()
        else "pending"
    )
    presentation_url = _relative_output_url(
        job_id,
        "presentation_floorplan.png",
    )
    assets = {
        "final_route": (
            _versioned_output_url(job_id, "final_route.png", version)
            if route_path.exists()
            else presentation_url
        ),
        "route_comparison": (
            _versioned_output_url(job_id, "route_comparison.png", version)
            if route_path.exists()
            else presentation_url
        ),
        "risk_map": (
            _versioned_output_url(job_id, "risk_map.png", version)
            if route_path.exists()
            else presentation_url
        ),
        "display_floorplan": presentation_url,
    }
    response = jsonify(
        {
            "sample_id": linked_sample_id,
            "label": str(settings.get("input_name", "Uploaded Floorplan")),
            "build_token": uuid.uuid4().hex,
            "geometry_hash": geometry_hash,
            "generated_from_current_plan": True,
            "model": model,
            "route": route,
            "routing_metadata": routing,
            "validation": {},
            "route_sync": {
                "job_id": job_id,
                "sample_id": linked_sample_id,
                "status": route_status,
                "source": "uploaded_wall_mask_model",
            },
            "hazards": [
                {
                    "point_model_mm": point,
                    "severity": 100,
                    "radius_m": float(route.get("fire_radius_m", 3.0)),
                }
                for point in route.get("fire_model_mm", [])
            ],
            "assets": assets,
        }
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/evacuation/views/<sample_id>/<view_name>.png")
def evacuation_sample_view(sample_id: str, view_name: str):
    """Render distinct no-hazard comparison/risk views from current plan data."""
    if sample_id not in _evacuation_sample_ids():
        abort(404)
    if view_name not in {"route_comparison", "risk_map"}:
        abort(404)
    base_path = (
        SEMANTIC_OUTPUT_DIR
        / sample_id
        / "display"
        / "guidance_base_1920x1080.png"
    )
    route_path = (
        SEMANTIC_OUTPUT_DIR
        / sample_id
        / "routing"
        / "route_result.json"
    )
    image = cv2.imread(str(base_path), cv2.IMREAD_COLOR)
    if image is None or not route_path.exists():
        abort(404)
    route = json.loads(route_path.read_text(encoding="utf-8"))
    points = np.asarray(route.get("display_path_pixel", []), dtype=np.int32)
    if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] < 2:
        points = np.empty((0, 2), dtype=np.int32)

    if view_name == "route_comparison":
        if len(points) >= 2:
            cv2.polylines(
                image,
                [points],
                False,
                (33, 164, 255),
                22,
                cv2.LINE_AA,
            )
            cv2.polylines(
                image,
                [points],
                False,
                (73, 197, 75),
                11,
                cv2.LINE_AA,
            )
            cv2.circle(image, tuple(points[0]), 13, (255, 104, 43), -1, cv2.LINE_AA)
            cv2.circle(image, tuple(points[-1]), 15, (75, 197, 73), -1, cv2.LINE_AA)
        title = "ROUTE COMPARISON"
        detail = "RISK-WEIGHTED / SHORTEST OVERLAP - NO ACTIVE HAZARD"
        accent = (75, 197, 73)
    else:
        overlay = image.copy()
        overlay[:] = (220, 242, 232)
        image = cv2.addWeighted(image, 0.86, overlay, 0.14, 0)
        grid_overlay = image.copy()
        for x in range(0, image.shape[1], 80):
            cv2.line(grid_overlay, (x, 0), (x, image.shape[0]), (178, 218, 197), 1)
        for y in range(0, image.shape[0], 80):
            cv2.line(grid_overlay, (0, y), (image.shape[1], y), (178, 218, 197), 1)
        image = cv2.addWeighted(image, 0.82, grid_overlay, 0.18, 0)
        if len(points) >= 2:
            risk_overlay = image.copy()
            cv2.polylines(
                risk_overlay,
                [points],
                False,
                (84, 196, 111),
                42,
                cv2.LINE_AA,
            )
            image = cv2.addWeighted(image, 0.78, risk_overlay, 0.22, 0)
        title = "RISK MAP"
        detail = "LOW RISK 0.00 - NO ACTIVE HAZARD"
        accent = (99, 180, 130)

    cv2.rectangle(image, (26, 24), (840, 104), (250, 252, 251), -1)
    cv2.rectangle(image, (26, 24), (38, 104), accent, -1)
    cv2.putText(
        image,
        title,
        (62, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (23, 33, 27),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        detail,
        (62, 88),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (72, 87, 78),
        1,
        cv2.LINE_AA,
    )
    encoded_ok, encoded = cv2.imencode(".png", image)
    if not encoded_ok:
        abort(500)
    return Response(
        encoded.tobytes(),
        mimetype="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/semantic-output/<sample_id>/<category>/<filename>")
def semantic_output_asset(sample_id: str, category: str, filename: str):
    """Serve generated assets only from an allow-listed semantic sample."""
    if sample_id not in _evacuation_sample_ids():
        abort(404)
    if category not in {"display", "routing", "validation", "technical"}:
        abort(404)
    return send_from_directory(
        SEMANTIC_OUTPUT_DIR / sample_id / category,
        filename,
    )


@app.post("/edit-wall-mask")
def edit_wall_mask():
    """Save a manually edited wall mask and regenerate floorplan outputs."""
    payload = request.get_json(silent=True) or {}
    job_id = str(payload.get("job_id", ""))
    mask_data_url = str(payload.get("mask_data_url", ""))

    if not job_id.isalnum():
        return jsonify({"error": "Invalid job id."}), 400
    if not mask_data_url.startswith("data:image/png;base64,"):
        return jsonify({"error": "Invalid wall mask image."}), 400

    output_job_dir = WEB_OUTPUT_DIR / job_id
    if not output_job_dir.exists():
        return jsonify({"error": "Analysis job was not found."}), 404

    settings_path = output_job_dir / "analysis_settings.json"
    settings: dict[str, Any] = {}
    if settings_path.exists():
        settings = json.loads(settings_path.read_text(encoding="utf-8"))

    try:
        input_path = _find_job_input_path(job_id, settings)
        wall_mask = _decode_mask_data_url(mask_data_url)
        process_result = process_floorplan_from_wall_mask(
            image_path=input_path,
            wall_mask=wall_mask,
            output_dir=output_job_dir,
            remove_outside=bool(settings.get("remove_outside", False)),
            max_size=int(settings.get("max_size", 1200)),
        )
    except Exception as exc:
        return jsonify({"error": f"Edited wall mask could not be saved: {exc}"}), 400

    graph_data = _load_graph_summary(output_job_dir / "graph.json")
    version = uuid.uuid4().hex[:8]
    return jsonify(
        {
            "node_count": process_result["node_count"],
            "edge_count": process_result["edge_count"],
            "key_node_count": process_result["key_node_count"],
            "images": {
                "wall_mask": _versioned_output_url(job_id, "wall_mask.png", version),
                "walkable_mask": _versioned_output_url(
                    job_id, "walkable_mask.png", version
                ),
                "skeleton": _versioned_output_url(job_id, "skeleton.png", version),
                "overlay": _versioned_output_url(
                    job_id,
                    (
                        "presentation_floorplan.png"
                        if (output_job_dir / "presentation_floorplan.png").exists()
                        else "walkable_skeleton_overlay.png"
                    ),
                    version,
                ),
                "wall_confidence_map": _versioned_output_url(
                    job_id,
                    "wall_confidence_map.png",
                    version,
                ),
                "wall_confidence_overlay": _versioned_output_url(
                    job_id,
                    "wall_confidence_overlay.png",
                    version,
                ),
            },
            "graph_json_url": _versioned_output_url(job_id, "graph.json", version),
            "wall_confidence_json_url": _versioned_output_url(
                job_id,
                "wall_confidence.json",
                version,
            ),
            "nodes": graph_data.get("nodes", [])[:80],
        }
    )


@app.post("/run-pathfinding")
def run_pathfinding():
    """Run DEADCAT risk-aware A* pathfinding for a saved analysis job."""
    payload = request.get_json(silent=True) or {}
    job_id = str(payload.get("job_id", ""))
    if not job_id.isalnum():
        return jsonify({"error": "Invalid job id."}), 400

    output_job_dir = WEB_OUTPUT_DIR / job_id
    if not output_job_dir.exists():
        return jsonify({"error": "Analysis job was not found."}), 404

    try:
        start_pixel_raw = payload.get("start")
        if start_pixel_raw is None:
            return jsonify({"error": "출발점을 선택해주세요."}), 400

        exit_pixels = _parse_pixel_points(payload.get("exits"), "출입구")
        fire_pixels = _parse_pixel_points(payload.get("fires"), "화재지점")
        blocked_pixels = _parse_pixel_points(payload.get("blocked"), "차단지점")
        sensor_pixel_events = _parse_sensor_events(payload.get("sensors"))
        start_pixel = _parse_pixel_point(start_pixel_raw, "출발점")
        canvas_size: tuple[int, int] | None = None
        if payload.get("canvas_width") is not None and payload.get("canvas_height") is not None:
            canvas_size = (
                max(1, int(payload["canvas_width"])),
                max(1, int(payload["canvas_height"])),
            )
        cell_size = int(payload.get("cell_size", 8))
        cell_size = max(4, min(48, cell_size))
        search_algorithm = str(
            payload.get("search_algorithm", "bidirectional_astar")
        ).strip().lower()
        if search_algorithm not in {"astar", "bidirectional_astar"}:
            raise ValueError("지원하지 않는 경로 탐색 알고리즘입니다.")
        blockage_radius = int(payload.get("blockage_radius", 1))
        blockage_radius = max(0, min(6, blockage_radius))

        settings_path = output_job_dir / "analysis_settings.json"
        settings: dict[str, Any] = {}
        if settings_path.exists():
            settings = json.loads(settings_path.read_text(encoding="utf-8"))

        wall_mask = load_wall_mask(output_job_dir / "wall_mask.png")
        analysis_size = (int(wall_mask.shape[1]), int(wall_mask.shape[0]))
        if canvas_size is not None and canvas_size != analysis_size:
            start_pixel = _scale_pixel_point(start_pixel, canvas_size, analysis_size)
            exit_pixels = [
                _scale_pixel_point(point, canvas_size, analysis_size)
                for point in exit_pixels
            ]
            fire_pixels = [
                _scale_pixel_point(point, canvas_size, analysis_size)
                for point in fire_pixels
            ]
            blocked_pixels = [
                _scale_pixel_point(point, canvas_size, analysis_size)
                for point in blocked_pixels
            ]
            for event in sensor_pixel_events:
                event["point"] = _scale_pixel_point(
                    event["point"],
                    canvas_size,
                    analysis_size,
                )

        routing_metadata = _load_job_routing_metadata(output_job_dir)
        if bool(payload.get("include_default_exits", True)):
            metadata_size = (
                max(1, int(routing_metadata.get("canvas_width", analysis_size[0]))),
                max(1, int(routing_metadata.get("canvas_height", analysis_size[1]))),
            )
            for item in routing_metadata.get("exits", []):
                point = item.get("point")
                if not isinstance(point, (list, tuple)) or len(point) < 2:
                    continue
                default_pixel = _scale_pixel_point(
                    (int(round(float(point[0]))), int(round(float(point[1])))),
                    metadata_size,
                    analysis_size,
                )
                if any(
                    (default_pixel[0] - existing[0]) ** 2
                    + (default_pixel[1] - existing[1]) ** 2
                    <= cell_size**2
                    for existing in exit_pixels
                ):
                    continue
                exit_pixels.append(default_pixel)

        if not exit_pixels:
            return jsonify(
                {
                    "error": (
                        "자동 인식된 외부 출입구나 계단실이 없습니다. "
                        "출입구를 하나 이상 직접 선택해주세요."
                    )
                }
            ), 400
        semantic_result = _load_semantic_result(output_job_dir)
        semantic_walkable_mask = None
        if semantic_result is not None:
            semantic_walkable_mask = create_semantic_region_mask(
                wall_mask.shape,
                semantic_result,
                region_keys=("door_openings", "exits", "stairs", "ignored_regions"),
                padding_px=3,
            )
        adapter = build_grid_from_wall_mask(
            wall_mask,
            cell_size=cell_size,
            wall_block_threshold=0.02,
            force_walkable_mask=semantic_walkable_mask,
            force_walkable_threshold=0.08,
        )

        fires = [adapter.pixel_to_grid(x, y) for x, y in fire_pixels]
        blocked_seed_cells = [adapter.pixel_to_grid(x, y) for x, y in blocked_pixels]
        blocked_cells: list[tuple[int, int]] = []
        route_grid = adapter.grid_map.copy()
        for blocked_row, blocked_col in blocked_seed_cells:
            for row in range(blocked_row - blockage_radius, blocked_row + blockage_radius + 1):
                for col in range(blocked_col - blockage_radius, blocked_col + blockage_radius + 1):
                    if not adapter.in_bounds(row, col):
                        continue
                    if (row - blocked_row) ** 2 + (col - blocked_col) ** 2 > blockage_radius**2:
                        continue
                    route_grid[row, col] = 1
                    blocked_cells.append((row, col))

        adapter = replace(adapter, grid_map=route_grid)
        sensor_events = [
            {
                **{
                    key: value
                    for key, value in event.items()
                    if key not in {"point"}
                },
                "position": list(adapter.pixel_to_grid(*event["point"])),
            }
            for event in sensor_pixel_events
        ]

        fire_radius_m = max(
            2.0,
            min(12.0, float(payload.get("fire_radius_m", 4.0))),
        )
        transform_matrix = routing_metadata.get("model_to_pixel_matrix")
        metadata_width = max(
            1,
            int(routing_metadata.get("canvas_width", analysis_size[0])),
        )
        analysis_px_per_mm = 0.0
        if (
            isinstance(transform_matrix, list)
            and transform_matrix
            and isinstance(transform_matrix[0], list)
            and transform_matrix[0]
        ):
            metadata_px_per_mm = abs(float(transform_matrix[0][0]))
            analysis_px_per_mm = (
                metadata_px_per_mm * analysis_size[0] / metadata_width
            )
        if analysis_px_per_mm > 0:
            fire_radius_pixels = fire_radius_m * 1000.0 * analysis_px_per_mm
        else:
            fire_radius_pixels = max(
                72.0,
                min(240.0, min(analysis_size) * 0.06),
            )
        fire_block_radius_cells = (
            max(
                4.0,
                min(48.0, fire_radius_pixels / float(cell_size)),
            )
            if fires
            else 0.0
        )
        fire_decay_cells = max(
            6.0,
            fire_block_radius_cells * 1.5,
            float(payload.get("fire_decay", 0.0)),
        )
        risk_params = RiskParameters(
            fire_decay=fire_decay_cells,
            fire_block_radius=fire_block_radius_cells,
            sensor_decay=float(payload.get("sensor_decay", 6.0)),
            risk_block_threshold=float(payload.get("risk_block_threshold", 95.0)),
            risk_warning_threshold=float(payload.get("risk_warning_threshold", 60.0)),
            wall_proximity_weight=4.0 if fires else 0.0,
            sensor_weight=float(payload.get("sensor_weight", 1.0)),
            blockage_penalty=100.0,
        )
        risk_map = compute_risk_map(
            adapter.grid_map,
            fires,
            risk_params,
            sensor_events=sensor_events,
            blocked_cells=blocked_cells,
        )

        start = adapter.validate_walkable_pixel(
            start_pixel,
            "출발점",
            risk_map=None,
            snap_radius_cells=5,
        )
        if float(risk_map[start[0], start[1]]) >= risk_params.risk_block_threshold:
            return jsonify(
                {"error": "출발점이 화재 위험 차단구역 안에 있습니다."}
            ), 400

        exits: list[tuple[int, int]] = []
        unavailable_exits: list[dict[str, Any]] = []
        for index, exit_pixel in enumerate(exit_pixels, start=1):
            try:
                exit_point = adapter.validate_walkable_pixel(
                    exit_pixel,
                    "출입구",
                    risk_map=None,
                    snap_radius_cells=5,
                )
            except ValueError:
                continue
            exit_risk = float(risk_map[exit_point[0], exit_point[1]])
            if exit_risk >= risk_params.risk_block_threshold:
                unavailable_exits.append(
                    {
                        **_point_payload(adapter, exit_point, canvas_size),
                        "label": f"출구 {index}",
                        "reason": "fire_hazard",
                        "risk": round(exit_risk, 3),
                    }
                )
                continue
            if exit_point not in exits:
                exits.append(exit_point)

        if not exits:
            return jsonify(
                {
                    "error": (
                        "모든 출구가 화재 위험구역에 포함되어 사용할 수 없습니다. "
                        "추가 출구를 확인하거나 화재 위치를 점검해주세요."
                    ),
                    "unavailable_exits": unavailable_exits,
                }
            ), 400

        risk_config = AStarConfig(
            allow_diagonal=True,
            alpha=float(payload.get("alpha", 4.0)),
            beta=float(payload.get("beta", 20.0)),
            risk_block_threshold=risk_params.risk_block_threshold,
            use_risk_cost=True,
        )
        shortest_config = AStarConfig(
            allow_diagonal=True,
            alpha=0.0,
            beta=0.0,
            risk_block_threshold=risk_params.risk_block_threshold,
            use_risk_cost=False,
        )

        risk_results = find_paths_to_exits(
            adapter.grid_map,
            start,
            exits,
            risk_map,
            risk_config,
            algorithm=search_algorithm,
        )
        best_route, route_candidates = choose_best_route(
            risk_results,
            risk_map,
            fires,
            selection_mode="safety",
        )
        unavailable_points = {
            tuple(item["grid"])
            for item in unavailable_exits
            if isinstance(item.get("grid"), list)
        }
        for result in risk_results:
            if result.path or result.exit_point in unavailable_points:
                continue
            unavailable_points.add(result.exit_point)
            unavailable_exits.append(
                {
                    **_point_payload(adapter, result.exit_point, canvas_size),
                    "label": f"출구 {len(unavailable_exits) + 1}",
                    "reason": "no_safe_path",
                    "risk": round(
                        float(risk_map[result.exit_point[0], result.exit_point[1]]),
                        3,
                    ),
                }
            )

        shortest_results = find_paths_to_exits(
            adapter.grid_map,
            start,
            exits,
            risk_map,
            shortest_config,
            algorithm=search_algorithm,
        )
        best_shortest, shortest_candidates = choose_best_route(
            shortest_results,
            risk_map,
            fires,
            selection_mode="cost",
        )

        if best_route is None:
            if best_shortest is not None:
                return jsonify(
                    {
                        "error": "화재 위험도가 너무 높아 안전한 경로를 찾을 수 없습니다.",
                        "candidates": [
                            route_metrics_to_dict(candidate)
                            for candidate in route_candidates
                        ],
                        "unavailable_exits": unavailable_exits,
                    }
                ), 400
            return jsonify(
                {
                    "error": "이동 가능한 대피 경로를 찾을 수 없습니다.",
                    "unavailable_exits": unavailable_exits,
                }
            ), 400

        input_path = _find_job_input_path(job_id, settings)
        presentation_path = _find_presentation_path(output_job_dir, input_path)
        base_image = load_base_image(
            presentation_path,
            image_width=adapter.image_width,
            image_height=adapter.image_height,
        )
        unavailable_exit_grids = [
            (int(item["grid"][0]), int(item["grid"][1]))
            for item in unavailable_exits
            if isinstance(item.get("grid"), list) and len(item["grid"]) >= 2
        ]
        selected_exit_pixel = adapter.grid_to_pixel(*best_route.selected_exit)
        metadata_size = (
            max(1, int(routing_metadata.get("canvas_width", analysis_size[0]))),
            max(1, int(routing_metadata.get("canvas_height", analysis_size[1]))),
        )
        selected_exit_name = "SELECTED SAFE EXIT"
        selected_exit_id = ""
        nearest_exit_distance = float("inf")
        for item in routing_metadata.get("exits", []):
            point = item.get("point")
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            metadata_pixel = _scale_pixel_point(
                (int(round(float(point[0]))), int(round(float(point[1])))),
                metadata_size,
                analysis_size,
            )
            distance = (
                (selected_exit_pixel[0] - metadata_pixel[0]) ** 2
                + (selected_exit_pixel[1] - metadata_pixel[1]) ** 2
            )
            if distance < nearest_exit_distance:
                nearest_exit_distance = distance
                selected_exit_name = str(
                    item.get("label") or item.get("id") or selected_exit_name
                )
                selected_exit_id = str(item.get("id") or "")

        distance_m: float | None = None
        estimated_time_sec: int | None = None
        distance_path_pixels = [
            adapter.grid_to_pixel(row, col)
            for row, col in best_route.path
        ]
        distance_path_model_mm = _analysis_pixels_to_model_mm(
            distance_path_pixels,
            analysis_size,
            routing_metadata,
        )
        if len(distance_path_model_mm) >= 2:
            distance_m = round(
                sum(
                    float(
                        np.hypot(
                            current[0] - previous[0],
                            current[1] - previous[1],
                        )
                    )
                    for previous, current in zip(
                        distance_path_model_mm,
                        distance_path_model_mm[1:],
                    )
                )
                / 1000.0,
                2,
            )
            estimated_time_sec = int(np.ceil(distance_m / 1.2))

        route_info = {
            "selected_exit_id": selected_exit_id,
            "selected_exit_name": selected_exit_name,
            "distance_m": distance_m,
            "estimated_time_sec": estimated_time_sec,
            "route_status": (
                "SAFE RE-ROUTE / HAZARDOUS EXIT REJECTED"
                if fires or unavailable_exit_grids
                else "READY / AUTOMATIC RE-ROUTING ENABLED"
            ),
        }
        route_images = save_route_visualizations(
            base_image=base_image,
            adapter=adapter,
            risk_map=risk_map,
            start=start,
            exits=exits,
            fires=fires,
            blocked=blocked_cells,
            sensors=sensor_events,
            unavailable_exits=unavailable_exit_grids,
            risk_path=best_route.path,
            shortest_path=best_shortest.path if best_shortest else [],
            selected_exit=best_route.selected_exit,
            output_dir=output_job_dir,
            route_info=route_info,
        )

        guidance = path_to_guidance(best_route.path)
        has_dynamic_events = bool(
            fires or blocked_cells or sensor_events or unavailable_exits
        )
        if not fires and not has_dynamic_events:
            message = "화재지점이 없어 일반 경로를 계산합니다."
        elif has_dynamic_events:
            message = "이벤트로 갱신된 Risk Map을 기준으로 DEADCAT 재탐색을 수행했습니다."
        else:
            message = "전체 출구 후보 중 안전 점수가 가장 낮은 경로를 선택했습니다."

        shortest_summary = None
        if best_shortest is not None:
            shortest_summary = {
                "selected_exit": _point_payload(
                    adapter,
                    best_shortest.selected_exit,
                    canvas_size,
                ),
                "total_cost": round(best_shortest.total_cost, 3),
                "total_distance": round(best_shortest.total_distance, 3),
                "average_risk": round(best_shortest.average_risk, 3),
                "max_risk": round(best_shortest.max_risk, 3),
                "danger_zone_proximity": round(
                    best_shortest.danger_zone_proximity,
                    3,
                ),
                "safety_score": round(best_shortest.safety_score, 3),
                "safety_grade": best_shortest.safety_grade,
                "search": {
                    "algorithm": best_shortest.algorithm,
                    "expanded_forward": best_shortest.expanded_forward,
                    "expanded_backward": best_shortest.expanded_backward,
                    "expanded_total": (
                        best_shortest.expanded_forward
                        + best_shortest.expanded_backward
                    ),
                    "meeting_point": (
                        list(best_shortest.meeting_point)
                        if best_shortest.meeting_point is not None
                        else None
                    ),
                },
            }

        comparison = {
            "safest": {
                "selected_exit": _point_payload(
                    adapter,
                    best_route.selected_exit,
                    canvas_size,
                ),
                "total_cost": round(best_route.total_cost, 3),
                "total_distance": round(best_route.total_distance, 3),
                "average_risk": round(best_route.average_risk, 3),
                "max_risk": round(best_route.max_risk, 3),
                "danger_zone_proximity": round(best_route.danger_zone_proximity, 3),
                "safety_score": round(best_route.safety_score, 3),
                "safety_grade": best_route.safety_grade,
                "search": {
                    "algorithm": best_route.algorithm,
                    "expanded_forward": best_route.expanded_forward,
                    "expanded_backward": best_route.expanded_backward,
                    "expanded_total": (
                        best_route.expanded_forward + best_route.expanded_backward
                    ),
                    "meeting_point": (
                        list(best_route.meeting_point)
                        if best_route.meeting_point is not None
                        else None
                    ),
                },
            },
            "shortest": shortest_summary,
        }
        if best_shortest is not None:
            shortest_console = (
                f"Selected Exit: {list(best_shortest.selected_exit)}\n"
                f"Total Cost: {best_shortest.total_cost:.3f}\n"
                f"Total Distance: {best_shortest.total_distance:.3f}\n"
                f"Average Risk: {best_shortest.average_risk:.3f}\n"
                f"Max Risk: {best_shortest.max_risk:.3f}\n"
                f"Safety Score: {best_shortest.safety_score:.3f}\n"
                f"Expanded Cells: "
                f"{best_shortest.expanded_forward + best_shortest.expanded_backward} "
                f"(forward={best_shortest.expanded_forward}, "
                f"backward={best_shortest.expanded_backward})\n"
            )
        else:
            shortest_console = "No shortest-path baseline was available.\n"

        route_console = (
            "[DEADCAT Route Result]\n"
            f"Algorithm: {best_route.algorithm}\n"
            f"Selected Exit: {list(best_route.selected_exit)}\n"
            f"Total Cost: {best_route.total_cost:.3f}\n"
            f"Total Distance: {best_route.total_distance:.3f}\n"
            f"Average Risk: {best_route.average_risk:.3f}\n"
            f"Max Risk: {best_route.max_risk:.3f}\n"
            f"Danger Proximity: {best_route.danger_zone_proximity:.3f}\n"
            f"Safety Score: {best_route.safety_score:.3f}\n"
            f"Safety Grade: {best_route.safety_grade}\n"
            f"Expanded Cells: "
            f"{best_route.expanded_forward + best_route.expanded_backward} "
            f"(forward={best_route.expanded_forward}, "
            f"backward={best_route.expanded_backward})\n"
            f"Meeting Point: "
            f"{list(best_route.meeting_point) if best_route.meeting_point is not None else 'N/A'}\n"
            f"Dynamic Events: blocked={len(set(blocked_cells))}, "
            f"sensors={len(sensor_events)}\n"
            "[Shortest Path Baseline]\n"
            f"{shortest_console}"
            f"Reason: {message}"
        )

        risk_path_pixels = [
            adapter.grid_to_pixel(row, col)
            for row, col in best_route.path
        ]
        shortest_path_pixels = (
            [
                adapter.grid_to_pixel(row, col)
                for row, col in best_shortest.path
            ]
            if best_shortest
            else []
        )
        risk_path_canvas_pixels = [
            list(
                _scale_pixel_point(
                    point,
                    analysis_size,
                    canvas_size,
                )
            )
            for point in risk_path_pixels
        ] if canvas_size is not None else [list(point) for point in risk_path_pixels]
        shortest_path_canvas_pixels = [
            list(
                _scale_pixel_point(
                    point,
                    analysis_size,
                    canvas_size,
                )
            )
            for point in shortest_path_pixels
        ] if canvas_size is not None else [
            list(point) for point in shortest_path_pixels
        ]
        risk_path_model_mm = _analysis_pixels_to_model_mm(
            risk_path_pixels,
            analysis_size,
            routing_metadata,
        )
        shortest_path_model_mm = _analysis_pixels_to_model_mm(
            shortest_path_pixels,
            analysis_size,
            routing_metadata,
        )
        fire_model_mm = _analysis_pixels_to_model_mm(
            [adapter.grid_to_pixel(*point) for point in fires],
            analysis_size,
            routing_metadata,
        )
        sample_id = (
            Path(str(settings.get("sample_name", ""))).stem
            or f"upload_{job_id}"
        )
        route_sync_id = hashlib.sha256(
            json.dumps(
                {
                    "job_id": job_id,
                    "sample_id": sample_id,
                    "path_model_mm": risk_path_model_mm,
                    "fires_model_mm": fire_model_mm,
                    "search_algorithm": search_algorithm,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:16]
        fire_radius_analysis_pixels = round(
            fire_block_radius_cells * float(cell_size),
            3,
        )
        if canvas_size is not None:
            fire_radius_canvas_pixels = round(
                fire_radius_analysis_pixels
                * min(
                    canvas_size[0] / analysis_size[0],
                    canvas_size[1] / analysis_size[1],
                ),
                3,
            )
        else:
            fire_radius_canvas_pixels = fire_radius_analysis_pixels

        route_result = {
            "route_id": f"WEB_ROUTE_{job_id}",
            "route_sync_id": route_sync_id,
            "job_id": job_id,
            "sample_id": sample_id,
            "search_algorithm": search_algorithm,
            "target_exit_id": selected_exit_id,
            "target_exit_name": selected_exit_name,
            "selected_exit": _point_payload(adapter, best_route.selected_exit, canvas_size),
            "start": _point_payload(adapter, start, canvas_size),
            "exits": [
                _point_payload(adapter, exit_point, canvas_size)
                for exit_point in exits
            ],
            "unavailable_exits": unavailable_exits,
            "fires": [
                _point_payload(adapter, fire_point, canvas_size)
                for fire_point in fires
            ],
            "blocked": [
                _point_payload(adapter, blocked_cell, canvas_size)
                for blocked_cell in sorted(set(blocked_cells))
            ],
            "sensors": [
                {
                    **event,
                    "grid": list(event["position"]),
                    "pixel": list(adapter.grid_to_pixel(*event["position"])),
                    **(
                        {
                            "canvas_pixel": list(
                                _scale_pixel_point(
                                    adapter.grid_to_pixel(*event["position"]),
                                    (adapter.image_width, adapter.image_height),
                                    canvas_size,
                                )
                            )
                        }
                        if canvas_size is not None
                        else {}
                    ),
                }
                for event in sensor_events
            ],
            "path": [list(point) for point in best_route.path],
            "path_pixels": [list(point) for point in risk_path_pixels],
            "path_canvas_pixels": risk_path_canvas_pixels,
            "path_model_mm": risk_path_model_mm,
            "start_model_mm": (
                risk_path_model_mm[0] if risk_path_model_mm else []
            ),
            "fire_model_mm": fire_model_mm,
            "fire_radius_m": fire_radius_m,
            "fire_warning_radius_m": round(fire_radius_m * 1.8, 3),
            "fire_block_radius_cells": round(fire_block_radius_cells, 3),
            "fire_radius_pixels": fire_radius_analysis_pixels,
            "fire_radius_canvas_pixels": fire_radius_canvas_pixels,
            "distance_m": distance_m,
            "estimated_time_sec": estimated_time_sec,
            "total_cost": round(best_route.total_cost, 3),
            "total_distance": round(best_route.total_distance, 3),
            "average_risk": round(best_route.average_risk, 3),
            "max_risk": round(best_route.max_risk, 3),
            "danger_zone_proximity": round(best_route.danger_zone_proximity, 3),
            "safety_score": round(best_route.safety_score, 3),
            "safety_grade": best_route.safety_grade,
            "search_metrics": {
                "expanded_forward": best_route.expanded_forward,
                "expanded_backward": best_route.expanded_backward,
                "expanded_total": (
                    best_route.expanded_forward + best_route.expanded_backward
                ),
                "meeting_point": (
                    _point_payload(adapter, best_route.meeting_point, canvas_size)
                    if best_route.meeting_point is not None
                    else None
                ),
            },
            "message": message,
            "guidance_summary": route_info,
            "dynamic_reroute": {
                "triggered": has_dynamic_events,
                "fire_event_count": len(fires),
                "blocked_cell_count": len(set(blocked_cells)),
                "sensor_event_count": len(sensor_events),
                "unavailable_exit_count": len(unavailable_exits),
            },
            "shortest_path": (
                [list(point) for point in best_shortest.path] if best_shortest else []
            ),
            "shortest_path_pixels": (
                [list(point) for point in shortest_path_pixels]
            ),
            "shortest_path_canvas_pixels": shortest_path_canvas_pixels,
            "shortest_path_model_mm": shortest_path_model_mm,
            "comparison": comparison,
            "candidates": [
                route_metrics_to_dict(candidate) for candidate in route_candidates
            ],
            "shortest_candidates": [
                route_metrics_to_dict(candidate) for candidate in shortest_candidates
            ],
            "grid": {
                "rows": adapter.rows,
                "cols": adapter.cols,
                "cell_size": adapter.cell_size,
            },
            "coordinate_space": {
                "analysis_width": adapter.image_width,
                "analysis_height": adapter.image_height,
                "canvas_width": (
                    canvas_size[0] if canvas_size is not None else adapter.image_width
                ),
                "canvas_height": (
                    canvas_size[1] if canvas_size is not None else adapter.image_height
                ),
            },
            "route_sync": {
                "id": route_sync_id,
                "job_id": job_id,
                "sample_id": sample_id,
                "status": "calculated",
                "source": "analysis_job_route",
            },
            "console": route_console,
        }

        (output_job_dir / "guidance.json").write_text(
            json.dumps(guidance, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (output_job_dir / "route_result.json").write_text(
            json.dumps(route_result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"경로 탐색 중 오류가 발생했습니다: {exc}"}), 500

    version = uuid.uuid4().hex[:8]
    return jsonify(
        {
            **route_result,
            "guidance": guidance,
            "images": {
                "risk_map": _versioned_output_url(job_id, "risk_map.png", version),
                "final_route": _versioned_output_url(
                    job_id, "final_route.png", version
                ),
                "route_comparison": _versioned_output_url(
                    job_id, "route_comparison.png", version
                ),
            },
            "guidance_json_url": _versioned_output_url(
                job_id, "guidance.json", version
            ),
            "route_result_json_url": _versioned_output_url(
                job_id, "route_result.json", version
            ),
        }
    )


@app.get("/results/<job_id>/<path:filename>")
def results(job_id: str, filename: str):
    """Serve generated result files for a specific analysis job."""
    if not job_id.isalnum():
        abort(404)

    job_dir = WEB_OUTPUT_DIR / job_id
    if not job_dir.exists():
        abort(404)

    return send_from_directory(job_dir, filename)


def main() -> None:
    """Run the Flask development server."""
    ensure_runtime_directories()
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5001")), debug=False)


if __name__ == "__main__":
    main()
