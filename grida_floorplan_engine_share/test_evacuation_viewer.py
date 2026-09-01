"""Regression tests for the procedural 2D/3D evacuation viewer."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

from web_app import app


ROOT = Path(__file__).resolve().parent


def test_sample_api_exposes_ten_unique_current_plan_models() -> None:
    client = app.test_client()
    sample_response = client.get("/api/evacuation/samples")
    assert sample_response.status_code == 200
    samples = sample_response.get_json()["samples"]
    assert len(samples) == 10

    geometry_hashes: set[str] = set()
    model_ids: set[str] = set()
    for sample in samples:
        response = client.get(sample["model_url"])
        assert response.status_code == 200
        payload = response.get_json()
        model = payload["model"]
        route = payload["route"]

        assert payload["sample_id"] == sample["id"]
        assert payload["generated_from_current_plan"] is True
        assert payload["build_token"]
        assert payload["geometry_hash"]
        assert response.headers["Cache-Control"] == "no-store"
        assert model["coordinate_unit"] == "millimeter"
        assert model["transform"]["model_bounds_mm"]
        assert len(route["path_model_mm"]) >= 2
        assert len(route["start_model_mm"]) == 2
        assert route["target_exit_id"]
        assert route["target_exit_name"]

        geometry_hashes.add(payload["geometry_hash"])
        model_ids.add(model["model_id"])

    assert len(geometry_hashes) == 10
    assert len(model_ids) == 10


def test_every_procedural_stair_has_real_3d_components() -> None:
    client = app.test_client()
    samples = client.get("/api/evacuation/samples").get_json()["samples"]
    for sample in samples:
        model = client.get(sample["model_url"]).get_json()["model"]
        objects = model["objects"]
        stair_cores = [
            item for item in objects if item["object_type"] == "StairCore"
        ]
        for core in stair_cores:
            children = [
                item
                for item in objects
                if item.get("parent_id") == core["id"]
            ]
            child_types = {item["object_type"] for item in children}
            assert {"StairFlight", "StairLanding", "StairVoid"} <= child_types
            assert sum(
                item["object_type"] == "StairFlight" for item in children
            ) >= 2


def test_viewer_is_one_large_16_9_surface_with_five_views() -> None:
    template = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")
    styles = (ROOT / "static" / "styles.css").read_text(encoding="utf-8")

    assert template.count('class="evacuation-stage"') == 1
    assert 'data-view-tab="final_route"' in template
    assert 'data-view-tab="route_comparison"' in template
    assert 'data-view-tab="risk_map"' in template
    assert 'data-view-tab="evacuation_3d"' in template
    assert 'data-view-tab="model_overview"' in template
    assert "data-viewer-candidates" in template
    assert "aspect-ratio: 16 / 9" in styles


def test_three_runtime_and_exports_are_local_and_full_hd() -> None:
    template = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")
    scene = (
        ROOT / "static" / "evacuation" / "three" / "ProceduralBuilding.js"
    ).read_text(encoding="utf-8")
    ribbon = (
        ROOT / "static" / "evacuation" / "three" / "RouteRibbon.js"
    ).read_text(encoding="utf-8")
    recorder = (
        ROOT / "static" / "evacuation" / "export" / "videoRecorder.js"
    ).read_text(encoding="utf-8")

    assert (ROOT / "static" / "vendor" / "three" / "three.module.js").exists()
    assert (ROOT / "static" / "vendor" / "three" / "three.core.js").exists()
    assert (ROOT / "static" / "vendor" / "three" / "OrbitControls.js").exists()
    assert "vendor/three/three.module.js" in template
    assert "setSize(1920, 1080, false)" in scene
    assert "StairFlight" in scene
    assert "THREE.InstancedMesh" in scene
    assert "ShaderMaterial" in ribbon
    assert "routeProgress" in ribbon
    assert "captureStream(30)" in recorder
    assert "video/webm" in recorder
    assert "1920" in recorder and "1080" in recorder


def test_frontend_validator_covers_alignment_collision_and_disposal() -> None:
    validator = (
        ROOT
        / "static"
        / "evacuation"
        / "validation"
        / "validate3DModel.js"
    ).read_text(encoding="utf-8")
    required_checks = {
        "validate_model_generated_from_current_plan",
        "validate_unique_model_per_floorplan",
        "validate_route_job_alignment",
        "validate_route_sample_alignment",
        "validate_stair_core_geometry",
        "validate_route_inside_walkable_area",
        "validate_route_wall_collision",
        "validate_2d_3d_coordinate_alignment",
        "validate_hazard_overlay_alignment",
        "validate_video_resolution",
        "validate_gpu_resource_disposal",
    }
    assert required_checks <= {
        line.strip().split(":")[0]
        for line in validator.splitlines()
        if line.strip().startswith("validate_")
    }


def test_build_tokens_change_without_reusing_static_3d_assets() -> None:
    client = app.test_client()
    first = client.get("/api/evacuation/models/hotel").get_json()
    second = client.get("/api/evacuation/models/hotel").get_json()
    assert first["geometry_hash"] == second["geometry_hash"]
    assert first["build_token"] != second["build_token"]
    assert json.dumps(first).find(".glb") == -1
    assert json.dumps(first).find(".gltf") == -1


def test_initial_result_tabs_use_three_distinct_images() -> None:
    client = app.test_client()
    payload = client.get("/api/evacuation/models/hotel").get_json()
    assets = payload["assets"]
    assert len(
        {
            assets["final_route"],
            assets["route_comparison"],
            assets["risk_map"],
        }
    ) == 3

    final_image = client.get(assets["final_route"])
    comparison_image = client.get(assets["route_comparison"])
    risk_image = client.get(assets["risk_map"])
    assert final_image.status_code == 200
    assert comparison_image.status_code == 200
    assert risk_image.status_code == 200
    assert final_image.mimetype == "image/png"
    assert comparison_image.mimetype == "image/png"
    assert risk_image.mimetype == "image/png"
    assert len(
        {
            final_image.data,
            comparison_image.data,
            risk_image.data,
        }
    ) == 3


def test_analysis_job_locks_3d_model_and_route_to_the_same_floorplan() -> None:
    client = app.test_client()
    analysis = client.post(
        "/analyze",
        data={
            "sample_image": "hotel.png",
            "max_size": "1200",
            "min_wall_thickness": "1.8",
            "keep_outside": "on",
            "remove_door_symbols": "on",
        },
    )
    assert analysis.status_code == 200
    match = re.search(rb'data-job-id="([a-z0-9]+)"', analysis.data)
    assert match is not None
    job_id = match.group(1).decode("ascii")

    pending = client.get(f"/api/evacuation/models/hotel?job_id={job_id}")
    assert pending.status_code == 200
    pending_payload = pending.get_json()
    assert pending_payload["route_sync"] == {
        "job_id": job_id,
        "sample_id": "hotel",
        "status": "pending",
        "source": "analysis_job_route",
    }
    assert pending_payload["route"]["path_model_mm"] == []

    mismatched = client.get(
        f"/api/evacuation/models/office?job_id={job_id}"
    )
    assert mismatched.status_code == 409

    route_response = client.post(
        "/run-pathfinding",
        json={
            "job_id": job_id,
            "start": {"x": 489, "y": 387},
            "exits": [],
            "fires": [{"x": 426, "y": 799}],
            "blocked": [],
            "sensors": [],
            "canvas_width": 1920,
            "canvas_height": 1080,
            "include_default_exits": True,
            "search_algorithm": "bidirectional_astar",
            "cell_size": 8,
        },
    )
    assert route_response.status_code == 200, route_response.get_json()
    live_route = route_response.get_json()
    assert live_route["job_id"] == job_id
    assert live_route["sample_id"] == "hotel"
    assert live_route["search_algorithm"] == "bidirectional_astar"
    assert live_route["search_metrics"]["expanded_forward"] > 0
    assert live_route["search_metrics"]["expanded_backward"] > 0
    assert live_route["search_metrics"]["expanded_total"] == (
        live_route["search_metrics"]["expanded_forward"]
        + live_route["search_metrics"]["expanded_backward"]
    )
    assert live_route["search_metrics"]["meeting_point"]["grid"] in live_route["path"]
    assert live_route["route_sync"]["id"] == live_route["route_sync_id"]
    assert live_route["path_canvas_pixels"] == live_route["path_pixels"]
    assert len(live_route["path_model_mm"]) == len(live_route["path_pixels"])

    linked = client.get(f"/api/evacuation/models/hotel?job_id={job_id}")
    assert linked.status_code == 200
    linked_payload = linked.get_json()
    assert linked_payload["route_sync"]["status"] == "calculated"
    assert linked_payload["route"]["route_sync_id"] == live_route["route_sync_id"]
    assert linked_payload["route"]["path_model_mm"] == live_route["path_model_mm"]
    assert all(
        f"/results/{job_id}/" in linked_payload["assets"][key]
        for key in ("final_route", "route_comparison", "risk_map")
    )


def test_frontend_uses_one_job_route_for_2d_and_3d() -> None:
    template = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")
    planner = (ROOT / "static" / "route-planner.js").read_text(encoding="utf-8")
    viewer = (
        ROOT / "static" / "evacuation" / "EvacuationViewer.js"
    ).read_text(encoding="utf-8")

    assert 'data-job-id="{{ result.job_id }}"' in template
    assert "data-initial-sample=\"{{ result.sample_id or ('upload_'" in template
    assert "data-job-model-url=" in template
    assert "result.sample_id or 'sample_floorplan'" not in template
    assert "path_canvas_pixels" in planner
    assert 'data-route-algorithm' in template
    assert 'search_algorithm: getSearchAlgorithm()' in planner
    assert 'drawMarker(state.meetingPoint, "M"' in planner
    assert "state.routePath" in planner
    assert 'modelUrl.searchParams.set("job_id", this.jobId)' in viewer
    assert "payload.sample_id !== this.linkedSampleId" in viewer
    assert "2D·3D 경로 동기화 완료" in viewer


def test_uploaded_floorplan_gets_job_scoped_wall_mask_3d_model() -> None:
    client = app.test_client()
    upload_bytes = (
        ROOT / "input" / "samples" / "sample_floorplan.png"
    ).read_bytes()
    analysis = client.post(
        "/analyze",
        data={
            "image": (io.BytesIO(upload_bytes), "custom-upload.png"),
            "max_size": "1200",
            "min_wall_thickness": "1.8",
            "keep_outside": "on",
            "remove_door_symbols": "on",
        },
        content_type="multipart/form-data",
    )
    assert analysis.status_code == 200
    match = re.search(rb'data-job-id="([a-z0-9]+)"', analysis.data)
    assert match is not None
    job_id = match.group(1).decode("ascii")
    assert f'data-initial-sample="upload_{job_id}"'.encode() in analysis.data
    assert (
        f'data-job-model-url="/api/evacuation/jobs/{job_id}/model"'.encode()
        in analysis.data
    )
    assert b'data-linked-model="true"' in analysis.data

    model_response = client.get(f"/api/evacuation/jobs/{job_id}/model")
    assert model_response.status_code == 200
    payload = model_response.get_json()
    assert payload["sample_id"] == f"upload_{job_id}"
    assert payload["route_sync"]["source"] == "uploaded_wall_mask_model"
    assert payload["route_sync"]["status"] == "pending"
    assert payload["model"]["transform"]["estimated_scale"] is True
    assert payload["routing_metadata"]["pixel_to_model_matrix"]
    assert len(payload["model"]["objects"]) > 10
    assert all(
        item["attributes"]["source"] == "cv_wall_mask"
        for item in payload["model"]["objects"]
    )
