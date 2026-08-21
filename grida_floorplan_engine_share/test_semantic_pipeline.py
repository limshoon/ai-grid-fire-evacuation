"""Regression tests for the millimeter semantic building pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from architecture.guidance import (
    compose_guidance_map,
    compute_default_route,
    render_empty_hazard_overlay,
    render_route_overlay,
)
from architecture.rendering import (
    render_blocked_reference,
    render_display,
    render_routing_mask,
)
from architecture.semantic_model import SEMANTIC_OBJECT_TYPES
from architecture.semantic_pipeline import (
    build_semantic_model,
    routing_metadata,
)
from tools.generate_sample_floorplans import specs


OUTPUT_ROOT = Path("output")


def test_all_ten_models_use_millimeters_and_one_shared_transform() -> None:
    plans = specs()
    assert len(plans) == 10
    for plan in plans:
        model = build_semantic_model(plan)
        payload = model.to_dict()
        assert payload["coordinate_unit"] == "millimeter"
        assert set(SEMANTIC_OBJECT_TYPES) <= set(payload["schema_object_types"])
        assert model.transform.model_to_pixel_matrix == routing_metadata(model)[
            "model_to_pixel_matrix"
        ]
        assert model.program_input.guidance_resolution == (1920, 1080)


def test_every_door_opening_is_wall_bound_and_connects_two_spaces() -> None:
    for plan in specs():
        model = build_semantic_model(plan)
        wall_ids = {
            item.id
            for item in model.objects_of_type(
                "ExteriorWall",
                "InteriorWall",
                "FireRatedWall",
            )
        }
        for door in model.objects_of_type("DoorOpening"):
            assert door.parent_id in wall_ids
            assert len(door.connected_space_ids) >= 2


def test_stairs_have_flights_landings_void_and_vertical_nodes() -> None:
    for plan in specs():
        model = build_semantic_model(plan)
        if model.program_input.total_floor_count == 1:
            continue
        stairs = model.objects_of_type("StairCore")
        assert stairs
        for stair in stairs:
            children = [
                item
                for item in model.objects
                if item.parent_id == stair.id
            ]
            child_types = {item.object_type for item in children}
            assert {"StairFlight", "StairLanding", "StairVoid"} <= child_types
            assert len(
                [item for item in children if item.object_type == "StairFlight"]
            ) >= 2
            assert stair.attributes["connected_floor_above"] == "F02"
            assert stair.attributes["discharge_exit_id"]
            assert stair.attributes["tread_depth_mm"] >= 280
            assert stair.attributes["clear_width_mm"] >= 1200


def test_routing_and_display_reference_are_pixel_identical() -> None:
    for plan in specs():
        model = build_semantic_model(plan)
        routing_mask = render_routing_mask(model)
        reference = render_blocked_reference(model)
        assert routing_mask.shape == (1080, 1920)
        assert set(np.unique(routing_mask).tolist()) <= {0, 255}
        assert np.count_nonzero(routing_mask != reference) == 0


def test_every_default_route_avoids_blocked_pixels() -> None:
    for plan in specs():
        model = build_semantic_model(plan)
        routing_mask = render_routing_mask(model)
        route, _ = compute_default_route(model, routing_mask)
        assert route["path_pixel"]
        assert all(
            routing_mask[int(point[1]), int(point[0])] == 255
            for point in route["path_pixel"]
        )
        assert route["target_exit_id"]


def test_guidance_output_is_exactly_1920_by_1080() -> None:
    model = build_semantic_model(specs()[0])
    mask = render_routing_mask(model)
    route, _ = compute_default_route(model, mask)
    base = render_display(model, mode="GUIDANCE_MAP_MODE")
    route_overlay = render_route_overlay(model, route)
    hazard = render_empty_hazard_overlay(model)
    final = compose_guidance_map(base, route_overlay, hazard, route)
    assert final.shape == (1080, 1920, 3)


def test_generated_output_package_contains_every_required_artifact() -> None:
    required = (
        "model/semantic_building_model.json",
        "model/floor_01_model.json",
        "model/spatial_graph.json",
        "model/legal_profile_snapshot.json",
        "technical/technical_floorplan.svg",
        "technical/technical_floorplan.pdf",
        "technical/dimension_report.json",
        "routing/routing_mask.png",
        "routing/routing_metadata.json",
        "routing/route_result.json",
        "routing/mask_debug.png",
        "display/display_floorplan.svg",
        "display/display_floorplan.png",
        "display/guidance_base_1920x1080.png",
        "display/route_overlay.png",
        "display/hazard_overlay.png",
        "display/evacuation_guidance_map_1920x1080.png",
        "validation/geometry_report.json",
        "validation/legal_report.json",
        "validation/layer_alignment_report.json",
        "validation/layer_alignment_debug.png",
        "validation/connectivity_graph.png",
        "validation/human_readable_report.md",
    )
    for plan in specs():
        building_root = OUTPUT_ROOT / Path(plan.name).stem
        assert all((building_root / relative).exists() for relative in required)
        legal = json.loads(
            (building_root / "validation/legal_report.json").read_text(
                encoding="utf-8"
            )
        )
        assert legal["status"] == "NEEDS_MANUAL_REVIEW"
        assert "LEGAL_PASS" not in json.dumps(legal, ensure_ascii=False)
