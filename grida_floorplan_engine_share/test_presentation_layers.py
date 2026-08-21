"""Integration tests for paired analysis and presentation floorplans."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tools.generate_sample_floorplans import (
    Floorplan,
    Room,
    Stair,
    build_routing_metadata,
    door,
    door_swing_box,
    rectangles_overlap,
    specs,
    validate_plan,
    wall,
)
from web_app import (
    SEMANTIC_OUTPUT_DIR,
    SAMPLE_FLOORPLANS,
    SAMPLE_PRESENTATIONS,
    app,
)


def test_all_samples_have_coordinate_matched_presentations() -> None:
    assert len(SAMPLE_FLOORPLANS) == 10
    assert SAMPLE_FLOORPLANS.keys() == SAMPLE_PRESENTATIONS.keys()
    for name in SAMPLE_FLOORPLANS:
        routing_path = (
            SEMANTIC_OUTPUT_DIR
            / Path(name).stem
            / "routing"
            / "routing_mask.png"
        )
        with Image.open(routing_path) as routing_image:
            with Image.open(SAMPLE_PRESENTATIONS[name]) as presentation_image:
                assert routing_image.size == presentation_image.size
                assert routing_image.size == (1920, 1080)
                routing = np.asarray(routing_image.convert("RGB"), dtype=np.int16)
                presentation = np.asarray(presentation_image, dtype=np.int16)
                assert np.mean(np.abs(routing - presentation)) > 2.0


def test_every_door_is_bound_to_a_real_wall_in_shared_model() -> None:
    plans = specs()
    assert len(plans) == 10
    for plan in plans:
        validate_plan(plan)


def test_default_exits_are_derived_from_exterior_doors_and_stairs() -> None:
    for plan in specs():
        metadata = build_routing_metadata(plan)
        exits = metadata["exits"]
        exterior_door_count = sum(
            "OUTSIDE" in (item.space_a, item.space_b)
            for item in plan.doors
        )
        assert len(exits) == exterior_door_count + len(plan.stairs)
        assert exits
        assert all(item["is_default"] for item in exits)
        assert {
            item["exit_type"]
            for item in exits
        } <= {"exterior", "stair"}


def test_hotel_room_doors_open_into_rooms_and_clear_the_stair_landing() -> None:
    hotel = next(plan for plan in specs() if plan.name == "hotel.png")
    top_doors = [
        item for item in hotel.doors
        if item.orientation == "horizontal" and item.center[1] == 360
    ]
    left_wing_doors = [
        item for item in hotel.doors
        if item.orientation == "vertical" and item.center[0] == 380
    ]
    right_wing_doors = [
        item for item in hotel.doors
        if item.orientation == "vertical" and item.center[0] == 480
    ]
    assert top_doors and all(item.swing == -1 for item in top_doors)
    assert left_wing_doors and all(item.swing == -1 for item in left_wing_doors)
    assert right_wing_doors and all(item.swing == 1 for item in right_wing_doors)
    stair_boxes = [
        (*stair.top_left, *stair.bottom_right)
        for stair in hotel.stairs
    ]
    assert not any(
        rectangles_overlap(door_swing_box(item), stair_box, 4)
        for item in hotel.doors
        if item.kind == "door"
        for stair_box in stair_boxes
    )
    validate_plan(hotel)


def test_validator_rejects_door_swing_colliding_with_stair() -> None:
    invalid = Floorplan(
        name="invalid.png",
        title="INVALID",
        walls=[wall(100, 300, 500, 300)],
        doors=[door(300, 300, "horizontal", -1)],
        rooms=[],
        stairs=[Stair((260, 230), (340, 290))],
    )
    with pytest.raises(ValueError, match="collides with stair"):
        validate_plan(invalid)


def test_validator_rejects_a_room_with_an_open_wall() -> None:
    invalid = Floorplan(
        name="open-room.png",
        title="OPEN ROOM",
        walls=[
            wall(100, 100, 400, 100),
            wall(400, 100, 400, 300),
            wall(100, 100, 100, 300),
        ],
        doors=[],
        rooms=[Room("ROOM 01", (100, 100, 400, 300))],
    )
    with pytest.raises(ValueError, match="open edge"):
        validate_plan(invalid)


def test_validator_rejects_a_door_claiming_the_wrong_spaces() -> None:
    invalid = Floorplan(
        name="misbound-door.png",
        title="MISBOUND DOOR",
        walls=[
            wall(100, 100, 500, 100),
            wall(500, 100, 500, 300),
            wall(500, 300, 100, 300),
            wall(100, 300, 100, 100),
            wall(300, 100, 300, 300),
        ],
        doors=[
            door(
                200,
                100,
                "horizontal",
                space_a="ROOM 01",
                space_b="ROOM 02",
                swing_space="ROOM 01",
            )
        ],
        rooms=[
            Room("ROOM 01", (100, 100, 300, 300)),
            Room("ROOM 02", (300, 100, 500, 300)),
        ],
    )
    with pytest.raises(ValueError, match="does not connect"):
        validate_plan(invalid)


def test_generated_route_is_drawn_on_presentation_layer() -> None:
    semantic_route = json.loads(
        (
            SEMANTIC_OUTPUT_DIR
            / "office"
            / "routing"
            / "route_result.json"
        ).read_text(encoding="utf-8")
    )
    requested_start = semantic_route["start_pixel"]
    requested_exit = semantic_route["path_pixel"][-1]
    client = app.test_client()
    response = client.post(
        "/analyze",
        data={
            "sample_image": "office.png",
            "max_size": "1200",
            "min_wall_thickness": "1.8",
            "grid_cell_size": "24",
            "grid_min_component_cells": "10",
            "grid_clearance_px": "2",
            "grid_separator_bridge_px": "8",
            "keep_outside": "on",
            "remove_door_symbols": "on",
        },
    )
    assert response.status_code == 200
    match = re.search(rb'data-job-id="([a-z0-9]+)"', response.data)
    assert match is not None
    job_id = match.group(1).decode("ascii")
    result_dir = Path("web_output") / job_id
    assert (result_dir / "presentation_floorplan.png").exists()

    route_response = client.post(
        "/run-pathfinding",
        json={
            "job_id": job_id,
            "start": {"x": requested_start[0], "y": requested_start[1]},
            "exits": [{"x": requested_exit[0], "y": requested_exit[1]}],
            "fires": [],
            "blocked": [],
            "sensors": [],
            "canvas_width": 1920,
            "canvas_height": 1080,
            "include_default_exits": False,
            "cell_size": 8,
        },
    )
    assert route_response.status_code == 200, route_response.get_json()
    payload = route_response.get_json()
    assert payload["coordinate_space"] == {
        "analysis_width": 1920,
        "analysis_height": 1080,
        "canvas_width": 1920,
        "canvas_height": 1080,
    }
    assert len(payload["path"]) > 1
    assert abs(payload["start"]["canvas_pixel"][0] - requested_start[0]) < 40
    assert abs(payload["start"]["canvas_pixel"][1] - requested_start[1]) < 40
    assert abs(payload["selected_exit"]["canvas_pixel"][0] - requested_exit[0]) < 40
    assert abs(payload["selected_exit"]["canvas_pixel"][1] - requested_exit[1]) < 40
    assert (result_dir / "final_route.png").exists()
    with Image.open(result_dir / "final_route.png") as route_image:
        assert route_image.size == (1920, 1080)


def test_hotel_fire_disables_south_stair_and_uses_north_default_exit() -> None:
    client = app.test_client()
    response = client.post(
        "/analyze",
        data={
            "sample_image": "hotel.png",
            "max_size": "1200",
            "min_wall_thickness": "1.8",
            "keep_outside": "on",
            "remove_door_symbols": "on",
        },
    )
    assert response.status_code == 200
    match = re.search(rb'data-job-id="([a-z0-9]+)"', response.data)
    assert match is not None
    job_id = match.group(1).decode("ascii")
    result_dir = Path("web_output") / job_id
    metadata = (result_dir / "routing_metadata.json").read_text(encoding="utf-8")
    assert "NORTH EXIT STAIR" in metadata
    assert "SOUTH EXIT STAIR" in metadata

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
            "cell_size": 8,
        },
    )
    assert route_response.status_code == 200, route_response.get_json()
    payload = route_response.get_json()
    selected = payload["selected_exit"]["canvas_pixel"]
    assert abs(selected[0] - 1660) < 50
    assert abs(selected[1] - 309) < 50
    assert len(payload["path"]) > 1
    assert payload["max_risk"] < 95.0
    assert payload["fire_radius_m"] == 4.0
    assert payload["fire_radius_pixels"] >= 180
    fire_grid = payload["fires"][0]["grid"]
    assert all(
        np.hypot(
            point[0] - fire_grid[0],
            point[1] - fire_grid[1],
        ) > payload["fire_block_radius_cells"]
        for point in payload["path"]
    )
    assert any(
        item["reason"] == "fire_hazard"
        and abs(item["canvas_pixel"][0] - 426) < 50
        and abs(item["canvas_pixel"][1] - 799) < 50
        for item in payload["unavailable_exits"]
    )
