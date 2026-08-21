"""Compatibility entry point for the professional floorplan generator."""

from __future__ import annotations

try:
    from tools.professional_floorplans import (
        Door,
        Floorplan,
        Furniture,
        Room,
        Stair,
        Wall,
        build_routing_metadata,
        door,
        door_swing_box,
        main,
        rectangles_overlap,
        render_analysis,
        render_presentation,
        specs,
        validate_plan,
        wall,
    )
except ModuleNotFoundError:
    from professional_floorplans import (  # type: ignore[no-redef]
        Door,
        Floorplan,
        Furniture,
        Room,
        Stair,
        Wall,
        build_routing_metadata,
        door,
        door_swing_box,
        main,
        rectangles_overlap,
        render_analysis,
        render_presentation,
        specs,
        validate_plan,
        wall,
    )


__all__ = [
    "Door",
    "Floorplan",
    "Furniture",
    "Room",
    "Stair",
    "Wall",
    "build_routing_metadata",
    "door",
    "door_swing_box",
    "rectangles_overlap",
    "render_analysis",
    "render_presentation",
    "specs",
    "validate_plan",
    "wall",
]


if __name__ == "__main__":
    main()
