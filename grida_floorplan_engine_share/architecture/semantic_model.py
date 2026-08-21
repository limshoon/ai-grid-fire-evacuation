"""Millimeter-based semantic building model used by every output layer.

The legacy sample generator stores compact drawing coordinates.  The semantic
pipeline converts those inputs once and then treats the model in this module as
the single source of truth for technical drawings, routing masks, display
floorplans, graph nodes, exits, and route overlays.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Iterable


PointMM = tuple[float, float]
PolygonMM = list[PointMM]


SEMANTIC_OBJECT_TYPES = (
    "Building",
    "Floor",
    "BuildingFootprint",
    "StructuralGrid",
    "Column",
    "ExteriorWall",
    "InteriorWall",
    "FireRatedWall",
    "Room",
    "Corridor",
    "DoorOpening",
    "DoorLeaf",
    "WindowOpening",
    "StairCore",
    "StairFlight",
    "StairLanding",
    "StairVoid",
    "ElevatorCore",
    "Shaft",
    "Exit",
    "ExteriorSafeArea",
    "Courtyard",
    "Furniture",
    "FixedEquipment",
    "StorageRack",
    "SanitaryFixture",
    "Dimension",
    "Annotation",
)


@dataclass(frozen=True)
class BuildingProgramInput:
    """Inputs required before a floorplan can be legally reviewed."""

    building_use: str
    floor_level: int = 1
    total_floor_count: int = 1
    is_evacuation_floor: bool = True
    floor_to_floor_height_mm: int = 3600
    target_floor_area_m2: float = 0.0
    occupant_load: int | None = None
    sprinkler_installed: bool = False
    fire_resistant_structure: bool = False
    accessibility_required: bool = True
    site_access_directions: list[str] = field(default_factory=list)
    required_spaces: list[str] = field(default_factory=list)
    municipality: str = ""
    legal_profile: str = "KR_RESEARCH_REVIEW"
    output_sheet: str = "AUTO"
    technical_scale: str = "AUTO"
    guidance_resolution: tuple[int, int] = (1920, 1080)


@dataclass(frozen=True)
class ModelTransform:
    """One affine transform shared by routing, display, hazards, and routes."""

    canvas_width: int
    canvas_height: int
    viewport_px: tuple[int, int, int, int]
    model_bounds_mm: tuple[float, float, float, float]
    scale_px_per_mm: float
    offset_x_px: float
    offset_y_px: float

    @classmethod
    def fit_contain(
        cls,
        model_bounds_mm: tuple[float, float, float, float],
        canvas_size: tuple[int, int] = (1920, 1080),
        viewport_px: tuple[int, int, int, int] = (80, 55, 1840, 920),
    ) -> "ModelTransform":
        min_x, min_y, max_x, max_y = model_bounds_mm
        left, top, right, bottom = viewport_px
        model_width = max(1.0, max_x - min_x)
        model_height = max(1.0, max_y - min_y)
        available_width = max(1, right - left)
        available_height = max(1, bottom - top)
        scale = min(
            available_width / model_width,
            available_height / model_height,
        )
        drawn_width = model_width * scale
        drawn_height = model_height * scale
        offset_x = left + (available_width - drawn_width) / 2.0 - min_x * scale
        offset_y = top + (available_height - drawn_height) / 2.0 - min_y * scale
        return cls(
            canvas_width=canvas_size[0],
            canvas_height=canvas_size[1],
            viewport_px=viewport_px,
            model_bounds_mm=model_bounds_mm,
            scale_px_per_mm=scale,
            offset_x_px=offset_x,
            offset_y_px=offset_y,
        )

    def to_pixel(self, point: PointMM) -> tuple[int, int]:
        return (
            int(round(point[0] * self.scale_px_per_mm + self.offset_x_px)),
            int(round(point[1] * self.scale_px_per_mm + self.offset_y_px)),
        )

    def to_model(self, point: tuple[int, int]) -> PointMM:
        return (
            (point[0] - self.offset_x_px) / self.scale_px_per_mm,
            (point[1] - self.offset_y_px) / self.scale_px_per_mm,
        )

    @property
    def model_to_pixel_matrix(self) -> list[list[float]]:
        return [
            [self.scale_px_per_mm, 0.0, self.offset_x_px],
            [0.0, self.scale_px_per_mm, self.offset_y_px],
            [0.0, 0.0, 1.0],
        ]

    @property
    def pixel_to_model_matrix(self) -> list[list[float]]:
        inverse_scale = 1.0 / self.scale_px_per_mm
        return [
            [inverse_scale, 0.0, -self.offset_x_px * inverse_scale],
            [0.0, inverse_scale, -self.offset_y_px * inverse_scale],
            [0.0, 0.0, 1.0],
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "canvas_size": [self.canvas_width, self.canvas_height],
            "viewport_px": list(self.viewport_px),
            "model_bounds_mm": list(self.model_bounds_mm),
            "scale_px_per_mm": self.scale_px_per_mm,
            "model_to_pixel_matrix": self.model_to_pixel_matrix,
            "pixel_to_model_matrix": self.pixel_to_model_matrix,
        }


@dataclass
class SemanticObject:
    """Common schema for every architectural and routing object."""

    id: str
    object_type: str
    geometry_mm: dict[str, Any]
    floor_id: str
    category: str
    material_or_type: str = ""
    parent_id: str | None = None
    connected_space_ids: list[str] = field(default_factory=list)
    blocks_navigation: bool = False
    fire_rating: str | None = None
    display_style: str = "default"
    legal_metadata: dict[str, Any] = field(default_factory=dict)
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SemanticBuildingModel:
    """Single truth source for one building and target floor."""

    model_id: str
    program_input: BuildingProgramInput
    building: SemanticObject
    floor: SemanticObject
    footprint: SemanticObject
    structural_grid: list[SemanticObject]
    objects: list[SemanticObject]
    transform: ModelTransform
    source_plan_name: str
    schema_version: str = "1.0.0"
    coordinate_unit: str = "millimeter"
    schema_object_types: tuple[str, ...] = SEMANTIC_OBJECT_TYPES

    def objects_of_type(self, *object_types: str) -> list[SemanticObject]:
        allowed = set(object_types)
        return [item for item in self.objects if item.object_type in allowed]

    def object_by_id(self, object_id: str) -> SemanticObject | None:
        for item in self.objects:
            if item.id == object_id:
                return item
        return None

    def all_objects(self) -> Iterable[SemanticObject]:
        yield self.building
        yield self.floor
        yield self.footprint
        yield from self.structural_grid
        yield from self.objects

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "coordinate_unit": self.coordinate_unit,
            "schema_object_types": list(self.schema_object_types),
            "program_input": asdict(self.program_input),
            "source_plan_name": self.source_plan_name,
            "transform": self.transform.to_dict(),
            "building": self.building.to_dict(),
            "floor": self.floor.to_dict(),
            "building_footprint": self.footprint.to_dict(),
            "structural_grid": [
                item.to_dict()
                for item in self.structural_grid
            ],
            "objects": [
                item.to_dict()
                for item in self.objects
            ],
        }


def rect_polygon(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> PolygonMM:
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


class StairCoreGenerator:
    """Generate a real U-return stair from story height and core geometry."""

    DESIGN_DEFAULT = {
        "stair_type": "U_RETURN_STAIR",
        "target_clear_width_mm": 1300,
        "target_riser_height_mm": 170,
        "target_tread_depth_mm": 290,
        "landing_depth_rule": "NOT_LESS_THAN_CLEAR_WIDTH",
    }

    def generate(
        self,
        *,
        core_id: str,
        floor_id: str,
        core_bounds_mm: tuple[float, float, float, float],
        label: str,
        floor_to_floor_height_mm: int,
        floor_level: int,
        total_floor_count: int,
        discharge_floor: bool,
        connected_space_ids: list[str],
        target_clear_width_mm: float | None = None,
        target_riser_height_mm: float | None = None,
        maximum_riser_height_mm: float | None = None,
    ) -> list[SemanticObject]:
        x1, y1, x2, y2 = core_bounds_mm
        width = x2 - x1
        depth = y2 - y1
        required_clear_width = float(
            target_clear_width_mm
            if target_clear_width_mm is not None
            else self.DESIGN_DEFAULT["target_clear_width_mm"]
        )
        target_riser = float(
            target_riser_height_mm
            if target_riser_height_mm is not None
            else self.DESIGN_DEFAULT["target_riser_height_mm"]
        )
        maximum_riser = float(
            maximum_riser_height_mm
            if maximum_riser_height_mm is not None
            else 175.0
        )
        minimum_risers = max(
            2,
            int(math.ceil(floor_to_floor_height_mm / maximum_riser)),
        )
        maximum_risers = max(
            minimum_risers,
            int(math.floor(floor_to_floor_height_mm / 140.0)),
        )
        even_candidates = [
            count
            for count in range(minimum_risers, maximum_risers + 1)
            if count % 2 == 0
        ]
        if even_candidates:
            total_risers = min(
                even_candidates,
                key=lambda count: abs(
                    floor_to_floor_height_mm / count
                    - target_riser
                ),
            )
        else:
            total_risers = max(
                2,
                int(round(
                    floor_to_floor_height_mm
                    / target_riser
                )),
            )
            if total_risers % 2:
                total_risers += 1
        risers_per_flight = total_risers // 2
        actual_riser = floor_to_floor_height_mm / total_risers

        vertical = depth >= width
        transverse = width if vertical else depth
        longitudinal = depth if vertical else width
        wall_clearance = 250.0
        center_gap = 200.0
        max_flight_width = (transverse - wall_clearance * 2 - center_gap) / 2
        clear_width = max(
            900.0,
            min(
                required_clear_width,
                max_flight_width,
            ),
        )
        landing_depth = clear_width
        # A U-return stair uses a shared intermediate landing.  The floor-level
        # landing overlaps the flight end in plan, so only one landing depth is
        # removed when calculating the available tread run.
        available_run = max(
            600.0,
            longitudinal - landing_depth - wall_clearance * 2,
        )
        tread_count = max(1, risers_per_flight - 1)
        actual_tread = min(
            float(self.DESIGN_DEFAULT["target_tread_depth_mm"]),
            available_run / tread_count,
        )
        flight_run = actual_tread * tread_count

        if vertical:
            flight_1 = rect_polygon(
                x1 + wall_clearance,
                y1 + landing_depth + wall_clearance,
                x1 + wall_clearance + clear_width,
                y1 + landing_depth + wall_clearance + flight_run,
            )
            flight_2 = rect_polygon(
                x2 - wall_clearance - clear_width,
                y1 + landing_depth + wall_clearance,
                x2 - wall_clearance,
                y1 + landing_depth + wall_clearance + flight_run,
            )
            landing_1 = rect_polygon(
                x1 + wall_clearance,
                y1 + wall_clearance,
                x2 - wall_clearance,
                y1 + wall_clearance + landing_depth,
            )
            landing_2 = rect_polygon(
                x1 + wall_clearance,
                y2 - wall_clearance - landing_depth,
                x2 - wall_clearance,
                y2 - wall_clearance,
            )
            void = rect_polygon(
                x1 + wall_clearance + clear_width,
                y1 + wall_clearance + landing_depth,
                x2 - wall_clearance - clear_width,
                y2 - wall_clearance - landing_depth,
            )
        else:
            flight_1 = rect_polygon(
                x1 + landing_depth + wall_clearance,
                y1 + wall_clearance,
                x1 + landing_depth + wall_clearance + flight_run,
                y1 + wall_clearance + clear_width,
            )
            flight_2 = rect_polygon(
                x1 + landing_depth + wall_clearance,
                y2 - wall_clearance - clear_width,
                x1 + landing_depth + wall_clearance + flight_run,
                y2 - wall_clearance,
            )
            landing_1 = rect_polygon(
                x1 + wall_clearance,
                y1 + wall_clearance,
                x1 + wall_clearance + landing_depth,
                y2 - wall_clearance,
            )
            landing_2 = rect_polygon(
                x2 - wall_clearance - landing_depth,
                y1 + wall_clearance,
                x2 - wall_clearance,
                y2 - wall_clearance,
            )
            void = rect_polygon(
                x1 + wall_clearance + landing_depth,
                y1 + wall_clearance + clear_width,
                x2 - wall_clearance - landing_depth,
                y2 - wall_clearance - clear_width,
            )

        stair_type = self.DESIGN_DEFAULT["stair_type"]
        flight_3: PolygonMM | None = None
        landing_3: PolygonMM | None = None
        if actual_tread < 280.0 and total_risers % 3 == 0:
            # A three-flight return stair fits a tall story into a compact core
            # without shrinking the tread.  The path turns around a central
            # void and uses two intermediate landings.
            stair_type = "THREE_FLIGHT_RETURN_STAIR"
            risers_per_flight = total_risers // 3
            tread_count = max(1, risers_per_flight - 1)
            actual_tread = float(self.DESIGN_DEFAULT["target_tread_depth_mm"])
            flight_run = actual_tread * tread_count
            wall_clearance = 150.0
            clear_width = min(
                required_clear_width,
                max(900.0, (transverse - wall_clearance * 2 - 200.0) / 2.0),
            )
            landing_depth = clear_width
            if vertical:
                flight_1 = rect_polygon(
                    x1 + wall_clearance,
                    y1 + landing_depth + wall_clearance,
                    x1 + wall_clearance + clear_width,
                    y1 + landing_depth + wall_clearance + flight_run,
                )
                flight_2 = rect_polygon(
                    x1 + wall_clearance,
                    y1 + wall_clearance,
                    x1 + wall_clearance + flight_run,
                    y1 + wall_clearance + clear_width,
                )
                flight_3 = rect_polygon(
                    x2 - wall_clearance - clear_width,
                    y1 + landing_depth + wall_clearance,
                    x2 - wall_clearance,
                    y1 + landing_depth + wall_clearance + flight_run,
                )
                landing_1 = rect_polygon(
                    x1 + wall_clearance,
                    y1 + wall_clearance,
                    x1 + wall_clearance + landing_depth,
                    y1 + wall_clearance + landing_depth,
                )
                landing_2 = rect_polygon(
                    x2 - wall_clearance - landing_depth,
                    y1 + wall_clearance,
                    x2 - wall_clearance,
                    y1 + wall_clearance + landing_depth,
                )
                landing_3 = rect_polygon(
                    x2 - wall_clearance - landing_depth,
                    y2 - wall_clearance - landing_depth,
                    x2 - wall_clearance,
                    y2 - wall_clearance,
                )
                void = rect_polygon(
                    x1 + wall_clearance + clear_width,
                    y1 + wall_clearance + clear_width,
                    x2 - wall_clearance - clear_width,
                    y2 - wall_clearance - clear_width,
                )
            else:
                flight_1 = rect_polygon(
                    x1 + landing_depth + wall_clearance,
                    y1 + wall_clearance,
                    x1 + landing_depth + wall_clearance + flight_run,
                    y1 + wall_clearance + clear_width,
                )
                flight_2 = rect_polygon(
                    x1 + wall_clearance,
                    y1 + wall_clearance,
                    x1 + wall_clearance + clear_width,
                    y1 + wall_clearance + flight_run,
                )
                flight_3 = rect_polygon(
                    x1 + landing_depth + wall_clearance,
                    y2 - wall_clearance - clear_width,
                    x1 + landing_depth + wall_clearance + flight_run,
                    y2 - wall_clearance,
                )
                landing_1 = rect_polygon(
                    x1 + wall_clearance,
                    y1 + wall_clearance,
                    x1 + wall_clearance + landing_depth,
                    y1 + wall_clearance + landing_depth,
                )
                landing_2 = rect_polygon(
                    x1 + wall_clearance,
                    y2 - wall_clearance - landing_depth,
                    x1 + wall_clearance + landing_depth,
                    y2 - wall_clearance,
                )
                landing_3 = rect_polygon(
                    x2 - wall_clearance - landing_depth,
                    y2 - wall_clearance - landing_depth,
                    x2 - wall_clearance,
                    y2 - wall_clearance,
                )
                void = rect_polygon(
                    x1 + wall_clearance + clear_width,
                    y1 + wall_clearance + clear_width,
                    x2 - wall_clearance - clear_width,
                    y2 - wall_clearance - clear_width,
                )

        above_floor = (
            f"F{floor_level + 1:02d}"
            if floor_level < total_floor_count
            else None
        )
        below_floor = (
            f"F{floor_level - 1:02d}"
            if floor_level > 1
            else None
        )
        core_attributes = {
            "label": label,
            "stair_type": stair_type,
            "design_basis": "DESIGN_DEFAULT",
            "floor_to_floor_height_mm": floor_to_floor_height_mm,
            "total_riser_count": total_risers,
            "flight_count": 3 if flight_3 is not None else 2,
            "riser_height_mm": actual_riser,
            "maximum_riser_height_mm": maximum_riser,
            "tread_depth_mm": actual_tread,
            "clear_width_mm": clear_width,
            "required_clear_width_mm": required_clear_width,
            "landing_depth_mm": landing_depth,
            "headroom_mm": 2100,
            "connected_floor_above": above_floor,
            "connected_floor_below": below_floor,
            "upper_landing_id": f"{core_id}_LANDING_UPPER",
            "lower_landing_id": f"{core_id}_LANDING_LOWER",
            "discharge_floor": discharge_floor,
            "discharge_exit_id": (
                f"{core_id}_DISCHARGE_EXIT"
                if discharge_floor
                else None
            ),
            "travel_direction": "UP_DN",
            "available": True,
            "risk_score": 0.0,
        }
        objects = [
            SemanticObject(
                id=core_id,
                object_type="StairCore",
                geometry_mm={"polygon": rect_polygon(x1, y1, x2, y2)},
                floor_id=floor_id,
                category="vertical_circulation",
                material_or_type="fire_enclosed_stair",
                connected_space_ids=connected_space_ids,
                blocks_navigation=False,
                fire_rating="60_MIN_RESEARCH_ASSUMPTION",
                display_style="stair_core",
                legal_metadata={"requires_professional_review": True},
                attributes=core_attributes,
            ),
            SemanticObject(
                id=f"{core_id}_FLIGHT_01",
                object_type="StairFlight",
                geometry_mm={"polygon": flight_1},
                floor_id=floor_id,
                category="vertical_circulation",
                material_or_type="reinforced_concrete",
                parent_id=core_id,
                blocks_navigation=False,
                display_style="stair_flight_below_cut",
                attributes={
                    "riser_count": risers_per_flight,
                    "tread_depth_mm": actual_tread,
                    "clear_width_mm": clear_width,
                    "direction": "UP",
                },
            ),
            SemanticObject(
                id=f"{core_id}_FLIGHT_02",
                object_type="StairFlight",
                geometry_mm={"polygon": flight_2},
                floor_id=floor_id,
                category="vertical_circulation",
                material_or_type="reinforced_concrete",
                parent_id=core_id,
                blocks_navigation=False,
                display_style="stair_flight_above_cut",
                attributes={
                    "riser_count": risers_per_flight,
                    "tread_depth_mm": actual_tread,
                    "clear_width_mm": clear_width,
                    "direction": "DN",
                },
            ),
            SemanticObject(
                id=f"{core_id}_LANDING_LOWER",
                object_type="StairLanding",
                geometry_mm={"polygon": landing_1},
                floor_id=floor_id,
                category="vertical_circulation",
                material_or_type="reinforced_concrete",
                parent_id=core_id,
                blocks_navigation=False,
                display_style="stair_landing",
                attributes={"level": "LOWER"},
            ),
            SemanticObject(
                id=f"{core_id}_LANDING_UPPER",
                object_type="StairLanding",
                geometry_mm={"polygon": landing_2},
                floor_id=floor_id,
                category="vertical_circulation",
                material_or_type="reinforced_concrete",
                parent_id=core_id,
                blocks_navigation=False,
                display_style="stair_landing",
                attributes={"level": "UPPER"},
            ),
            SemanticObject(
                id=f"{core_id}_VOID",
                object_type="StairVoid",
                geometry_mm={"polygon": void},
                floor_id=floor_id,
                category="floor_opening",
                material_or_type="slab_opening",
                parent_id=core_id,
                blocks_navigation=True,
                display_style="stair_void",
                attributes={"guardrail_required": True},
            ),
            SemanticObject(
                id=f"{core_id}_DIRECTION",
                object_type="Annotation",
                geometry_mm={
                    "point": (
                        (x1 + x2) / 2.0,
                        (y1 + y2) / 2.0,
                    )
                },
                floor_id=floor_id,
                category="stair_direction",
                parent_id=core_id,
                blocks_navigation=False,
                display_style="up_dn_arrow",
                attributes={"text": "UP / DN"},
            ),
        ]
        if flight_3 is not None:
            objects.insert(
                3,
                SemanticObject(
                    id=f"{core_id}_FLIGHT_03",
                    object_type="StairFlight",
                    geometry_mm={"polygon": flight_3},
                    floor_id=floor_id,
                    category="vertical_circulation",
                    material_or_type="reinforced_concrete",
                    parent_id=core_id,
                    blocks_navigation=False,
                    display_style="stair_flight_above_cut",
                    attributes={
                        "riser_count": risers_per_flight,
                        "tread_depth_mm": actual_tread,
                        "clear_width_mm": clear_width,
                        "direction": "UP",
                    },
                ),
            )
        if landing_3 is not None:
            objects.insert(
                -2,
                SemanticObject(
                    id=f"{core_id}_LANDING_INTERMEDIATE",
                    object_type="StairLanding",
                    geometry_mm={"polygon": landing_3},
                    floor_id=floor_id,
                    category="vertical_circulation",
                    material_or_type="reinforced_concrete",
                    parent_id=core_id,
                    blocks_navigation=False,
                    display_style="stair_landing",
                    attributes={"level": "INTERMEDIATE"},
                ),
            )
        return objects
