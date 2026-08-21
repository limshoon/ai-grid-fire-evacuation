"""Generate coordinated analysis and presentation floorplans.

The presentation drawings use architectural line hierarchy and explicit
space/door/furniture relationships.  The paired analysis drawings are
generated from the exact same walls and openings.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path

import cv2
import numpy as np

from image_io import write_image


WIDTH, HEIGHT = 1600, 1000
RENDER_SCALE = 2
MM_PER_UNIT = 25
ANALYSIS_DIR = Path(__file__).resolve().parents[1] / "input" / "samples"
PRESENTATION_DIR = Path(__file__).resolve().parents[1] / "input" / "presentations"
ROUTING_METADATA_DIR = (
    Path(__file__).resolve().parents[1] / "input" / "routing_metadata"
)


@dataclass(frozen=True)
class Wall:
    start: tuple[int, int]
    end: tuple[int, int]
    kind: str = "partition"

    @property
    def orientation(self) -> str:
        return "horizontal" if self.start[1] == self.end[1] else "vertical"


@dataclass(frozen=True)
class Door:
    center: tuple[int, int]
    orientation: str
    width: int = 36
    swing: int = 1
    hinge: int = -1
    kind: str = "door"
    space_a: str = ""
    space_b: str = ""
    swing_space: str = ""


@dataclass(frozen=True)
class Room:
    label: str
    bounds: tuple[int, int, int, int]
    kind: str = "room"
    circulation: bool = False
    polygon: tuple[tuple[int, int], ...] = ()
    label_at: tuple[int, int] | None = None

    @property
    def points(self) -> tuple[tuple[int, int], ...]:
        if self.polygon:
            return self.polygon
        x1, y1, x2, y2 = self.bounds
        return ((x1, y1), (x2, y1), (x2, y2), (x1, y2))

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bounds
        return (x1 + x2) // 2, (y1 + y2) // 2


@dataclass(frozen=True)
class Furniture:
    kind: str
    bounds: tuple[int, int, int, int]
    space: str
    rotation: int = 0


@dataclass(frozen=True)
class Stair:
    top_left: tuple[int, int]
    bottom_right: tuple[int, int]
    label: str = "EXIT STAIR"
    space: str = ""


@dataclass
class Floorplan:
    name: str
    title: str
    walls: list[Wall]
    doors: list[Door]
    rooms: list[Room]
    stairs: list[Stair] = field(default_factory=list)
    furniture: list[Furniture] = field(default_factory=list)
    dimension_x: list[int] = field(default_factory=list)
    dimension_y: list[int] = field(default_factory=list)
    min_corridor_width_mm: int = 1500
    sheet_number: str = "A-101"


def wall(x1: int, y1: int, x2: int, y2: int, kind: str = "partition") -> Wall:
    return Wall((x1, y1), (x2, y2), kind)


def door(
    x: int,
    y: int,
    orientation: str,
    swing: int = 1,
    width: int = 36,
    hinge: int = -1,
    kind: str = "door",
    space_a: str = "",
    space_b: str = "",
    swing_space: str = "",
) -> Door:
    return Door(
        (x, y),
        orientation,
        width,
        swing,
        hinge,
        kind,
        space_a,
        space_b,
        swing_space,
    )


def rect_room(
    label: str,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    kind: str = "room",
    circulation: bool = False,
    label_at: tuple[int, int] | None = None,
) -> Room:
    return Room(label, (x1, y1, x2, y2), kind, circulation, (), label_at)


def poly_room(
    label: str,
    points: list[tuple[int, int]],
    kind: str,
    circulation: bool,
    label_at: tuple[int, int],
) -> Room:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return Room(
        label,
        (min(xs), min(ys), max(xs), max(ys)),
        kind,
        circulation,
        tuple(points),
        label_at,
    )


def polygon_walls(points: list[tuple[int, int]], kind: str = "exterior") -> list[Wall]:
    return [
        Wall(points[index], points[(index + 1) % len(points)], kind)
        for index in range(len(points))
    ]


def rect_walls(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    kind: str = "exterior",
) -> list[Wall]:
    return polygon_walls([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], kind)


def add_bedroom_furniture(
    target: list[Furniture],
    space: str,
    bounds: tuple[int, int, int, int],
    anchor: str,
) -> None:
    x1, y1, x2, y2 = bounds
    bed_length, bed_width = 80, 64
    if anchor in {"top", "bottom"}:
        bx1 = (x1 + x2 - bed_width) // 2
        by1 = y1 + 16 if anchor == "top" else y2 - 16 - bed_length
        bed = (bx1, by1, bx1 + bed_width, by1 + bed_length)
        table_y = by1 if anchor == "top" else by1 + bed_length - 14
        target.extend(
            [
                Furniture("bed", bed, space, 90 if anchor == "bottom" else 0),
                Furniture("nightstand", (bx1 - 20, table_y, bx1 - 6, table_y + 14), space),
                Furniture("nightstand", (bx1 + bed_width + 6, table_y, bx1 + bed_width + 20, table_y + 14), space),
                Furniture("desk", (x2 - 62, (y1 + y2) // 2 - 18, x2 - 16, (y1 + y2) // 2 + 18), space, 90),
            ]
        )
    else:
        bx1 = x1 + 16 if anchor == "left" else x2 - 16 - bed_length
        by1 = (y1 + y2 - bed_width) // 2
        bed = (bx1, by1, bx1 + bed_length, by1 + bed_width)
        table_x = bx1 if anchor == "left" else bx1 + bed_length - 14
        target.extend(
            [
                Furniture("bed", bed, space, 270 if anchor == "right" else 90),
                Furniture("nightstand", (table_x, by1 - 20, table_x + 14, by1 - 6), space),
                Furniture("nightstand", (table_x, by1 + bed_width + 6, table_x + 14, by1 + bed_width + 20), space),
                Furniture("desk", ((x1 + x2) // 2 - 24, y2 - 52, (x1 + x2) // 2 + 24, y2 - 18), space),
            ]
        )


def add_office_furniture(
    target: list[Furniture],
    space: str,
    bounds: tuple[int, int, int, int],
    door_side: str,
) -> None:
    x1, y1, x2, y2 = bounds
    inset = 28
    clear = 60
    ux1, uy1, ux2, uy2 = x1 + inset, y1 + inset, x2 - inset, y2 - inset
    if door_side == "bottom":
        uy2 -= clear
    elif door_side == "top":
        uy1 += clear
    elif door_side == "right":
        ux2 -= clear
    elif door_side == "left":
        ux1 += clear
    usable_width = ux2 - ux1
    usable_height = uy2 - uy1
    columns = 1 if usable_width < 100 else 2 if usable_width < 190 else 3
    rows = 1 if usable_height < 80 else 2 if usable_height < 170 else 3
    for row in range(rows):
        for column in range(columns):
            cx = ux1 + (column + 1) * (ux2 - ux1) // (columns + 1)
            cy = uy1 + (row + 1) * (uy2 - uy1) // (rows + 1)
            target.append(Furniture("desk", (cx - 22, cy - 14, cx + 22, cy + 14), space))


def add_classroom_furniture(
    target: list[Furniture],
    space: str,
    bounds: tuple[int, int, int, int],
    door_side: str,
) -> None:
    x1, y1, x2, y2 = bounds
    margin = 28
    ux1, uy1, ux2, uy2 = x1 + margin, y1 + margin, x2 - margin, y2 - margin
    if door_side == "right":
        ux2 -= 58
        target.append(Furniture("board", (x1 + 18, y1 + 18, x1 + 24, y2 - 18), space))
    elif door_side == "left":
        ux1 += 58
        target.append(Furniture("board", (x2 - 24, y1 + 18, x2 - 18, y2 - 18), space))
    elif door_side == "bottom":
        uy2 -= 58
        target.append(Furniture("board", (x1 + 18, y1 + 18, x2 - 18, y1 + 24), space))
    else:
        uy1 += 58
        target.append(Furniture("board", (x1 + 18, y2 - 24, x2 - 18, y2 - 18), space))
    for row in range(4):
        for column in range(4):
            cx = ux1 + (column + 1) * (ux2 - ux1) // 5
            cy = uy1 + (row + 1) * (uy2 - uy1) // 5
            target.append(Furniture("student_desk", (cx - 13, cy - 9, cx + 13, cy + 9), space))


def add_shelves(
    target: list[Furniture],
    space: str,
    bounds: tuple[int, int, int, int],
    door_side: str,
) -> None:
    x1, y1, x2, y2 = bounds
    margin = 28
    if door_side in {"left", "right"}:
        clear_x1 = x1 + (70 if door_side == "left" else margin)
        clear_x2 = x2 - (70 if door_side == "right" else margin)
        for index in range(4):
            x = clear_x1 + (index + 1) * (clear_x2 - clear_x1) // 5
            target.append(Furniture("shelf", (x - 6, y1 + margin, x + 6, y2 - margin), space))
    else:
        clear_y1 = y1 + (70 if door_side == "top" else margin)
        clear_y2 = y2 - (70 if door_side == "bottom" else margin)
        for index in range(4):
            y = clear_y1 + (index + 1) * (clear_y2 - clear_y1) // 5
            target.append(Furniture("shelf", (x1 + margin, y - 6, x2 - margin, y + 6), space))


def add_lab_furniture(
    target: list[Furniture],
    space: str,
    bounds: tuple[int, int, int, int],
    door_side: str,
) -> None:
    x1, y1, x2, y2 = bounds
    margin = 26
    if door_side in {"top", "bottom"}:
        start = y1 + (70 if door_side == "top" else margin)
        end = y2 - (70 if door_side == "bottom" else margin)
        count = 2 if end - start >= 66 else 1
        for index in range(count):
            y = start + (index + 1) * (end - start) // (count + 1)
            target.append(Furniture("lab_bench", (x1 + margin, y - 10, x2 - margin, y + 10), space))
    else:
        start = x1 + (70 if door_side == "left" else margin)
        end = x2 - (70 if door_side == "right" else margin)
        count = 2 if end - start >= 66 else 1
        for index in range(count):
            x = start + (index + 1) * (end - start) // (count + 1)
            target.append(Furniture("lab_bench", (x - 10, y1 + margin, x + 10, y2 - margin), space))


def add_retail_furniture(
    target: list[Furniture],
    space: str,
    bounds: tuple[int, int, int, int],
    door_side: str,
) -> None:
    x1, y1, x2, y2 = bounds
    if door_side == "bottom":
        target.extend(
            [
                Furniture("shelf", (x1 + 20, y1 + 22, x2 - 20, y1 + 34), space),
                Furniture("shelf", (x1 + 26, y1 + 62, x2 - 26, y1 + 74), space),
                Furniture("counter", (x2 - 70, y2 - 76, x2 - 24, y2 - 58), space),
            ]
        )
    else:
        target.extend(
            [
                Furniture("shelf", (x1 + 20, y2 - 34, x2 - 20, y2 - 22), space),
                Furniture("shelf", (x1 + 26, y2 - 74, x2 - 26, y2 - 62), space),
                Furniture("counter", (x1 + 24, y1 + 58, x1 + 70, y1 + 76), space),
            ]
        )


def make_linear_residential() -> Floorplan:
    outline = [
        (300, 160), (1300, 160), (1300, 390), (1440, 390),
        (1440, 590), (1300, 590), (1300, 820), (300, 820),
        (300, 590), (160, 590), (160, 390), (300, 390),
    ]
    walls = polygon_walls(outline) + [
        wall(300, 440, 1300, 440),
        wall(300, 540, 1300, 540),
        wall(300, 390, 300, 590),
        wall(1300, 390, 1300, 590),
    ]
    xs = [300, 550, 800, 1050, 1300]
    for x in xs[1:-1]:
        walls.extend([wall(x, 160, x, 440), wall(x, 540, x, 820)])
    rooms: list[Room] = [
        rect_room("MAIN CORRIDOR", 300, 440, 1300, 540, "corridor", True, (730, 505)),
        rect_room("WEST EXIT STAIR", 160, 390, 300, 590, "stair"),
        rect_room("EAST EXIT STAIR", 1300, 390, 1440, 590, "stair"),
    ]
    doors: list[Door] = [
        door(300, 490, "vertical", -1, 56, space_a="WEST EXIT STAIR", space_b="MAIN CORRIDOR", swing_space="WEST EXIT STAIR"),
        door(1300, 490, "vertical", 1, 56, space_a="MAIN CORRIDOR", space_b="EAST EXIT STAIR", swing_space="EAST EXIT STAIR"),
    ]
    furniture: list[Furniture] = []
    for index, (a, b) in enumerate(zip(xs, xs[1:]), start=1):
        top = f"UNIT {index:02d}"
        bottom = f"UNIT {index + 4:02d}"
        rooms.extend(
            [
                rect_room(top, a, 160, b, 440),
                rect_room(bottom, a, 540, b, 820),
            ]
        )
        doors.extend(
            [
                door((a + b) // 2, 440, "horizontal", -1, 40, space_a=top, space_b="MAIN CORRIDOR", swing_space=top),
                door((a + b) // 2, 540, "horizontal", 1, 40, space_a="MAIN CORRIDOR", space_b=bottom, swing_space=bottom),
            ]
        )
        add_bedroom_furniture(furniture, top, (a, 160, b, 440), "top")
        add_bedroom_furniture(furniture, bottom, (a, 540, b, 820), "bottom")
    stairs = [
        Stair((175, 410), (235, 570), "UP / EXIT", "WEST EXIT STAIR"),
        Stair((1365, 410), (1425, 570), "UP / EXIT", "EAST EXIT STAIR"),
    ]
    return Floorplan(
        "sample_floorplan.png",
        "RESIDENTIAL UNIT FLOOR PLAN",
        walls,
        doors,
        rooms,
        stairs,
        furniture,
        [160, 300, 550, 800, 1050, 1300, 1440],
        [160, 390, 440, 540, 590, 820],
        2500,
    )


def make_office_u() -> Floorplan:
    outline = [
        (160, 160), (1440, 160), (1440, 820), (1040, 820),
        (1040, 460), (560, 460), (560, 820), (160, 820),
    ]
    corridor_points = [
        (160, 360), (1440, 360), (1440, 460), (1140, 460),
        (1140, 820), (1040, 820), (1040, 460), (560, 460),
        (560, 820), (460, 820), (460, 460), (160, 460),
    ]
    walls = polygon_walls(outline) + [
        wall(160, 360, 1440, 360),
        wall(160, 460, 460, 460),
        wall(1140, 460, 1440, 460),
    ]
    top_xs = [160, 300, 520, 740, 960, 1180, 1300, 1440]
    for x in top_xs[1:-1]:
        walls.append(wall(x, 160, x, 360))
    walls.extend(
        [
            wall(460, 460, 460, 820),
            wall(1140, 460, 1140, 820),
            wall(160, 640, 460, 640),
            wall(1140, 640, 1440, 640),
        ]
    )
    rooms: list[Room] = [
        poly_room("U-SHAPED MAIN CORRIDOR", corridor_points, "corridor", True, (720, 425)),
        rect_room("WEST EXIT STAIR", 160, 160, 300, 360, "stair"),
        rect_room("EAST EXIT STAIR", 1300, 160, 1440, 360, "stair"),
    ]
    doors: list[Door] = [
        door(230, 360, "horizontal", -1, 56, space_a="WEST EXIT STAIR", space_b="U-SHAPED MAIN CORRIDOR", swing_space="WEST EXIT STAIR"),
        door(1370, 360, "horizontal", -1, 56, space_a="EAST EXIT STAIR", space_b="U-SHAPED MAIN CORRIDOR", swing_space="EAST EXIT STAIR"),
    ]
    furniture: list[Furniture] = []
    top_labels = ["MEETING 01", "OPEN OFFICE 01", "OPEN OFFICE 02", "PROJECT ROOM", "OPEN OFFICE 03"]
    for label, (a, b) in zip(top_labels, zip(top_xs[1:-2], top_xs[2:-1])):
        rooms.append(rect_room(label, a, 160, b, 360))
        doors.append(door((a + b) // 2, 360, "horizontal", -1, 40, space_a=label, space_b="U-SHAPED MAIN CORRIDOR", swing_space=label))
        add_office_furniture(furniture, label, (a, 160, b, 360), "bottom")
    leg_specs = [
        ("OFFICE 01", (160, 460, 460, 640), "right", 460, 550, -1),
        ("OFFICE 02", (160, 640, 460, 820), "right", 460, 730, -1),
        ("OFFICE 03", (1140, 460, 1440, 640), "left", 1140, 550, 1),
        ("OFFICE 04", (1140, 640, 1440, 820), "left", 1140, 730, 1),
    ]
    for label, bounds, side, x, y, swing in leg_specs:
        rooms.append(rect_room(label, *bounds))
        doors.append(door(x, y, "vertical", swing, 40, space_a=label, space_b="U-SHAPED MAIN CORRIDOR", swing_space=label))
        add_office_furniture(furniture, label, bounds, side)
    stairs = [
        Stair((185, 175), (275, 295), "UP / EXIT", "WEST EXIT STAIR"),
        Stair((1325, 175), (1415, 295), "UP / EXIT", "EAST EXIT STAIR"),
    ]
    return Floorplan(
        "office.png",
        "U-SHAPED OFFICE FLOOR PLAN",
        walls,
        doors,
        rooms,
        stairs,
        furniture,
        [160, 300, 460, 560, 800, 1040, 1140, 1300, 1440],
        [160, 360, 460, 640, 820],
        2500,
    )


def make_school_h() -> Floorplan:
    outline = [
        (160, 160), (580, 160), (580, 400), (1020, 400),
        (1020, 160), (1440, 160), (1440, 820), (1020, 820),
        (1020, 580), (580, 580), (580, 820), (160, 820),
    ]
    corridor_points = [
        (480, 160), (580, 160), (580, 400), (1020, 400),
        (1020, 160), (1120, 160), (1120, 820), (1020, 820),
        (1020, 580), (580, 580), (580, 820), (480, 820),
    ]
    walls = polygon_walls(outline) + [
        wall(480, 160, 480, 820),
        wall(1120, 160, 1120, 820),
        wall(160, 380, 480, 380),
        wall(160, 600, 480, 600),
        wall(1120, 380, 1440, 380),
        wall(1120, 600, 1440, 600),
    ]
    rooms: list[Room] = [
        poly_room("H-SHAPED SCHOOL CORRIDOR", corridor_points, "corridor", True, (750, 500)),
        rect_room("CLASSROOM 01", 160, 160, 480, 380),
        rect_room("WEST EXIT STAIR", 160, 380, 480, 600, "stair"),
        rect_room("CLASSROOM 02", 160, 600, 480, 820),
        rect_room("CLASSROOM 03", 1120, 160, 1440, 380),
        rect_room("EAST EXIT STAIR", 1120, 380, 1440, 600, "stair"),
        rect_room("CLASSROOM 04", 1120, 600, 1440, 820),
    ]
    doors = [
        door(480, 270, "vertical", -1, 44, space_a="CLASSROOM 01", space_b="H-SHAPED SCHOOL CORRIDOR", swing_space="CLASSROOM 01"),
        door(480, 490, "vertical", -1, 60, space_a="WEST EXIT STAIR", space_b="H-SHAPED SCHOOL CORRIDOR", swing_space="WEST EXIT STAIR"),
        door(480, 710, "vertical", -1, 44, space_a="CLASSROOM 02", space_b="H-SHAPED SCHOOL CORRIDOR", swing_space="CLASSROOM 02"),
        door(1120, 270, "vertical", 1, 44, space_a="H-SHAPED SCHOOL CORRIDOR", space_b="CLASSROOM 03", swing_space="CLASSROOM 03"),
        door(1120, 490, "vertical", 1, 60, space_a="H-SHAPED SCHOOL CORRIDOR", space_b="EAST EXIT STAIR", swing_space="EAST EXIT STAIR"),
        door(1120, 710, "vertical", 1, 44, space_a="H-SHAPED SCHOOL CORRIDOR", space_b="CLASSROOM 04", swing_space="CLASSROOM 04"),
    ]
    furniture: list[Furniture] = []
    add_classroom_furniture(furniture, "CLASSROOM 01", (160, 160, 480, 380), "right")
    add_classroom_furniture(furniture, "CLASSROOM 02", (160, 600, 480, 820), "right")
    add_classroom_furniture(furniture, "CLASSROOM 03", (1120, 160, 1440, 380), "left")
    add_classroom_furniture(furniture, "CLASSROOM 04", (1120, 600, 1440, 820), "left")
    stairs = [
        Stair((190, 400), (300, 580), "UP / EXIT", "WEST EXIT STAIR"),
        Stair((1300, 400), (1410, 580), "UP / EXIT", "EAST EXIT STAIR"),
    ]
    return Floorplan(
        "classrooms.png",
        "H-SHAPED SCHOOL FLOOR PLAN",
        walls,
        doors,
        rooms,
        stairs,
        furniture,
        [160, 480, 580, 800, 1020, 1120, 1440],
        [160, 380, 400, 580, 600, 820],
        2500,
    )


def make_t_facility(
    name: str,
    title: str,
    laboratory: bool = False,
) -> Floorplan:
    outline = [
        (160, 140), (1440, 140), (1440, 580), (1000, 580),
        (1000, 840), (600, 840), (600, 580), (160, 580),
    ]
    corridor_points = [
        (160, 310), (1440, 310), (1440, 410), (850, 410),
        (850, 840), (750, 840), (750, 410), (160, 410),
    ]
    walls = polygon_walls(outline) + [
        wall(160, 310, 1440, 310),
        wall(160, 410, 750, 410),
        wall(850, 410, 1440, 410),
        wall(750, 410, 750, 840),
        wall(850, 410, 850, 840),
    ]
    north_xs = [160, 300, 550, 800, 1050, 1300, 1440]
    for x in north_xs[1:-1]:
        walls.append(wall(x, 140, x, 310))
    for x in (380, 600, 1000, 1220):
        walls.append(wall(x, 410, x, 580))
    walls.extend(
        [
            wall(600, 580, 750, 580),
            wall(850, 580, 1000, 580),
            wall(600, 710, 750, 710),
            wall(850, 710, 1000, 710),
        ]
    )
    corridor_name = "T-SHAPED LAB CORRIDOR" if laboratory else "T-SHAPED CLINICAL CORRIDOR"
    rooms: list[Room] = [
        poly_room(corridor_name, corridor_points, "corridor", True, (700, 375)),
        rect_room("WEST EXIT STAIR", 160, 140, 300, 310, "stair"),
        rect_room("EAST EXIT STAIR", 1300, 140, 1440, 310, "stair"),
    ]
    doors: list[Door] = [
        door(230, 310, "horizontal", -1, 56, space_a="WEST EXIT STAIR", space_b=corridor_name, swing_space="WEST EXIT STAIR"),
        door(1370, 310, "horizontal", -1, 56, space_a="EAST EXIT STAIR", space_b=corridor_name, swing_space="EAST EXIT STAIR"),
    ]
    furniture: list[Furniture] = []
    north_labels = (
        ["CHEM LAB", "INSTRUMENT LAB", "CLEAN LAB", "BIO LAB"]
        if laboratory
        else ["PATIENT 01", "PATIENT 02", "PATIENT 03", "PATIENT 04"]
    )
    north_ranges = list(zip(north_xs[1:-2], north_xs[2:-1]))
    for label, (a, b) in zip(north_labels, north_ranges):
        rooms.append(rect_room(label, a, 140, b, 310))
        doors.append(door((a + b) // 2, 310, "horizontal", -1, 42, space_a=label, space_b=corridor_name, swing_space=label))
        if laboratory:
            add_lab_furniture(furniture, label, (a, 140, b, 310), "bottom")
        else:
            add_bedroom_furniture(furniture, label, (a, 140, b, 310), "top")
    south_specs = [
        (("PREP 01" if laboratory else "EXAM 01"), (160, 410, 380, 580)),
        (("PREP 02" if laboratory else "EXAM 02"), (380, 410, 600, 580)),
        (("OFFICE" if laboratory else "EXAM 03"), (1000, 410, 1220, 580)),
        (("STORAGE" if laboratory else "EXAM 04"), (1220, 410, 1440, 580)),
    ]
    for label, bounds in south_specs:
        rooms.append(rect_room(label, *bounds))
        doors.append(door((bounds[0] + bounds[2]) // 2, 410, "horizontal", 1, 42, space_a=corridor_name, space_b=label, swing_space=label))
        if laboratory:
            add_lab_furniture(furniture, label, bounds, "top")
        else:
            add_office_furniture(furniture, label, bounds, "top")
    stem_specs = [
        (("SAMPLE 01" if laboratory else "NURSE 01"), (600, 580, 750, 710), "right", 750, 645, -1),
        (("SAMPLE 02" if laboratory else "NURSE 02"), (850, 580, 1000, 710), "left", 850, 645, 1),
        (("COLD ROOM" if laboratory else "TREATMENT 01"), (600, 710, 750, 840), "right", 750, 775, -1),
        (("UTILITY" if laboratory else "TREATMENT 02"), (850, 710, 1000, 840), "left", 850, 775, 1),
    ]
    for label, bounds, side, x, y, swing in stem_specs:
        rooms.append(rect_room(label, *bounds))
        doors.append(door(x, y, "vertical", swing, 40, space_a=label, space_b=corridor_name, swing_space=label))
        if laboratory:
            add_lab_furniture(furniture, label, bounds, side)
        else:
            add_office_furniture(furniture, label, bounds, side)
    stairs = [
        Stair((180, 150), (275, 245), "UP / EXIT", "WEST EXIT STAIR"),
        Stair((1325, 150), (1420, 245), "UP / EXIT", "EAST EXIT STAIR"),
    ]
    return Floorplan(
        name,
        title,
        walls,
        doors,
        rooms,
        stairs,
        furniture,
        [160, 300, 600, 750, 850, 1000, 1300, 1440],
        [140, 310, 410, 580, 710, 840],
        2500,
    )


def make_retail_plan() -> Floorplan:
    left, top, right, bottom = 140, 160, 1460, 820
    walls = rect_walls(left, top, right, bottom) + [
        wall(left, 390, right, 390),
        wall(left, 590, right, 590),
    ]
    xs = [140, 360, 580, 800, 1020, 1240, 1460]
    for x in xs[1:-1]:
        walls.extend([wall(x, top, x, 390), wall(x, 590, x, bottom)])
    rooms: list[Room] = [
        rect_room("CENTRAL MALL CONCOURSE", left, 390, right, 590, "corridor", True, (660, 505))
    ]
    doors: list[Door] = [
        door(left, 490, "vertical", -1, 72, space_a="OUTSIDE", space_b="CENTRAL MALL CONCOURSE", swing_space="OUTSIDE"),
        door(right, 490, "vertical", 1, 72, space_a="CENTRAL MALL CONCOURSE", space_b="OUTSIDE", swing_space="OUTSIDE"),
    ]
    furniture: list[Furniture] = []
    for index, (a, b) in enumerate(zip(xs, xs[1:]), start=1):
        north = f"SHOP N{index:02d}"
        south = f"SHOP S{index:02d}"
        rooms.extend(
            [
                rect_room(north, a, top, b, 390),
                rect_room(south, a, 590, b, bottom),
            ]
        )
        doors.extend(
            [
                door((a + b) // 2, 390, "horizontal", -1, 84, kind="opening", space_a=north, space_b="CENTRAL MALL CONCOURSE"),
                door((a + b) // 2, 590, "horizontal", 1, 84, kind="opening", space_a="CENTRAL MALL CONCOURSE", space_b=south),
            ]
        )
        add_retail_furniture(furniture, north, (a, top, b, 390), "bottom")
        add_retail_furniture(furniture, south, (a, 590, b, bottom), "top")
    return Floorplan(
        "retail.png",
        "RETAIL MALL FLOOR PLAN",
        walls,
        doors,
        rooms,
        [],
        furniture,
        xs,
        [top, 390, 590, bottom],
        5000,
    )


def make_warehouse_plan() -> Floorplan:
    outline = [
        (140, 200), (300, 200), (300, 140), (1300, 140),
        (1300, 200), (1460, 200), (1460, 820), (140, 820),
    ]
    high_bay_points = [
        (140, 200), (300, 200), (300, 140), (1300, 140),
        (1300, 200), (1460, 200), (1460, 620), (140, 620),
    ]
    walls = polygon_walls(outline) + [
        wall(140, 620, 1460, 620),
        wall(140, 700, 1460, 700),
    ]
    xs = [140, 360, 580, 800, 1020, 1240, 1460]
    for x in xs[1:-1]:
        walls.append(wall(x, 700, x, 820))
    rooms: list[Room] = [
        poly_room("HIGH BAY STORAGE", high_bay_points, "hall", False, (650, 235)),
        rect_room("SERVICE CORRIDOR", 140, 620, 1460, 700, "corridor", True, (690, 675)),
    ]
    doors: list[Door] = [
        door(140, 410, "vertical", -1, 120, kind="opening", space_a="OUTSIDE", space_b="HIGH BAY STORAGE"),
        door(1460, 410, "vertical", 1, 120, kind="opening", space_a="HIGH BAY STORAGE", space_b="OUTSIDE"),
        door(800, 620, "horizontal", 1, 120, kind="opening", space_a="HIGH BAY STORAGE", space_b="SERVICE CORRIDOR"),
    ]
    furniture: list[Furniture] = []
    for row in range(5):
        y = 250 + row * 68
        furniture.append(Furniture("warehouse_rack", (220, y, 1380, y + 18), "HIGH BAY STORAGE"))
    for index, (a, b) in enumerate(zip(xs, xs[1:]), start=1):
        label = f"SERVICE {index:02d}"
        bounds = (a, 700, b, 820)
        rooms.append(rect_room(label, *bounds))
        doors.append(door((a + b) // 2, 700, "horizontal", 1, 40, space_a="SERVICE CORRIDOR", space_b=label, swing_space=label))
        add_office_furniture(furniture, label, bounds, "top")
    return Floorplan(
        "warehouse.png",
        "DISTRIBUTION WAREHOUSE PLAN",
        walls,
        doors,
        rooms,
        [],
        furniture,
        [140, 300, 580, 800, 1020, 1300, 1460],
        [140, 200, 620, 700, 820],
        2000,
    )


def make_hotel_l() -> Floorplan:
    outline = [
        (140, 160), (1460, 160), (1460, 460),
        (760, 460), (760, 840), (140, 840),
    ]
    corridor_points = [
        (140, 360), (1460, 360), (1460, 460), (480, 460),
        (480, 840), (380, 840), (380, 460), (140, 460),
    ]
    walls = polygon_walls(outline) + [
        wall(140, 360, 1460, 360),
        wall(140, 460, 380, 460),
        wall(480, 460, 760, 460),
        wall(380, 460, 380, 840),
        wall(480, 460, 480, 840),
        wall(140, 650, 380, 650),
        wall(480, 650, 760, 650),
    ]
    xs = [140, 360, 580, 800, 1020, 1240, 1460]
    for x in xs[1:-1]:
        walls.append(wall(x, 160, x, 360))
    corridor_name = "L-SHAPED HOTEL CORRIDOR"
    rooms: list[Room] = [
        poly_room(corridor_name, corridor_points, "corridor", True, (790, 425)),
        rect_room("NORTH EXIT STAIR", 1240, 160, 1460, 360, "stair"),
        rect_room("SOUTH EXIT STAIR", 140, 650, 380, 840, "stair"),
    ]
    doors: list[Door] = [
        door(1350, 360, "horizontal", -1, 60, space_a="NORTH EXIT STAIR", space_b=corridor_name, swing_space="NORTH EXIT STAIR"),
        door(380, 745, "vertical", -1, 60, space_a="SOUTH EXIT STAIR", space_b=corridor_name, swing_space="SOUTH EXIT STAIR"),
    ]
    furniture: list[Furniture] = []
    for index, (a, b) in enumerate(zip(xs[:-2], xs[1:-1]), start=1):
        label = f"GUEST ROOM {index:02d}"
        bounds = (a, 160, b, 360)
        rooms.append(rect_room(label, *bounds))
        doors.append(door((a + b) // 2, 360, "horizontal", -1, 40, space_a=label, space_b=corridor_name, swing_space=label))
        add_bedroom_furniture(furniture, label, bounds, "top")
    leg_specs = [
        ("GUEST ROOM 06", (140, 460, 380, 650), "left", 380, 555, -1),
        ("GUEST ROOM 07", (480, 460, 760, 650), "right", 480, 555, 1),
        ("GUEST ROOM 08", (480, 650, 760, 840), "right", 480, 745, 1),
    ]
    for label, bounds, anchor, x, y, swing in leg_specs:
        rooms.append(rect_room(label, *bounds))
        doors.append(door(x, y, "vertical", swing, 40, space_a=label, space_b=corridor_name, swing_space=label))
        add_bedroom_furniture(furniture, label, bounds, anchor)
    stairs = [
        Stair((1290, 175), (1410, 285), "UP / EXIT", "NORTH EXIT STAIR"),
        Stair((175, 675), (285, 820), "UP / EXIT", "SOUTH EXIT STAIR"),
    ]
    return Floorplan(
        "hotel.png",
        "L-SHAPED HOTEL FLOOR PLAN",
        walls,
        doors,
        rooms,
        stairs,
        furniture,
        [140, 380, 480, 800, 1240, 1460],
        [160, 360, 460, 650, 840],
        2500,
    )


def make_library_u() -> Floorplan:
    outline = [
        (140, 160), (1460, 160), (1460, 840), (1000, 840),
        (1000, 460), (600, 460), (600, 840), (140, 840),
    ]
    corridor_points = [
        (140, 360), (1460, 360), (1460, 460), (1100, 460),
        (1100, 840), (1000, 840), (1000, 460), (600, 460),
        (600, 840), (500, 840), (500, 460), (140, 460),
    ]
    walls = polygon_walls(outline) + [
        wall(140, 360, 1460, 360),
        wall(140, 460, 500, 460),
        wall(1100, 460, 1460, 460),
        wall(500, 460, 500, 840),
        wall(1100, 460, 1100, 840),
        wall(140, 650, 500, 650),
        wall(1100, 650, 1460, 650),
    ]
    top_xs = [140, 420, 700, 900, 1180, 1460]
    for x in top_xs[1:-1]:
        walls.append(wall(x, 160, x, 360))
    corridor_name = "PUBLIC LIBRARY CIRCULATION"
    rooms: list[Room] = [
        poly_room(corridor_name, corridor_points, "corridor", True, (700, 425)),
        rect_room("READING 01", 140, 160, 420, 360),
        rect_room("STACKS 01", 420, 160, 700, 360),
        rect_room("CORE STAIR", 700, 160, 900, 360, "stair"),
        rect_room("STACKS 02", 900, 160, 1180, 360),
        rect_room("READING 02", 1180, 160, 1460, 360),
        rect_room("STACKS 03", 140, 460, 500, 650),
        rect_room("READING 03", 140, 650, 500, 840),
        rect_room("STACKS 04", 1100, 460, 1460, 650),
        rect_room("READING 04", 1100, 650, 1460, 840),
    ]
    doors: list[Door] = [
        door(280, 360, "horizontal", -1, 80, kind="opening", space_a="READING 01", space_b=corridor_name),
        door(560, 360, "horizontal", -1, 80, kind="opening", space_a="STACKS 01", space_b=corridor_name),
        door(800, 360, "horizontal", -1, 60, space_a="CORE STAIR", space_b=corridor_name, swing_space="CORE STAIR"),
        door(1040, 360, "horizontal", -1, 80, kind="opening", space_a="STACKS 02", space_b=corridor_name),
        door(1320, 360, "horizontal", -1, 80, kind="opening", space_a="READING 02", space_b=corridor_name),
        door(500, 555, "vertical", -1, 80, kind="opening", space_a="STACKS 03", space_b=corridor_name),
        door(500, 745, "vertical", -1, 80, kind="opening", space_a="READING 03", space_b=corridor_name),
        door(1100, 555, "vertical", 1, 80, kind="opening", space_a=corridor_name, space_b="STACKS 04"),
        door(1100, 745, "vertical", 1, 80, kind="opening", space_a=corridor_name, space_b="READING 04"),
        door(550, 840, "horizontal", 1, 64, space_a=corridor_name, space_b="OUTSIDE", swing_space="OUTSIDE"),
        door(1050, 840, "horizontal", 1, 64, space_a=corridor_name, space_b="OUTSIDE", swing_space="OUTSIDE"),
    ]
    furniture: list[Furniture] = []
    for label, bounds, side in [
        ("STACKS 01", (420, 160, 700, 360), "bottom"),
        ("STACKS 02", (900, 160, 1180, 360), "bottom"),
        ("STACKS 03", (140, 460, 500, 650), "right"),
        ("STACKS 04", (1100, 460, 1460, 650), "left"),
    ]:
        add_shelves(furniture, label, bounds, side)
    for label, bounds in [
        ("READING 01", (140, 160, 420, 360)),
        ("READING 02", (1180, 160, 1460, 360)),
        ("READING 03", (140, 650, 500, 840)),
        ("READING 04", (1100, 650, 1460, 840)),
    ]:
        x1, y1, x2, y2 = bounds
        for row in range(2):
            for column in range(2):
                cx = x1 + (column + 1) * (x2 - x1) // 3
                cy = y1 + (row + 1) * (y2 - y1) // 3
                furniture.append(Furniture("reading_table", (cx - 32, cy - 18, cx + 32, cy + 18), label))
    stairs = [Stair((735, 175), (865, 285), "UP / EXIT", "CORE STAIR")]
    return Floorplan(
        "library.png",
        "U-SHAPED PUBLIC LIBRARY PLAN",
        walls,
        doors,
        rooms,
        stairs,
        furniture,
        [140, 420, 500, 600, 700, 900, 1000, 1100, 1180, 1460],
        [160, 360, 460, 650, 840],
        2500,
    )


def make_community_cross() -> Floorplan:
    outline = [
        (500, 120), (1100, 120), (1100, 260), (1460, 260),
        (1460, 760), (1100, 760), (1100, 880), (500, 880),
        (500, 760), (140, 760), (140, 260), (500, 260),
    ]
    corridor_points = [
        (750, 120), (850, 120), (850, 440), (1460, 440),
        (1460, 580), (850, 580), (850, 880), (750, 880),
        (750, 580), (140, 580), (140, 440), (750, 440),
    ]
    walls = polygon_walls(outline) + [
        wall(140, 440, 750, 440),
        wall(850, 440, 1460, 440),
        wall(140, 580, 750, 580),
        wall(850, 580, 1460, 580),
        wall(750, 120, 750, 440),
        wall(850, 120, 850, 440),
        wall(750, 580, 750, 880),
        wall(850, 580, 850, 880),
        wall(500, 260, 500, 440),
        wall(1100, 260, 1100, 440),
        wall(500, 580, 500, 760),
        wall(1100, 580, 1100, 760),
    ]
    rooms: list[Room] = [
        poly_room("CROSS-SHAPED MAIN LOBBY", corridor_points, "corridor", True, (690, 525)),
        rect_room("WEST STUDIO", 140, 260, 500, 440),
        rect_room("WEST MULTI ROOM", 140, 580, 500, 760),
        rect_room("EAST STUDIO", 1100, 260, 1460, 440),
        rect_room("EAST MULTI ROOM", 1100, 580, 1460, 760),
        rect_room("NORTH MEETING", 500, 120, 750, 440),
        rect_room("NORTH OFFICE", 850, 120, 1100, 440),
        rect_room("SOUTH LOUNGE", 500, 580, 750, 880),
        rect_room("SOUTH MEETING", 850, 580, 1100, 880),
    ]
    doors = [
        door(320, 440, "horizontal", -1, 56, space_a="WEST STUDIO", space_b="CROSS-SHAPED MAIN LOBBY", swing_space="WEST STUDIO"),
        door(320, 580, "horizontal", 1, 56, space_a="CROSS-SHAPED MAIN LOBBY", space_b="WEST MULTI ROOM", swing_space="WEST MULTI ROOM"),
        door(1280, 440, "horizontal", -1, 56, space_a="EAST STUDIO", space_b="CROSS-SHAPED MAIN LOBBY", swing_space="EAST STUDIO"),
        door(1280, 580, "horizontal", 1, 56, space_a="CROSS-SHAPED MAIN LOBBY", space_b="EAST MULTI ROOM", swing_space="EAST MULTI ROOM"),
        door(750, 280, "vertical", -1, 48, space_a="NORTH MEETING", space_b="CROSS-SHAPED MAIN LOBBY", swing_space="NORTH MEETING"),
        door(850, 280, "vertical", 1, 48, space_a="CROSS-SHAPED MAIN LOBBY", space_b="NORTH OFFICE", swing_space="NORTH OFFICE"),
        door(750, 730, "vertical", -1, 48, space_a="SOUTH LOUNGE", space_b="CROSS-SHAPED MAIN LOBBY", swing_space="SOUTH LOUNGE"),
        door(850, 730, "vertical", 1, 48, space_a="CROSS-SHAPED MAIN LOBBY", space_b="SOUTH MEETING", swing_space="SOUTH MEETING"),
        door(140, 510, "vertical", -1, 72, space_a="OUTSIDE", space_b="CROSS-SHAPED MAIN LOBBY", swing_space="OUTSIDE"),
        door(1460, 510, "vertical", 1, 72, space_a="CROSS-SHAPED MAIN LOBBY", space_b="OUTSIDE", swing_space="OUTSIDE"),
        door(800, 120, "horizontal", -1, 72, space_a="OUTSIDE", space_b="CROSS-SHAPED MAIN LOBBY", swing_space="OUTSIDE"),
        door(800, 880, "horizontal", 1, 72, space_a="CROSS-SHAPED MAIN LOBBY", space_b="OUTSIDE", swing_space="OUTSIDE"),
    ]
    furniture: list[Furniture] = []
    for label, bounds, side in [
        ("WEST STUDIO", (140, 260, 500, 440), "bottom"),
        ("WEST MULTI ROOM", (140, 580, 500, 760), "top"),
        ("EAST STUDIO", (1100, 260, 1460, 440), "bottom"),
        ("EAST MULTI ROOM", (1100, 580, 1460, 760), "top"),
        ("NORTH MEETING", (500, 120, 750, 440), "right"),
        ("NORTH OFFICE", (850, 120, 1100, 440), "left"),
        ("SOUTH LOUNGE", (500, 580, 750, 880), "right"),
        ("SOUTH MEETING", (850, 580, 1100, 880), "left"),
    ]:
        add_office_furniture(furniture, label, bounds, side)
    return Floorplan(
        "community_center.png",
        "COMMUNITY ARTS CENTER PLAN",
        walls,
        doors,
        rooms,
        [],
        furniture,
        [140, 500, 750, 850, 1100, 1460],
        [120, 260, 440, 580, 760, 880],
        2500,
    )


def specs() -> list[Floorplan]:
    return [
        make_linear_residential(),
        make_office_u(),
        make_school_h(),
        make_t_facility("hospital.png", "T-SHAPED MEDICAL FLOOR PLAN"),
        make_retail_plan(),
        make_warehouse_plan(),
        make_hotel_l(),
        make_library_u(),
        make_t_facility("laboratory.png", "T-SHAPED RESEARCH LAB PLAN", True),
        make_community_cross(),
    ]


def rectangles_overlap(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
    clearance: int = 0,
) -> bool:
    return not (
        first[2] + clearance <= second[0]
        or first[0] - clearance >= second[2]
        or first[3] + clearance <= second[1]
        or first[1] - clearance >= second[3]
    )


def door_swing_box(item: Door) -> tuple[int, int, int, int]:
    x, y = item.center
    half = item.width // 2
    if item.orientation == "horizontal":
        return (
            x - half,
            min(y, y + item.swing * item.width),
            x + half,
            max(y, y + item.swing * item.width),
        )
    return (
        min(x, x + item.swing * item.width),
        y - half,
        max(x, x + item.swing * item.width),
        y + half,
    )


def point_in_room(space: Room, point: tuple[int, int], strict: bool = False) -> bool:
    contour = np.asarray(space.points, dtype=np.int32)
    result = cv2.pointPolygonTest(contour, point, False)
    return result > 0 if strict else result >= 0


def wall_contains_door(candidate: Wall, item: Door) -> bool:
    x, y = item.center
    half = item.width // 2
    if item.orientation == candidate.orientation == "horizontal":
        low, high = sorted((candidate.start[0], candidate.end[0]))
        return candidate.start[1] == y and low <= x - half and x + half <= high
    if item.orientation == candidate.orientation == "vertical":
        low, high = sorted((candidate.start[1], candidate.end[1]))
        return candidate.start[0] == x and low <= y - half and y + half <= high
    return False


def edge_covered_by_walls(
    walls: list[Wall],
    start: tuple[int, int],
    end: tuple[int, int],
) -> bool:
    horizontal = start[1] == end[1]
    fixed = start[1] if horizontal else start[0]
    target_start, target_end = sorted(
        (start[0], end[0]) if horizontal else (start[1], end[1])
    )
    intervals: list[tuple[int, int]] = []
    for item in walls:
        if horizontal and item.orientation == "horizontal" and item.start[1] == fixed:
            intervals.append(tuple(sorted((item.start[0], item.end[0]))))
        elif not horizontal and item.orientation == "vertical" and item.start[0] == fixed:
            intervals.append(tuple(sorted((item.start[1], item.end[1]))))
    cursor = target_start
    for low, high in sorted(intervals):
        if high < cursor:
            continue
        if low > cursor:
            return False
        cursor = max(cursor, high)
        if cursor >= target_end:
            return True
    return False


def validate_plan(plan: Floorplan) -> None:
    """Reject disconnected, open, or physically colliding floorplans."""
    if plan.min_corridor_width_mm < 1200:
        raise ValueError(f"{plan.name}: corridor width is below 1200 mm")
    if plan.name == "classrooms.png" and plan.min_corridor_width_mm < 2400:
        raise ValueError(f"{plan.name}: double-loaded school corridor is below 2400 mm")

    space_map = {space.label: space for space in plan.rooms}
    if len(space_map) != len(plan.rooms):
        raise ValueError(f"{plan.name}: duplicate space labels")

    # Every enclosed room or stair must have four continuously modeled edges.
    for space in plan.rooms:
        if space.circulation:
            continue
        points = space.points
        for index, start in enumerate(points):
            end = points[(index + 1) % len(points)]
            if not edge_covered_by_walls(plan.walls, start, end):
                raise ValueError(
                    f"{plan.name}: {space.label} has an open edge {start}->{end}"
                )

    # Spaces may share boundaries, never floor area.
    occupancy = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    for space in plan.rooms:
        mask = np.zeros_like(occupancy)
        cv2.fillPoly(mask, [np.asarray(space.points, dtype=np.int32)], 1)
        mask = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8))
        if np.any((occupancy > 0) & (mask > 0)):
            raise ValueError(f"{plan.name}: {space.label} overlaps another space")
        occupancy = np.maximum(occupancy, mask)

    graph: dict[str, set[str]] = {name: set() for name in space_map}
    graph["OUTSIDE"] = set()
    swing_boxes: list[tuple[Door, tuple[int, int, int, int]]] = []
    for item in plan.doors:
        if not any(wall_contains_door(candidate, item) for candidate in plan.walls):
            raise ValueError(f"{plan.name}: door {item.center} is not fully supported by a wall")
        if item.kind == "door":
            swing_boxes.append((item, door_swing_box(item)))
        if not item.space_a or not item.space_b:
            # Backwards-compatible geometry-only validation for test fixtures.
            continue
        for name in (item.space_a, item.space_b):
            if name != "OUTSIDE" and name not in space_map:
                raise ValueError(f"{plan.name}: door {item.center} references unknown space {name}")

        x, y = item.center
        offset = 10
        sides = (
            ((x, y - offset), (x, y + offset))
            if item.orientation == "horizontal"
            else ((x - offset, y), (x + offset, y))
        )

        def occupies(name: str, point: tuple[int, int]) -> bool:
            return name != "OUTSIDE" and point_in_room(space_map[name], point, True)

        direct = occupies(item.space_a, sides[0]) and (
            occupies(item.space_b, sides[1]) if item.space_b != "OUTSIDE" else not any(
                point_in_room(space, sides[1], True) for space in plan.rooms
            )
        )
        reverse = occupies(item.space_a, sides[1]) and (
            occupies(item.space_b, sides[0]) if item.space_b != "OUTSIDE" else not any(
                point_in_room(space, sides[0], True) for space in plan.rooms
            )
        )
        if item.space_a == "OUTSIDE":
            direct = occupies(item.space_b, sides[1]) and not any(
                point_in_room(space, sides[0], True) for space in plan.rooms
            )
            reverse = occupies(item.space_b, sides[0]) and not any(
                point_in_room(space, sides[1], True) for space in plan.rooms
            )
        if not (direct or reverse):
            raise ValueError(
                f"{plan.name}: door {item.center} does not connect "
                f"{item.space_a} and {item.space_b}"
            )
        graph.setdefault(item.space_a, set()).add(item.space_b)
        graph.setdefault(item.space_b, set()).add(item.space_a)

    targets = {"OUTSIDE"} | {
        space.label for space in plan.rooms if space.kind == "stair"
    }
    for space in plan.rooms:
        if not graph.get(space.label):
            raise ValueError(f"{plan.name}: {space.label} has no usable doorway")
        queue = deque([space.label])
        visited = {space.label}
        reachable = False
        while queue:
            current = queue.popleft()
            if current in targets:
                reachable = True
                break
            for neighbor in graph.get(current, set()):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        if not reachable:
            raise ValueError(f"{plan.name}: {space.label} has no route to an exit")

    stair_boxes = [
        (*item.top_left, *item.bottom_right)
        for item in plan.stairs
    ]
    for item, swing_box in swing_boxes:
        for stair_box in stair_boxes:
            if rectangles_overlap(swing_box, stair_box, 4):
                raise ValueError(
                    f"{plan.name}: door {item.center} swing collides with stair run"
                )

    for item in plan.furniture:
        if item.space not in space_map:
            raise ValueError(f"{plan.name}: furniture references unknown space {item.space}")
        space = space_map[item.space]
        x1, y1, x2, y2 = item.bounds
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        if not all(point_in_room(space, point) for point in corners):
            raise ValueError(
                f"{plan.name}: {item.kind} lies outside {item.space}"
            )
        for door_item, swing_box in swing_boxes:
            if rectangles_overlap(item.bounds, swing_box, 8):
                raise ValueError(
                    f"{plan.name}: {item.kind} in {item.space} overlaps "
                    f"door {door_item.center} maneuvering area"
                )
        if any(rectangles_overlap(item.bounds, stair_box, 4) for stair_box in stair_boxes):
            raise ValueError(f"{plan.name}: {item.kind} overlaps a stair")

    for index, first in enumerate(plan.furniture):
        for second in plan.furniture[index + 1:]:
            if first.space == second.space and rectangles_overlap(first.bounds, second.bounds):
                raise ValueError(
                    f"{plan.name}: {first.kind} overlaps {second.kind} in {first.space}"
                )


def erase_door_gap(image: np.ndarray, item: Door, thickness: int) -> None:
    x, y = item.center
    half = item.width // 2
    if item.orientation == "horizontal":
        cv2.line(image, (x - half, y), (x + half, y), (255, 255, 255), thickness)
    else:
        cv2.line(image, (x, y - half), (x, y + half), (255, 255, 255), thickness)


def render_analysis(plan: Floorplan) -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), 255, dtype=np.uint8)
    for item in plan.walls:
        thickness = 16 if item.kind == "exterior" else 10
        cv2.line(image, item.start, item.end, (18, 18, 18), thickness, cv2.LINE_8)
    for item in plan.doors:
        erase_door_gap(image, item, 24)
    return cv2.resize(
        image,
        (WIDTH * RENDER_SCALE, HEIGHT * RENDER_SCALE),
        interpolation=cv2.INTER_NEAREST,
    )


def draw_wall(image: np.ndarray, item: Wall) -> None:
    thickness = 7 if item.kind == "exterior" else 4
    color = (32, 36, 34)
    cv2.line(image, item.start, item.end, color, thickness, cv2.LINE_AA)


def draw_door(image: np.ndarray, item: Door) -> None:
    erase_door_gap(image, item, 16)
    x, y = item.center
    half = item.width // 2
    color = (65, 72, 68)
    if item.kind == "opening":
        if item.orientation == "horizontal":
            cv2.line(image, (x - half, y - 5), (x - half, y + 5), color, 2)
            cv2.line(image, (x + half, y - 5), (x + half, y + 5), color, 2)
        else:
            cv2.line(image, (x - 5, y - half), (x + 5, y - half), color, 2)
            cv2.line(image, (x - 5, y + half), (x + 5, y + half), color, 2)
        return
    if item.orientation == "horizontal":
        hinge = (x - half if item.hinge < 0 else x + half, y)
        closed_angle = 0.0 if item.hinge < 0 else np.pi
        delta = item.swing * (-item.hinge) * np.pi / 2
    else:
        hinge = (x, y - half if item.hinge < 0 else y + half)
        closed_angle = np.pi / 2 if item.hinge < 0 else -np.pi / 2
        delta = item.swing * item.hinge * np.pi / 2
    open_angle = closed_angle + delta
    leaf_end = (
        hinge[0] + int(round(item.width * np.cos(open_angle))),
        hinge[1] + int(round(item.width * np.sin(open_angle))),
    )
    cv2.line(image, hinge, leaf_end, color, 2, cv2.LINE_AA)
    angles = np.linspace(closed_angle, open_angle, 32)
    arc = np.asarray(
        [
            (
                hinge[0] + int(round(item.width * np.cos(angle))),
                hinge[1] + int(round(item.width * np.sin(angle))),
            )
            for angle in angles
        ],
        dtype=np.int32,
    )
    cv2.polylines(image, [arc], False, color, 1, cv2.LINE_AA)


def draw_furniture(image: np.ndarray, item: Furniture) -> None:
    x1, y1, x2, y2 = item.bounds
    color = (145, 153, 149)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    if item.kind == "bed":
        if x2 - x1 > y2 - y1:
            pillow_x = x1 + 14 if item.rotation in (0, 90) else x2 - 14
            cv2.line(image, (pillow_x, y1), (pillow_x, y2), color, 1)
        else:
            pillow_y = y1 + 14 if item.rotation in (0, 90) else y2 - 14
            cv2.line(image, (x1, pillow_y), (x2, pillow_y), color, 1)
    elif item.kind in {"desk", "student_desk"}:
        cv2.circle(image, (cx, y2 + 5), 4, color, 1)
    elif item.kind in {"reading_table"}:
        for dx, dy in ((-18, -23), (18, -23), (-18, 23), (18, 23)):
            cv2.circle(image, (cx + dx, cy + dy), 4, color, 1)
    elif item.kind == "lab_bench":
        cv2.line(image, (x1 + 10, cy), (x2 - 10, cy), color, 1)
        cv2.circle(image, (x1 + 16, cy), 3, color, 1)
    elif item.kind in {"shelf", "warehouse_rack"}:
        if x2 - x1 > y2 - y1:
            for x in range(x1 + 24, x2, 36):
                cv2.line(image, (x, y1), (x, y2), color, 1)
        else:
            for y in range(y1 + 24, y2, 36):
                cv2.line(image, (x1, y), (x2, y), color, 1)
    elif item.kind == "counter":
        cv2.putText(image, "C", (cx - 4, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.25, color, 1)


def draw_stair(image: np.ndarray, item: Stair) -> None:
    x1, y1 = item.top_left
    x2, y2 = item.bottom_right
    color = (62, 70, 66)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    horizontal_run = x2 - x1 > y2 - y1
    if horizontal_run:
        for index in range(1, 11):
            x = x1 + (x2 - x1) * index // 11
            cv2.line(image, (x, y1), (x, y2), color, 1)
        cv2.arrowedLine(image, (x1 + 10, (y1 + y2) // 2), (x2 - 10, (y1 + y2) // 2), (80, 75, 35), 2, tipLength=0.12)
    else:
        for index in range(1, 11):
            y = y1 + (y2 - y1) * index // 11
            cv2.line(image, (x1, y), (x2, y), color, 1)
        cv2.arrowedLine(image, ((x1 + x2) // 2, y2 - 10), ((x1 + x2) // 2, y1 + 10), (80, 75, 35), 2, tipLength=0.12)
    cv2.putText(image, "UP", (x1 + 5, y2 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.28, color, 1, cv2.LINE_AA)


def draw_dimensions(image: np.ndarray, plan: Floorplan) -> None:
    color = (92, 99, 95)
    xs = sorted(set(plan.dimension_x))
    ys = sorted(set(plan.dimension_y))
    if len(xs) < 2 or len(ys) < 2:
        return

    def tick(x: int, y: int) -> None:
        cv2.line(image, (x - 5, y - 5), (x + 5, y + 5), color, 1, cv2.LINE_AA)

    def vertical_text(text: str, center: tuple[int, int], scale: float) -> None:
        size, baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        patch = np.full((size[1] + baseline + 6, size[0] + 6, 3), 255, dtype=np.uint8)
        cv2.putText(
            patch,
            text,
            (3, size[1] + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            1,
            cv2.LINE_AA,
        )
        rotated = cv2.rotate(patch, cv2.ROTATE_90_COUNTERCLOCKWISE)
        left = center[0] - rotated.shape[1] // 2
        top = center[1] - rotated.shape[0] // 2
        right = left + rotated.shape[1]
        bottom = top + rotated.shape[0]
        if left < 0 or top < 0 or right > image.shape[1] or bottom > image.shape[0]:
            return
        region = image[top:bottom, left:right]
        mask = np.any(rotated < 245, axis=2)
        region[mask] = rotated[mask]

    top_y = min(point[1] for item in plan.walls for point in (item.start, item.end))
    left_x = min(point[0] for item in plan.walls for point in (item.start, item.end))
    for y in (50, 78):
        cv2.line(image, (xs[0], y), (xs[-1], y), color, 1)
    for x in xs:
        cv2.line(image, (x, 44), (x, top_y - 8), color, 1)
        tick(x, 50)
        tick(x, 78)
    for a, b in zip(xs, xs[1:]):
        label = str((b - a) * MM_PER_UNIT)
        size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.27, 1)[0]
        cv2.putText(image, label, ((a + b - size[0]) // 2, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.27, color, 1, cv2.LINE_AA)
    overall = str((xs[-1] - xs[0]) * MM_PER_UNIT)
    size = cv2.getTextSize(overall, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)[0]
    cv2.putText(image, overall, ((xs[0] + xs[-1] - size[0]) // 2, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.34, color, 1, cv2.LINE_AA)

    for x in (50, 78):
        cv2.line(image, (x, ys[0]), (x, ys[-1]), color, 1)
    for y in ys:
        cv2.line(image, (44, y), (left_x - 8, y), color, 1)
        tick(50, y)
        tick(78, y)
    for a, b in zip(ys, ys[1:]):
        label = str((b - a) * MM_PER_UNIT)
        vertical_text(label, (66, (a + b) // 2), 0.27)
    overall = str((ys[-1] - ys[0]) * MM_PER_UNIT)
    vertical_text(overall, (24, (ys[0] + ys[-1]) // 2), 0.34)


def draw_windows(image: np.ndarray, plan: Floorplan) -> None:
    color = (65, 105, 135)
    exterior_doors = [
        item for item in plan.doors if "OUTSIDE" in (item.space_a, item.space_b)
    ]
    for item in plan.walls:
        if item.kind != "exterior":
            continue
        x1, y1 = item.start
        x2, y2 = item.end
        length = abs(x2 - x1) + abs(y2 - y1)
        if length < 150:
            continue
        count = max(1, length // 190)
        for index in range(count):
            ratio = (index + 1) / (count + 1)
            x = int(round(x1 + (x2 - x1) * ratio))
            y = int(round(y1 + (y2 - y1) * ratio))
            if any(abs(x - door_item.center[0]) + abs(y - door_item.center[1]) < 70 for door_item in exterior_doors):
                continue
            half = 24
            if item.orientation == "horizontal":
                cv2.line(image, (x - half, y), (x + half, y), (255, 255, 255), 10)
                cv2.line(image, (x - half, y - 3), (x + half, y - 3), color, 1)
                cv2.line(image, (x - half, y + 3), (x + half, y + 3), color, 1)
            else:
                cv2.line(image, (x, y - half), (x, y + half), (255, 255, 255), 10)
                cv2.line(image, (x - 3, y - half), (x - 3, y + half), color, 1)
                cv2.line(image, (x + 3, y - half), (x + 3, y + half), color, 1)


def draw_room_labels(image: np.ndarray, plan: Floorplan) -> None:
    for space in plan.rooms:
        origin = space.label_at or space.center
        font_scale = 0.31 if len(space.label) < 22 else 0.26
        size = cv2.getTextSize(space.label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0]
        x = origin[0] - size[0] // 2
        y = origin[1] + size[1] // 2
        cv2.rectangle(image, (x - 3, y - size[1] - 3), (x + size[0] + 3, y + 3), (255, 255, 255), -1)
        cv2.putText(image, space.label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (70, 78, 74), 1, cv2.LINE_AA)


def draw_sheet_symbols(image: np.ndarray, plan: Floorplan) -> None:
    gray = (75, 83, 79)
    blue = (105, 72, 30)
    north_x, north_y = 1535, 150
    cv2.arrowedLine(image, (north_x, north_y + 50), (north_x, north_y), blue, 2, tipLength=0.2)
    cv2.putText(image, "N", (north_x - 6, north_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, blue, 2, cv2.LINE_AA)

    # A restrained structural grid: major axes only.
    grid_x = plan.dimension_x[::2]
    if plan.dimension_x and plan.dimension_x[-1] not in grid_x:
        grid_x.append(plan.dimension_x[-1])
    for index, x in enumerate(grid_x[:12]):
        cv2.circle(image, (x, 105), 9, gray, 1, cv2.LINE_AA)
        cv2.putText(image, chr(65 + index), (x - 4, 109), cv2.FONT_HERSHEY_SIMPLEX, 0.28, gray, 1, cv2.LINE_AA)

    scale_x, scale_y = 790, 930
    for index in range(5):
        x1 = scale_x + index * 40
        fill = (45, 52, 49) if index % 2 == 0 else (255, 255, 255)
        cv2.rectangle(image, (x1, scale_y), (x1 + 40, scale_y + 8), fill, -1)
        cv2.rectangle(image, (x1, scale_y), (x1 + 40, scale_y + 8), gray, 1)
    cv2.putText(image, "0  1  2  3  4  5 m", (scale_x, scale_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.26, gray, 1, cv2.LINE_AA)

    title_left, title_top, title_right, title_bottom = 1080, 875, 1570, 982
    cv2.rectangle(image, (title_left, title_top), (title_right, title_bottom), gray, 1)
    information_y = title_top + 62
    cv2.line(image, (title_left, information_y), (title_right, information_y), gray, 1)
    for divider_x in (1220, 1340, 1450):
        cv2.line(image, (divider_x, information_y), (divider_x, title_bottom), gray, 1)
    cv2.putText(
        image,
        "PROJECT  GRIDA EVACUATION STUDY",
        (title_left + 12, title_top + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.24,
        gray,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        plan.title,
        (title_left + 12, title_top + 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (48, 55, 52),
        1,
        cv2.LINE_AA,
    )
    title_fields = (
        (title_left + 8, "SHEET NO.", plan.sheet_number),
        (1228, "SCALE", "1:100"),
        (1348, "STATUS", "STUDY"),
        (1458, "REVISION", "01"),
    )
    for x, label, value in title_fields:
        cv2.putText(
            image,
            label,
            (x, information_y + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.20,
            gray,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            value,
            (x, title_bottom - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.30,
            (48, 55, 52),
            1,
            cv2.LINE_AA,
        )

    for item in plan.doors:
        if "OUTSIDE" not in (item.space_a, item.space_b) and not any(
            item.space_a == stair.space or item.space_b == stair.space
            for stair in plan.stairs
        ):
            continue
        x, y = item.center
        cv2.rectangle(image, (x + 8, y - 17), (x + 48, y - 2), (55, 145, 82), 1)
        cv2.putText(image, "EXIT", (x + 11, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (55, 145, 82), 1, cv2.LINE_AA)


def render_presentation(plan: Floorplan) -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), 255, dtype=np.uint8)
    draw_dimensions(image, plan)
    for item in plan.walls:
        draw_wall(image, item)
    for item in plan.doors:
        draw_door(image, item)
    draw_windows(image, plan)
    for item in plan.furniture:
        draw_furniture(image, item)
    for item in plan.stairs:
        draw_stair(image, item)
    draw_room_labels(image, plan)
    draw_sheet_symbols(image, plan)
    return cv2.resize(
        image,
        (WIDTH * RENDER_SCALE, HEIGHT * RENDER_SCALE),
        interpolation=cv2.INTER_CUBIC,
    )


def build_routing_metadata(plan: Floorplan) -> dict[str, object]:
    """Derive default exterior and stair exits from the shared plan model."""
    exits: list[dict[str, object]] = []
    exterior_index = 1
    stair_index = 1

    for item in plan.doors:
        if "OUTSIDE" not in (item.space_a, item.space_b):
            continue
        exits.append(
            {
                "id": f"EXTERIOR_EXIT_{exterior_index:02d}",
                "label": f"외부 출입구 {exterior_index}",
                "exit_type": "exterior",
                "point": [
                    item.center[0] * RENDER_SCALE,
                    item.center[1] * RENDER_SCALE,
                ],
                "is_default": True,
            }
        )
        exterior_index += 1

    for item in plan.stairs:
        center_x = (item.top_left[0] + item.bottom_right[0]) // 2
        center_y = (item.top_left[1] + item.bottom_right[1]) // 2
        exits.append(
            {
                "id": f"STAIR_EXIT_{stair_index:02d}",
                "label": item.space or f"피난계단 {stair_index}",
                "exit_type": "stair",
                "point": [
                    center_x * RENDER_SCALE,
                    center_y * RENDER_SCALE,
                ],
                "is_default": True,
            }
        )
        stair_index += 1

    return {
        "drawing": plan.name,
        "canvas_width": WIDTH * RENDER_SCALE,
        "canvas_height": HEIGHT * RENDER_SCALE,
        "coordinate_space": "presentation_pixel",
        "exits": exits,
    }


def main() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    PRESENTATION_DIR.mkdir(parents=True, exist_ok=True)
    ROUTING_METADATA_DIR.mkdir(parents=True, exist_ok=True)
    for plan in specs():
        validate_plan(plan)
        analysis_path = ANALYSIS_DIR / plan.name
        presentation_path = PRESENTATION_DIR / plan.name
        routing_path = ROUTING_METADATA_DIR / f"{Path(plan.name).stem}.json"
        if not write_image(analysis_path, render_analysis(plan)):
            raise IOError(f"Failed to save analysis drawing: {analysis_path}")
        if not write_image(presentation_path, render_presentation(plan)):
            raise IOError(f"Failed to save presentation drawing: {presentation_path}")
        routing_path.write_text(
            json.dumps(build_routing_metadata(plan), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(
            f"{plan.name}: {analysis_path} <-> {presentation_path} "
            f"<-> {routing_path}"
        )


if __name__ == "__main__":
    main()
