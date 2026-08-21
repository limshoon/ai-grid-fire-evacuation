"""Convert recognized floorplan masks into route-planning grids."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import cv2
import numpy as np

from image_io import read_image


class CellType(IntEnum):
    """Cell values used by DEADCAT pathfinding."""

    FREE = 0
    WALL = 1
    START = 2
    EXIT = 3
    FIRE = 4
    RISK = 5
    PATH = 6


GridPoint = tuple[int, int]
PixelPoint = tuple[int, int]


@dataclass(frozen=True)
class GridAdapter:
    """Coordinate adapter between processed image pixels and A* grid cells."""

    grid_map: np.ndarray
    cell_size: int
    image_width: int
    image_height: int
    walkable_threshold: float = 0.2

    @property
    def rows(self) -> int:
        return int(self.grid_map.shape[0])

    @property
    def cols(self) -> int:
        return int(self.grid_map.shape[1])

    def pixel_to_grid(self, x: int | float, y: int | float) -> GridPoint:
        """Convert image pixel coordinates into a grid row/col."""
        clipped_x = max(0, min(self.image_width - 1, int(round(x))))
        clipped_y = max(0, min(self.image_height - 1, int(round(y))))
        row = min(self.rows - 1, clipped_y // self.cell_size)
        col = min(self.cols - 1, clipped_x // self.cell_size)
        return int(row), int(col)

    def grid_to_pixel(self, row: int, col: int) -> PixelPoint:
        """Convert a grid row/col into the center pixel of that cell."""
        x = min(self.image_width - 1, int(col * self.cell_size + self.cell_size / 2))
        y = min(self.image_height - 1, int(row * self.cell_size + self.cell_size / 2))
        return x, y

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.rows and 0 <= col < self.cols

    def is_walkable(
        self,
        row: int,
        col: int,
        risk_map: np.ndarray | None = None,
        risk_block_threshold: float = 95.0,
    ) -> bool:
        """Return whether the grid cell can be used by route search."""
        if not self.in_bounds(row, col):
            return False
        if int(self.grid_map[row, col]) == int(CellType.WALL):
            return False
        if risk_map is not None and float(risk_map[row, col]) >= risk_block_threshold:
            return False
        return True

    def nearest_walkable_grid(
        self,
        row: int,
        col: int,
        max_radius_cells: int = 3,
        risk_map: np.ndarray | None = None,
        risk_block_threshold: float = 95.0,
    ) -> GridPoint | None:
        """Return the nearest walkable cell around a selected grid point."""
        if self.is_walkable(
            row,
            col,
            risk_map=risk_map,
            risk_block_threshold=risk_block_threshold,
        ):
            return row, col

        best: GridPoint | None = None
        best_distance = float("inf")
        radius_limit = max(0, int(max_radius_cells))
        for radius in range(1, radius_limit + 1):
            top = max(0, row - radius)
            bottom = min(self.rows - 1, row + radius)
            left = max(0, col - radius)
            right = min(self.cols - 1, col + radius)

            for candidate_row in range(top, bottom + 1):
                for candidate_col in range(left, right + 1):
                    if not (
                        candidate_row in (top, bottom)
                        or candidate_col in (left, right)
                    ):
                        continue
                    if not self.is_walkable(
                        candidate_row,
                        candidate_col,
                        risk_map=risk_map,
                        risk_block_threshold=risk_block_threshold,
                    ):
                        continue

                    distance = (candidate_row - row) ** 2 + (candidate_col - col) ** 2
                    if distance < best_distance:
                        best = candidate_row, candidate_col
                        best_distance = distance

            if best is not None:
                return best

        return None

    def validate_walkable_pixel(
        self,
        point: PixelPoint,
        label: str,
        risk_map: np.ndarray | None = None,
        risk_block_threshold: float = 95.0,
        snap_to_nearest: bool = True,
        snap_radius_cells: int = 3,
    ) -> GridPoint:
        """Convert and validate that a user-selected pixel is on walkable space."""
        row, col = self.pixel_to_grid(point[0], point[1])
        if snap_to_nearest:
            snapped = self.nearest_walkable_grid(
                row,
                col,
                max_radius_cells=snap_radius_cells,
                risk_map=risk_map,
                risk_block_threshold=risk_block_threshold,
            )
            if snapped is not None:
                return snapped
        elif self.is_walkable(
            row,
            col,
            risk_map=risk_map,
            risk_block_threshold=risk_block_threshold,
        ):
            return row, col

        raise ValueError(
            f"{label} 주변에 이동 가능한 공간이 없습니다. 초록색 보행 영역 안쪽을 선택해주세요."
        )


def load_walkable_mask(mask_path: str | Path) -> np.ndarray:
    """Load a walkable mask image as a boolean array."""
    path = Path(mask_path)
    if not path.exists():
        raise FileNotFoundError(f"Walkable mask does not exist: {path}")

    image = read_image(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Failed to read walkable mask: {path}")
    return image > 127


def load_wall_mask(mask_path: str | Path) -> np.ndarray:
    """Load a wall mask image as a boolean array."""
    path = Path(mask_path)
    if not path.exists():
        raise FileNotFoundError(f"Wall mask does not exist: {path}")

    image = read_image(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Failed to read wall mask: {path}")
    return image > 127


def build_grid_from_wall_mask(
    wall_mask: np.ndarray,
    cell_size: int = 8,
    wall_block_threshold: float = 0.02,
    force_walkable_mask: np.ndarray | None = None,
    force_walkable_threshold: float = 0.08,
) -> GridAdapter:
    """Downsample a wall mask into a conservative A* occupancy grid.

    Green/white pixels in the editor are walls. A route cell is walkable only when
    it contains almost no wall pixels, so A* cannot cut across thin wall lines.
    A semantic walkable mask can reopen cells such as doors, exits, and stairs
    that are visually dark but should remain traversable.
    """
    if cell_size <= 0:
        raise ValueError("cell_size must be a positive integer.")
    if not 0 <= wall_block_threshold <= 1:
        raise ValueError("wall_block_threshold must be in the range [0, 1].")
    if not 0 <= force_walkable_threshold <= 1:
        raise ValueError("force_walkable_threshold must be in the range [0, 1].")

    mask = wall_mask.astype(bool)
    image_height, image_width = mask.shape[:2]
    force_mask = None
    if force_walkable_mask is not None:
        force_mask = force_walkable_mask.astype(bool)
        if force_mask.shape[:2] != (image_height, image_width):
            force_mask_uint8 = force_mask.astype(np.uint8) * 255
            force_mask_uint8 = cv2.resize(
                force_mask_uint8,
                (image_width, image_height),
                interpolation=cv2.INTER_NEAREST,
            )
            force_mask = force_mask_uint8 > 0

    rows = int(np.ceil(image_height / float(cell_size)))
    cols = int(np.ceil(image_width / float(cell_size)))
    grid_map = np.full((rows, cols), int(CellType.WALL), dtype=np.uint8)

    for row in range(rows):
        top = row * cell_size
        bottom = min(image_height, top + cell_size)
        for col in range(cols):
            left = col * cell_size
            right = min(image_width, left + cell_size)
            cell = mask[top:bottom, left:right]
            if not cell.size:
                continue

            should_force_walkable = False
            if force_mask is not None:
                force_cell = force_mask[top:bottom, left:right]
                center_y = min(image_height - 1, top + (bottom - top) // 2)
                center_x = min(image_width - 1, left + (right - left) // 2)
                should_force_walkable = (
                    bool(force_mask[center_y, center_x])
                    or float(np.mean(force_cell)) >= force_walkable_threshold
                )

            if should_force_walkable or float(np.mean(cell)) <= wall_block_threshold:
                grid_map[row, col] = int(CellType.FREE)

    return GridAdapter(
        grid_map=grid_map,
        cell_size=cell_size,
        image_width=image_width,
        image_height=image_height,
        walkable_threshold=1.0 - wall_block_threshold,
    )


def build_grid_from_walkable_mask(
    walkable_mask: np.ndarray,
    cell_size: int = 12,
    walkable_threshold: float = 0.2,
) -> GridAdapter:
    """Downsample a pixel walkable mask into a compact A* occupancy grid."""
    if cell_size <= 0:
        raise ValueError("cell_size must be a positive integer.")
    if not 0 < walkable_threshold <= 1:
        raise ValueError("walkable_threshold must be in the range (0, 1].")

    mask = walkable_mask.astype(bool)
    image_height, image_width = mask.shape[:2]
    rows = int(np.ceil(image_height / float(cell_size)))
    cols = int(np.ceil(image_width / float(cell_size)))
    grid_map = np.full((rows, cols), int(CellType.WALL), dtype=np.uint8)

    for row in range(rows):
        top = row * cell_size
        bottom = min(image_height, top + cell_size)
        for col in range(cols):
            left = col * cell_size
            right = min(image_width, left + cell_size)
            cell = mask[top:bottom, left:right]
            if cell.size and float(np.mean(cell)) >= walkable_threshold:
                grid_map[row, col] = int(CellType.FREE)

    return GridAdapter(
        grid_map=grid_map,
        cell_size=cell_size,
        image_width=image_width,
        image_height=image_height,
        walkable_threshold=walkable_threshold,
    )
