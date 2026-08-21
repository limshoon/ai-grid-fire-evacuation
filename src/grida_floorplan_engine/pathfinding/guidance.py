"""Generate directional guidance from route paths."""

from __future__ import annotations

from .grid_adapter import GridPoint


DIRECTION_BY_DELTA = {
    (-1, 0): "UP",
    (1, 0): "DOWN",
    (0, -1): "LEFT",
    (0, 1): "RIGHT",
    (-1, -1): "UP_LEFT",
    (-1, 1): "UP_RIGHT",
    (1, -1): "DOWN_LEFT",
    (1, 1): "DOWN_RIGHT",
}


def path_to_guidance(path: list[GridPoint]) -> list[dict[str, object]]:
    """Convert grid path points into directional guidance entries."""
    if not path:
        return []

    guidance: list[dict[str, object]] = []
    for current, next_point in zip(path, path[1:]):
        delta = (
            max(-1, min(1, next_point[0] - current[0])),
            max(-1, min(1, next_point[1] - current[1])),
        )
        guidance.append(
            {
                "position": [int(current[0]), int(current[1])],
                "direction": DIRECTION_BY_DELTA.get(delta, "RIGHT"),
            }
        )

    final_point = path[-1]
    guidance.append(
        {
            "position": [int(final_point[0]), int(final_point[1])],
            "direction": "EXIT",
        }
    )
    return guidance
