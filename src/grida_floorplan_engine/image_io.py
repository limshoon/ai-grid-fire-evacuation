"""Cross-platform OpenCV image file I/O.

OpenCV's filename-based APIs can fail on Windows when a path contains Korean
or other non-ASCII characters. Reading/writing the bytes through NumPy keeps
the same OpenCV codecs while letting Python handle the Unicode path.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Decode an image from a path, including Unicode paths on Windows."""
    image_path = Path(path)
    try:
        encoded = np.fromfile(image_path, dtype=np.uint8)
    except OSError:
        return None
    if encoded.size == 0:
        return None
    return cv2.imdecode(encoded, flags)


def write_image(path: str | Path, image: np.ndarray) -> bool:
    """Encode and save an image, including Unicode paths on Windows."""
    image_path = Path(path)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = image_path.suffix or ".png"
    success, encoded = cv2.imencode(suffix, image)
    if not success:
        return False
    try:
        encoded.tofile(image_path)
    except OSError:
        return False
    return True
