"""Resolve read-only bundled resources and writable runtime data paths."""

from __future__ import annotations

import os
import sys
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parent
RESOURCE_ROOT = Path(getattr(sys, "_MEIPASS", SOURCE_ROOT)).resolve()
FROZEN_BUNDLE = bool(getattr(sys, "frozen", False))

if FROZEN_BUNDLE:
    EXECUTABLE_ROOT = Path(sys.executable).resolve().parent
    DATA_ROOT = Path(
        os.getenv("GRIDA_DATA_DIR", str(EXECUTABLE_ROOT / "grida_data"))
    ).resolve()
else:
    EXECUTABLE_ROOT = SOURCE_ROOT
    DATA_ROOT = SOURCE_ROOT


def ensure_runtime_directories() -> None:
    """Create folders that must remain writable after PyInstaller extraction."""
    (DATA_ROOT / "uploads").mkdir(parents=True, exist_ok=True)
    (DATA_ROOT / "web_output").mkdir(parents=True, exist_ok=True)
