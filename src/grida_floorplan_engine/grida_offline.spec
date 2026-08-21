# -*- mode: python ; coding: utf-8 -*-

import os
import sys
from pathlib import Path


project_root = Path(SPECPATH)

datas = [
    (str(project_root / "templates"), "templates"),
    (str(project_root / "static"), "static"),
    (str(project_root / "input"), "input"),
    (str(project_root / "output"), "output"),
    (str(project_root / "rules"), "rules"),
]

# Use the runtime shipped with the x64 Python interpreter.  On Windows ARM,
# System32 contains ARM64 DLLs, which cannot be bundled beside AMD64 NumPy.
python_runtime = Path(sys.base_prefix)
binaries = [
    (str(python_runtime / filename), ".")
    for filename in ("vcruntime140.dll", "vcruntime140_1.dll")
    if (python_runtime / filename).exists()
]

a = Analysis(
    ["grida_launcher.py"],
    pathex=[str(project_root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=[
        "matplotlib.backends.backend_agg",
        "skimage.morphology",
        "skimage.measure",
        "skimage.graph",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest"],
    noarchive=False,
    optimize=1,
)

# scikit-image imports the unversioned MSVCP140.dll name.  NumPy ships a
# compatible AMD64 copy with a hashed filename; add that binary under the
# standard loader name instead of taking an ARM64 DLL from System32.
numpy_msvcp = next(
    (project_root / ".venv" / "Lib" / "site-packages" / "numpy.libs").glob(
        "msvcp140-*.dll"
    ),
    None,
)
if numpy_msvcp is not None:
    a.binaries.append(("msvcp140.dll", str(numpy_msvcp), "BINARY"))

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="GRIDA_Offline",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
