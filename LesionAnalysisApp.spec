# -*- mode: python ; coding: utf-8 -*-
# ruff: noqa: F821 -- PyInstaller injects Analysis/PYZ/EXE/COLLECT into spec execution.

"""PyInstaller configuration for the Windows desktop application."""

import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules, copy_metadata

project_root = Path.cwd()
model_root = Path(os.environ.get("LESION_ANALYSIS_MODEL_DIR", project_root)).expanduser()

required_model_files = [
    (
        model_root / "checkpoints" / "EXP6_ViT_384_CrossAtt_ViM_best.pth",
        "checkpoints",
    ),
    (
        model_root / "checkpoints" / "EXP6_ViT_384_CrossAtt_ViM_vim_params.pt",
        "checkpoints",
    ),
    (
        model_root / "lesion_model_12_gpu-3" / "weights" / "best.pt",
        "lesion_model_12_gpu-3/weights",
    ),
]
missing_model_files = [
    str(source) for source, _destination in required_model_files if not source.is_file()
]
if missing_model_files:
    missing_list = "\n  - ".join(missing_model_files)
    raise FileNotFoundError(
        "Required model artifacts are missing:\n"
        f"  - {missing_list}\n"
        "Place them in the project tree or set LESION_ANALYSIS_MODEL_DIR."
    )

datas = [
    ("app/assets", "app/assets"),
    *[(str(source), destination) for source, destination in required_model_files],
]
threshold_file = model_root / "checkpoints" / "vim_threshold.json"
if threshold_file.is_file():
    datas.append((str(threshold_file), "checkpoints"))

analysis = Analysis(
    ["app_main.py"],
    pathex=[str(project_root)],
    binaries=[],
    datas=datas + copy_metadata("ultralytics") + copy_metadata("tqdm"),
    hiddenimports=[
        "PyQt6",
        "PyQt6.QtCore",
        "PyQt6.QtGui",
        "PyQt6.QtWidgets",
        "albumentations",
        "albumentations.pytorch",
        "app.annotation_utils",
        "app.constants",
        "app.database",
        "app.inference",
        "app.paths",
        "app.report_generator",
        "app.runtime_model",
        "app.ui_canvas",
        "app.ui_main",
        "cv2",
        "fpdf",
        "sqlite3",
        "torch",
        "torchvision",
    ]
    + collect_submodules("ultralytics"),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "matplotlib",
        "pandas",
        "peft",
        "sklearn",
        "transformers",
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(analysis.pure)

executable = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="LesionAnalysisApp",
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
    icon=["app/assets/icon.ico"],
)

bundle = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="LesionAnalysisApp",
)
