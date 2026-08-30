"""Filesystem locations used by the desktop application."""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_DIRECTORY_NAME = "LesionAnalysisApp"
MODEL_DIRECTORY_ENV = "LESION_ANALYSIS_MODEL_DIR"


def get_app_data_dir() -> str:
    """Return the per-user writable application directory, creating it if needed."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    data_root = Path(local_app_data) if local_app_data else Path.home()
    app_data_dir = data_root / APP_DIRECTORY_NAME
    app_data_dir.mkdir(parents=True, exist_ok=True)
    return str(app_data_dir)


def _get_or_create_data_subdirectory(name: str) -> str:
    directory = Path(get_app_data_dir()) / name
    directory.mkdir(parents=True, exist_ok=True)
    return str(directory)


def get_log_file_path() -> str:
    return str(Path(get_app_data_dir()) / "app_debug.log")


def get_images_dir() -> str:
    return _get_or_create_data_subdirectory("images")


def get_crops_dir() -> str:
    return _get_or_create_data_subdirectory("crops")


def get_database_path() -> str:
    return str(Path(get_app_data_dir()) / "database.db")


def get_resource_path(resource_name: str) -> str:
    """Resolve a packaged UI asset in development and PyInstaller builds."""
    if getattr(sys, "frozen", False):
        resource_root = Path(sys._MEIPASS) / "app" / "assets"
    else:
        resource_root = Path(__file__).resolve().parent / "assets"
    return str(resource_root / resource_name)


def get_model_path(relative_path: str | Path) -> str:
    """Resolve a model artifact, honoring an optional external model directory."""
    configured_root = os.environ.get(MODEL_DIRECTORY_ENV)
    if configured_root:
        model_root = Path(configured_root).expanduser()
    elif getattr(sys, "frozen", False):
        model_root = Path(sys._MEIPASS)
    else:
        model_root = Path(__file__).resolve().parent.parent
    return str(model_root / relative_path)
