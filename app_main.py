"""Entry point for the clinical skin-lesion desktop application."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from PyQt6.QtWidgets import QApplication

from app.paths import get_app_data_dir, get_model_path
from app.ui_main import MainWindow

YOLO_MODEL_PATH = Path("lesion_model_12_gpu-3") / "weights" / "best.pt"
VIT_MODEL_PATH = Path("checkpoints") / "EXP6_ViT_384_CrossAtt_ViM_best.pth"
VIM_PARAMETERS_PATH = Path("checkpoints") / "EXP6_ViT_384_CrossAtt_ViM_vim_params.pt"


def setup_logging(app_data_dir: str | None = None) -> None:
    """Configure file and console logging for one application process."""
    data_directory = Path(app_data_dir or get_app_data_dir())
    data_directory.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format=("%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s"),
        handlers=[
            logging.FileHandler(
                data_directory / "app_debug.log",
                mode="a",
                encoding="utf-8",
            ),
            logging.StreamHandler(sys.stdout),
        ],
    )


def main() -> int:
    """Start the desktop user interface."""
    app_data_dir = get_app_data_dir()
    setup_logging(app_data_dir)
    logging.info("Application started. Data directory: %s", app_data_dir)

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    font = app.font()
    font.setPointSize(14)
    app.setFont(font)

    window = MainWindow(
        get_model_path(YOLO_MODEL_PATH),
        get_model_path(VIT_MODEL_PATH),
        get_model_path(VIM_PARAMETERS_PATH),
    )
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
