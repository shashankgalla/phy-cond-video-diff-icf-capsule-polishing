#!/usr/bin/env python3
"""Fine-tune YOLO11 on the q4 synthetic shell labels."""

from __future__ import annotations

import os
from pathlib import Path

from ultralytics import YOLO


def getenv_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def main() -> None:
    data_yaml = str(Path(os.environ.get("DATA_YAML", "yolo_training/controlled_c_slip_q4/data.yaml")).resolve())
    project_dir = str(Path(os.environ.get("PROJECT_DIR", "yolo_training/controlled_c_slip_q4/runs")).resolve())
    run_name = os.environ.get("RUN_NAME", "yolo11n_q4_100img")
    model_path = os.environ.get("YOLO_MODEL", "yolo11n.pt")

    Path(project_dir).mkdir(parents=True, exist_ok=True)

    model = YOLO(model_path)
    model.train(
        data=data_yaml,
        epochs=getenv_int("YOLO_EPOCHS", 60),
        imgsz=getenv_int("YOLO_IMGSZ", 640),
        batch=getenv_int("YOLO_BATCH", 2),
        workers=getenv_int("YOLO_WORKERS", 4),
        project=project_dir,
        name=run_name,
        exist_ok=True,
        patience=20,
        device=0,
        cache=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
