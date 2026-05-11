from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_YOLO_CONFIG_PARENT = PROJECT_ROOT / "temp" / "ultralytics_config"


def ensure_ultralytics_config_dir() -> Path:
    """Keep Ultralytics settings inside the workspace when user AppData is locked."""
    config_parent = Path(os.environ.get("YOLO_CONFIG_DIR") or DEFAULT_YOLO_CONFIG_PARENT).resolve()
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_parent))
    (config_parent / "Ultralytics").mkdir(parents=True, exist_ok=True)
    return config_parent
