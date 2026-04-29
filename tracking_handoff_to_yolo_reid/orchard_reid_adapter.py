"""Orchard OSNet ReID adapter for the tracking handoff package."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from tracking.reid_adapter import ReIDAdapter, validate_embedding


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = Path(r"D:\orchard_farmer_group1")
REID_RUNTIME_DIR = PROJECT_ROOT / "reid" / "runtime"
DEFAULT_RUNTIME_CONFIG = REID_RUNTIME_DIR / "runtime_checkpoint_config.json"
DEFAULT_SUMMARY_PATH = PACKAGE_ROOT / "outputs" / "orchard_yolo_reid_smoke" / "reid_adapter_summary.json"

if str(REID_RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(REID_RUNTIME_DIR))

from reid_backend import OSNetCheckpointBackend  # noqa: E402


class OrchardReIDAdapter(ReIDAdapter):
    """Extracts 512-d L2-normalized OSNet embeddings from BGR frame crops."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(
            input_size=config.get("input_size", [256, 128]),
            embedding_dim=config.get("embedding_dim", 512),
            similarity_threshold=config.get("similarity_threshold", 0.6),
        )
        self.runtime_config_path = Path(config.get("runtime_config_path") or config.get("weight_path") or DEFAULT_RUNTIME_CONFIG)
        self.summary_path = Path(config.get("summary_path") or DEFAULT_SUMMARY_PATH)
        self.summary_path.parent.mkdir(parents=True, exist_ok=True)

        if not self.runtime_config_path.exists():
            raise FileNotFoundError(f"ReID runtime config does not exist: {self.runtime_config_path}")

        self.backend = OSNetCheckpointBackend(runtime_cfg_path=self.runtime_config_path)
        self.summary: Dict[str, Any] = {
            "adapter": "OrchardReIDAdapter",
            "runtime_config_path": str(self.runtime_config_path),
            "input_size": self.input_size,
            "embedding_dim": self.embedding_dim,
            "similarity_threshold": self.similarity_threshold,
            "started_at_local": datetime.now().isoformat(timespec="seconds"),
            "calls": 0,
            "invalid_crops": 0,
            "crop_width_min": None,
            "crop_width_max": None,
            "crop_height_min": None,
            "crop_height_max": None,
            "embedding_dim_observed": None,
            "embedding_norm_min": None,
            "embedding_norm_max": None,
        }
        self._write_summary()

    def extract(self, frame: np.ndarray, bbox: Sequence[float]) -> np.ndarray:
        crop = _crop_xyxy(frame, bbox)
        if crop is None:
            self.summary["invalid_crops"] += 1
            self._write_summary()
            raise ValueError(f"Invalid ReID crop for bbox={list(bbox)}")

        self.summary["calls"] += 1
        self._observe_crop(crop)

        features = self.backend.infer([crop])
        if len(features) != 1:
            raise RuntimeError(f"Expected exactly one ReID embedding, got shape={features.shape}")
        embedding = validate_embedding(features[0], expected_dim=self.embedding_dim)
        self._observe_embedding(embedding)
        self._write_summary()
        return embedding

    def _observe_crop(self, crop: np.ndarray) -> None:
        height, width = crop.shape[:2]
        self.summary["crop_width_min"] = _min_or_value(self.summary["crop_width_min"], width)
        self.summary["crop_width_max"] = _max_or_value(self.summary["crop_width_max"], width)
        self.summary["crop_height_min"] = _min_or_value(self.summary["crop_height_min"], height)
        self.summary["crop_height_max"] = _max_or_value(self.summary["crop_height_max"], height)

    def _observe_embedding(self, embedding: np.ndarray) -> None:
        norm = float(np.linalg.norm(embedding))
        self.summary["embedding_dim_observed"] = int(embedding.size)
        self.summary["embedding_norm_min"] = _min_or_value(self.summary["embedding_norm_min"], norm)
        self.summary["embedding_norm_max"] = _max_or_value(self.summary["embedding_norm_max"], norm)

    def _write_summary(self) -> None:
        self.summary["updated_at_local"] = datetime.now().isoformat(timespec="seconds")
        self.summary_path.write_text(json.dumps(self.summary, ensure_ascii=False, indent=2), encoding="utf-8")


def _crop_xyxy(frame: np.ndarray, bbox: Sequence[float]) -> Optional[np.ndarray]:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [float(value) for value in bbox]
    left = max(0, min(width, int(np.floor(x1))))
    top = max(0, min(height, int(np.floor(y1))))
    right = max(0, min(width, int(np.ceil(x2))))
    bottom = max(0, min(height, int(np.ceil(y2))))
    if right <= left or bottom <= top:
        return None
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return None
    return crop


def _min_or_value(current: Optional[float], value: float) -> float:
    return float(value) if current is None else min(float(current), float(value))


def _max_or_value(current: Optional[float], value: float) -> float:
    return float(value) if current is None else max(float(current), float(value))

