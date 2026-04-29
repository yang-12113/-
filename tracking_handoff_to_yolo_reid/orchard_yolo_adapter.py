"""Orchard YOLO detector adapter for the tracking handoff package."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from tracking.ultralytics_config import ensure_ultralytics_config_dir

ensure_ultralytics_config_dir()
from ultralytics import YOLO

from tracking.detector_adapter import DetectorAdapter


PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = Path(
    r"D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt"
)
DEFAULT_SUMMARY_PATH = PACKAGE_ROOT / "outputs" / "orchard_yolo_reid_smoke" / "detector_adapter_summary.json"


class OrchardYOLODetector(DetectorAdapter):
    """Runs the current orchard YOLO person detector and emits pixel xyxy detections."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.weight_path = Path(config.get("weight_path") or DEFAULT_MODEL)
        self.person_class_ids = {int(value) for value in config.get("person_class_ids", [0])}
        self.conf_threshold = float(config.get("conf_threshold", 0.3))
        self.iou = float(config.get("iou", 0.60))
        self.imgsz = int(config.get("imgsz", 896))
        self.device = str(config.get("device", "0"))
        self.summary_path = Path(config.get("summary_path") or DEFAULT_SUMMARY_PATH)
        self.summary_path.parent.mkdir(parents=True, exist_ok=True)

        if not self.weight_path.exists():
            raise FileNotFoundError(f"YOLO weight_path does not exist: {self.weight_path}")
        if not self.person_class_ids:
            raise ValueError("detector.person_class_ids must not be empty.")

        self.model = YOLO(str(self.weight_path))
        self.summary: Dict[str, Any] = {
            "adapter": "OrchardYOLODetector",
            "model_path": str(self.weight_path),
            "imgsz": self.imgsz,
            "conf_threshold": self.conf_threshold,
            "iou": self.iou,
            "device": self.device,
            "person_class_ids": sorted(self.person_class_ids),
            "started_at_local": datetime.now().isoformat(timespec="seconds"),
            "frames": 0,
            "frames_with_detections": 0,
            "total_detections": 0,
            "dropped_invalid_after_clamp": 0,
            "score_min": None,
            "score_max": None,
            "class_counts": {},
        }
        self._write_summary()

    def infer(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        height, width = frame.shape[:2]
        self.summary["frames"] += 1

        results = self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            iou=self.iou,
            device=self.device,
            classes=sorted(self.person_class_ids),
            verbose=False,
            save=False,
        )

        detections: List[Dict[str, Any]] = []
        if results:
            result = results[0]
            if result.boxes is not None and len(result.boxes) > 0:
                names = getattr(result, "names", None) or getattr(self.model, "names", {})
                for xyxy, score, cls_id in zip(
                    result.boxes.xyxy.cpu().tolist(),
                    result.boxes.conf.cpu().tolist(),
                    result.boxes.cls.cpu().tolist(),
                ):
                    class_id = int(cls_id)
                    if class_id not in self.person_class_ids:
                        continue
                    bbox = _clamp_xyxy(xyxy, width=width, height=height)
                    if bbox is None:
                        self.summary["dropped_invalid_after_clamp"] += 1
                        continue
                    detections.append(
                        {
                            "bbox": bbox,
                            "score": float(score),
                            "class_id": class_id,
                            "class_name": str(names.get(class_id, "person")) if isinstance(names, dict) else "person",
                        }
                    )
                    self._observe_score(float(score))
                    key = str(class_id)
                    self.summary["class_counts"][key] = int(self.summary["class_counts"].get(key, 0)) + 1

        if detections:
            self.summary["frames_with_detections"] += 1
        self.summary["total_detections"] += len(detections)
        self._write_summary()
        return detections

    def _observe_score(self, score: float) -> None:
        current_min: Optional[float] = self.summary["score_min"]
        current_max: Optional[float] = self.summary["score_max"]
        self.summary["score_min"] = score if current_min is None else min(current_min, score)
        self.summary["score_max"] = score if current_max is None else max(current_max, score)

    def _write_summary(self) -> None:
        self.summary["updated_at_local"] = datetime.now().isoformat(timespec="seconds")
        self.summary_path.write_text(json.dumps(self.summary, ensure_ascii=False, indent=2), encoding="utf-8")


def _clamp_xyxy(xyxy: List[float], width: int, height: int) -> Optional[List[float]]:
    x1, y1, x2, y2 = [float(value) for value in xyxy]
    x1 = max(0.0, min(float(width), x1))
    y1 = max(0.0, min(float(height), y1))
    x2 = max(0.0, min(float(width), x2))
    y2 = max(0.0, min(float(height), y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]
