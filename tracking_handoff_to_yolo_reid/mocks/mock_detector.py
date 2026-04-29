"""Mock detector for handoff smoke tests only."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from tracking.detector_adapter import DetectorAdapter


class MockDetector(DetectorAdapter):
    def __init__(
        self,
        person_class_ids=None,
        conf_threshold: float = 0.3,
        class_name: str = "person",
    ) -> None:
        person_class_ids = list(person_class_ids or [0])
        self.class_id = int(person_class_ids[0])
        self.class_name = class_name
        self.score = max(float(conf_threshold) + 0.45, 0.85)
        self.frame_index = 0

    def infer(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        height, width = frame.shape[:2]
        i = self.frame_index
        self.frame_index += 1

        detections: List[Dict[str, Any]] = []
        target_hidden = 20 <= (i % 45) <= 24
        if not target_hidden:
            x1 = 0.22 * width + 2.0 * i
            y1 = 0.18 * height
            detections.append(self._det([x1, y1, x1 + 0.20 * width, y1 + 0.52 * height], self.score))

        if i >= 8:
            x1 = 0.58 * width - 1.0 * i
            y1 = 0.20 * height
            detections.append(self._det([x1, y1, x1 + 0.18 * width, y1 + 0.50 * height], self.score - 0.08))
        return detections

    def _det(self, bbox, score: float) -> Dict[str, Any]:
        return {
            "bbox": [round(float(value), 2) for value in bbox],
            "score": round(float(score), 4),
            "class_id": self.class_id,
            "class_name": self.class_name,
        }
