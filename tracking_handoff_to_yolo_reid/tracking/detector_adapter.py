"""Detector interface owned by the YOLO group.

The tracking package only accepts detector outputs in pixel xyxy format:

[
  {"bbox": [x1, y1, x2, y2], "score": 0.92, "class_id": 0, "class_name": "person"}
]
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np


LOGGER = logging.getLogger(__name__)


@dataclass
class Detection:
    bbox: List[float]
    score: float
    class_id: int
    class_name: str
    embedding: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def bbox_xyxy(self) -> List[float]:
        return self.bbox


class DetectorAdapter:
    """YOLO group should subclass this and implement infer()."""

    def infer(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        raise NotImplementedError


def validate_detections(
    raw_detections: Iterable[Dict[str, Any]],
    frame_shape: Sequence[int],
    person_class_ids: Iterable[int],
    conf_threshold: float,
) -> List[Detection]:
    """Validate and filter detector output before it enters tracking."""

    allowed_ids = {int(value) for value in person_class_ids}
    if not allowed_ids:
        raise ValueError("Config `detector.person_class_ids` is empty; refusing to accept detections.")

    frame_height = int(frame_shape[0])
    frame_width = int(frame_shape[1])
    threshold = float(conf_threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"detector.conf_threshold must be in [0, 1], got {threshold}.")

    accepted: List[Detection] = []
    rejected_class = 0
    rejected_score = 0

    for index, item in enumerate(raw_detections or []):
        detection = _parse_detection(item, index)
        _validate_bbox(detection.bbox, frame_width, frame_height, index)

        if not 0.0 <= detection.score <= 1.0:
            raise ValueError(f"Detection {index} score must be in [0, 1], got {detection.score}.")
        if detection.score < threshold:
            rejected_score += 1
            continue
        if detection.class_id not in allowed_ids:
            rejected_class += 1
            LOGGER.warning(
                "Detection %s class_id=%s was filtered out. Allowed person_class_ids=%s.",
                index,
                detection.class_id,
                sorted(allowed_ids),
            )
            continue
        accepted.append(detection)

    if rejected_score:
        LOGGER.info("Filtered %s detections below conf_threshold=%s.", rejected_score, threshold)
    if rejected_class and not accepted:
        LOGGER.warning("All detections were filtered by class_id. Check detector.person_class_ids in config.")
    return accepted


def _parse_detection(item: Dict[str, Any], index: int) -> Detection:
    if not isinstance(item, dict):
        raise TypeError(f"Detection {index} must be a dict, got {type(item).__name__}.")
    missing = [key for key in ("bbox", "score", "class_id", "class_name") if key not in item]
    if missing:
        raise ValueError(f"Detection {index} missing required keys: {missing}.")
    bbox = item["bbox"]
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"Detection {index} bbox must be [x1, y1, x2, y2], got {bbox!r}.")
    metadata = {key: value for key, value in item.items() if key not in {"bbox", "score", "class_id", "class_name"}}
    return Detection(
        bbox=[float(value) for value in bbox],
        score=float(item["score"]),
        class_id=int(item["class_id"]),
        class_name=str(item["class_name"]),
        metadata=metadata,
    )


def _validate_bbox(bbox: Sequence[float], frame_width: int, frame_height: int, index: int) -> None:
    x1, y1, x2, y2 = [float(value) for value in bbox]
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.0 and frame_width > 2 and frame_height > 2:
        raise ValueError(f"Detection {index} bbox appears normalized; pixel xyxy is required.")
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Detection {index} bbox must be xyxy with x2>x1 and y2>y1, got {bbox}.")
    if x2 < 0 or y2 < 0 or x1 > frame_width or y1 > frame_height:
        LOGGER.warning("Detection %s bbox is outside frame bounds %sx%s: %s.", index, frame_width, frame_height, bbox)
