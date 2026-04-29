"""Unified ByteTrack / BoT-SORT wrapper.

YOLO + ReID integration code should call TrackerWrapper.update() and should
not modify ByteTrack or BoT-SORT internals.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

try:
    from .ultralytics_config import ensure_ultralytics_config_dir
except ImportError:  # pragma: no cover - direct script fallback
    from ultralytics_config import ensure_ultralytics_config_dir


@dataclass
class _TrackerResults:
    conf: np.ndarray
    xywh: np.ndarray
    xyxy: np.ndarray
    cls: np.ndarray

    def __len__(self) -> int:
        return int(len(self.conf))

    def __getitem__(self, item) -> "_TrackerResults":
        return _TrackerResults(
            conf=np.atleast_1d(self.conf[item]).astype(np.float32),
            xywh=np.atleast_2d(self.xywh[item]).astype(np.float32),
            xyxy=np.atleast_2d(self.xyxy[item]).astype(np.float32),
            cls=np.atleast_1d(self.cls[item]).astype(np.float32),
        )


class TrackerWrapper:
    def __init__(
        self,
        tracker_type: str = "bytetrack",
        frame_rate: int = 30,
        track_buffer: int = 30,
        track_high_thresh: float = 0.5,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.6,
        match_thresh: float = 0.8,
    ) -> None:
        tracker_type = str(tracker_type).lower()
        if tracker_type not in {"bytetrack", "botsort"}:
            raise ValueError("tracker_type must be 'bytetrack' or 'botsort'.")
        self.tracker_type = tracker_type
        self.frame_rate = int(frame_rate)
        self.args = SimpleNamespace(
            track_high_thresh=float(track_high_thresh),
            track_low_thresh=float(track_low_thresh),
            new_track_thresh=float(new_track_thresh),
            track_buffer=int(track_buffer),
            match_thresh=float(match_thresh),
            fuse_score=True,
            proximity_thresh=0.5,
            appearance_thresh=0.8,
            with_reid=False,
            model="auto",
            gmc_method="sparseOptFlow",
        )
        self._tracker = self._create_tracker()

    @property
    def source(self) -> str:
        return self.tracker_type

    def update(
        self,
        frame: np.ndarray,
        detections: Iterable[Any],
        embeddings: Optional[Dict[int, np.ndarray]] = None,
        timestamp: float = 0.0,
    ) -> List[Dict[str, Any]]:
        detections = list(detections)
        results = self._build_results(detections)
        outputs = self._tracker.update(results, img=frame)

        tracks: List[Dict[str, Any]] = []
        for item in outputs:
            if len(item) < 6:
                continue
            x1, y1, x2, y2, track_id, score = item[:6]
            detection_index = int(item[7]) if len(item) > 7 else -1
            embedding = None
            if embeddings and 0 <= detection_index < len(detections):
                embedding = embeddings.get(detection_index)
            tracks.append(
                {
                    "track_id": int(track_id),
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "score": float(score),
                    "state": "tracked",
                    "embedding": embedding,
                    "timestamp": float(timestamp),
                    "source": self.source,
                }
            )
        return tracks

    def _create_tracker(self):
        ensure_ultralytics_config_dir()
        if self.tracker_type == "bytetrack":
            from ultralytics.trackers.byte_tracker import BYTETracker

            return BYTETracker(self.args, frame_rate=self.frame_rate)
        from ultralytics.trackers.bot_sort import BOTSORT

        return BOTSORT(self.args, frame_rate=self.frame_rate)

    def _build_results(self, detections: List[Any]) -> _TrackerResults:
        if not detections:
            return _TrackerResults(
                conf=np.zeros((0,), dtype=np.float32),
                xywh=np.zeros((0, 4), dtype=np.float32),
                xyxy=np.zeros((0, 4), dtype=np.float32),
                cls=np.zeros((0,), dtype=np.float32),
            )
        xywh = []
        xyxy = []
        conf = []
        cls = []
        for detection in detections:
            xywh.append(_xyxy_to_xywh(detection.bbox))
            xyxy.append([float(value) for value in detection.bbox])
            conf.append(float(detection.score))
            cls.append(float(detection.class_id))
        return _TrackerResults(
            conf=np.asarray(conf, dtype=np.float32),
            xywh=np.asarray(xywh, dtype=np.float32),
            xyxy=np.asarray(xyxy, dtype=np.float32),
            cls=np.asarray(cls, dtype=np.float32),
        )


def _xyxy_to_xywh(bbox: Iterable[float]) -> List[float]:
    x1, y1, x2, y2 = [float(value) for value in bbox]
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    return [x1 + width / 2.0, y1 + height / 2.0, width, height]
