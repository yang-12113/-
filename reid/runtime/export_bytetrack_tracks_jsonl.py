from __future__ import annotations

import argparse
import inspect
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

try:
    from ultralytics_config import ensure_ultralytics_config_dir
except ImportError:  # pragma: no cover - package import fallback
    from .ultralytics_config import ensure_ultralytics_config_dir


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


def read_json(path: Path) -> Any:
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except UnicodeDecodeError:
            continue
    return json.loads(path.read_text(encoding="utf-8-sig"))


def xyxy_to_xywh(box: list[float]) -> list[float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    return [x1 + w * 0.5, y1 + h * 0.5, w, h]


def box_area(box: list[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def iou(left: list[float], right: list[float]) -> float:
    x1 = max(float(left[0]), float(right[0]))
    y1 = max(float(left[1]), float(right[1]))
    x2 = min(float(left[2]), float(right[2]))
    y2 = min(float(left[3]), float(right[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = box_area(left) + box_area(right) - inter
    return inter / union if union > 0.0 else 0.0


def is_person(det: dict[str, Any]) -> bool:
    return det.get("class_name") == "person" or det.get("class_id") == 0


def person_detections(frame: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    pairs: list[tuple[int, dict[str, Any]]] = []
    for det_index, det in enumerate(frame.get("detections", []) or []):
        if not isinstance(det, dict) or not is_person(det):
            continue
        bbox = det.get("bbox_xyxy")
        if not (isinstance(bbox, list) and len(bbox) == 4):
            continue
        pairs.append((int(det_index), det))
    return pairs


def build_results(detections: list[tuple[int, dict[str, Any]]]) -> _TrackerResults:
    if not detections:
        return _TrackerResults(
            conf=np.zeros((0,), dtype=np.float32),
            xywh=np.zeros((0, 4), dtype=np.float32),
            xyxy=np.zeros((0, 4), dtype=np.float32),
            cls=np.zeros((0,), dtype=np.float32),
        )
    boxes_xyxy = []
    boxes_xywh = []
    scores = []
    classes = []
    for _det_index, det in detections:
        bbox = [float(v) for v in det["bbox_xyxy"]]
        boxes_xyxy.append(bbox)
        boxes_xywh.append(xyxy_to_xywh(bbox))
        scores.append(float(det.get("score", 0.0)))
        classes.append(float(det.get("class_id", 0)))
    return _TrackerResults(
        conf=np.asarray(scores, dtype=np.float32),
        xywh=np.asarray(boxes_xywh, dtype=np.float32),
        xyxy=np.asarray(boxes_xyxy, dtype=np.float32),
        cls=np.asarray(classes, dtype=np.float32),
    )


def best_source_det_index(
    track_box: list[float],
    track_score: float,
    detections: list[tuple[int, dict[str, Any]]],
) -> tuple[int | None, float]:
    best_index: int | None = None
    best_score = -1.0
    best_iou = 0.0
    for det_index, det in detections:
        det_box = [float(v) for v in det["bbox_xyxy"]]
        det_iou = iou(track_box, det_box)
        score_gap = abs(float(det.get("score", 0.0)) - float(track_score))
        combined = det_iou - 0.02 * score_gap
        if combined > best_score:
            best_score = combined
            best_iou = det_iou
            best_index = int(det_index)
    return best_index, float(best_iou)


def make_tracker_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        track_high_thresh=float(args.track_high_thresh),
        track_low_thresh=float(args.track_low_thresh),
        new_track_thresh=float(args.new_track_thresh),
        track_buffer=int(args.track_buffer),
        match_thresh=float(args.match_thresh),
        fuse_score=bool(args.fuse_score),
    )


def read_frame_or_none(cap: cv2.VideoCapture, frame_index: int):
    if not cap.isOpened():
        return None
    pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    if pos != frame_index:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    return frame if ok else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Ultralytics ByteTrack tracks as runtime TrackRecord JSONL.")
    parser.add_argument("--detection-json", required=True)
    parser.add_argument("--video-path", required=True)
    parser.add_argument("--out-jsonl", required=True)
    parser.add_argument("--out-metadata-json", required=True)
    parser.add_argument("--track-high-thresh", type=float, default=0.50)
    parser.add_argument("--track-low-thresh", type=float, default=0.10)
    parser.add_argument("--new-track-thresh", type=float, default=0.60)
    parser.add_argument("--match-thresh", type=float, default=0.80)
    parser.add_argument("--track-buffer", type=int, default=30)
    parser.add_argument("--frame-rate", type=int, default=30)
    parser.add_argument("--fuse-score", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--source-iou-warning-thresh", type=float, default=0.50)
    args = parser.parse_args()

    detection_json = Path(args.detection_json).resolve()
    video_path = Path(args.video_path).resolve()
    out_jsonl = Path(args.out_jsonl).resolve()
    out_metadata_json = Path(args.out_metadata_json).resolve()

    if not detection_json.exists():
        raise FileNotFoundError(f"Missing detection JSON: {detection_json}")
    if not video_path.exists():
        raise FileNotFoundError(f"Missing video: {video_path}")

    ensure_ultralytics_config_dir()
    from ultralytics.trackers.byte_tracker import BYTETracker  # noqa: WPS433
    import ultralytics  # noqa: WPS433

    frames = read_json(detection_json)
    if not isinstance(frames, list):
        raise ValueError(f"Detection JSON root must be a list: {detection_json}")

    tracker = BYTETracker(make_tracker_args(args), frame_rate=int(args.frame_rate))
    cap = cv2.VideoCapture(str(video_path))

    out_rows: list[dict[str, Any]] = []
    track_ids: set[int] = set()
    frame_track_counts: dict[int, int] = {}
    source_iou_values: list[float] = []
    low_source_iou_rows: list[dict[str, Any]] = []
    empty_output_frames = 0
    total_person_detections = 0

    for pos, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ValueError(f"Frame record at position {pos} is not an object")
        frame_index = int(frame.get("frame_index", pos))
        detections = person_detections(frame)
        total_person_detections += len(detections)
        results = build_results(detections)
        img = read_frame_or_none(cap, frame_index)
        outputs = tracker.update(results, img=img)
        if len(outputs) == 0:
            empty_output_frames += 1
            frame_track_counts[frame_index] = 0
            continue
        frame_track_counts[frame_index] = int(len(outputs))
        for item in outputs:
            if len(item) < 6:
                continue
            x1, y1, x2, y2, track_id, score = item[:6]
            bbox = [float(x1), float(y1), float(x2), float(y2)]
            source_det_index, source_iou = best_source_det_index(bbox, float(score), detections)
            source_iou_values.append(source_iou)
            if source_iou < float(args.source_iou_warning_thresh):
                low_source_iou_rows.append(
                    {
                        "frame_index": frame_index,
                        "track_id": int(track_id),
                        "bbox_xyxy": bbox,
                        "score": float(score),
                        "source_det_index": source_det_index,
                        "source_iou": source_iou,
                    }
                )
            track_ids.add(int(track_id))
            out_rows.append(
                {
                    "frame_index": frame_index,
                    "track_id": int(track_id),
                    "bbox_xyxy": bbox,
                    "score": float(score),
                    "source_det_index": source_det_index,
                    "source_iou": source_iou,
                    "tracker": "bytetrack",
                }
            )

    cap.release()

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_metadata_json.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in out_rows), encoding="utf-8")

    metadata = {
        "created_at_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "python_executable": sys.executable,
        "ultralytics_version": getattr(ultralytics, "__version__", None),
        "bytetrack_source_file": inspect.getsourcefile(BYTETracker),
        "detection_json": str(detection_json),
        "video_path": str(video_path),
        "out_jsonl": str(out_jsonl),
        "parameters": {
            "track_high_thresh": float(args.track_high_thresh),
            "track_low_thresh": float(args.track_low_thresh),
            "new_track_thresh": float(args.new_track_thresh),
            "match_thresh": float(args.match_thresh),
            "track_buffer": int(args.track_buffer),
            "frame_rate": int(args.frame_rate),
            "fuse_score": bool(args.fuse_score),
        },
        "frame_count": len(frames),
        "total_person_detections": int(total_person_detections),
        "track_record_count": len(out_rows),
        "track_id_count": len(track_ids),
        "track_ids": sorted(track_ids),
        "empty_output_frame_count": int(empty_output_frames),
        "frame_track_count_min": min(frame_track_counts.values()) if frame_track_counts else None,
        "frame_track_count_max": max(frame_track_counts.values()) if frame_track_counts else None,
        "source_iou_min": min(source_iou_values) if source_iou_values else None,
        "source_iou_mean": float(np.mean(source_iou_values)) if source_iou_values else None,
        "low_source_iou_count": len(low_source_iou_rows),
        "low_source_iou_examples": low_source_iou_rows[:20],
        "contract": {
            "consumer": "reid/runtime/run_case_runtime_cli.py --tracks-jsonl",
            "required_keys": ["frame_index", "track_id", "bbox_xyxy", "score"],
            "optional_keys": ["source_det_index", "source_iou", "tracker"],
            "bbox_format": "pixel xyxy",
        },
    }
    out_metadata_json.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
