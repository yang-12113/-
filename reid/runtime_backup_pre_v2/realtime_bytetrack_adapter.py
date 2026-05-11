from __future__ import annotations

import argparse
import inspect
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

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


def _read_json(path: Path) -> Any:
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except UnicodeDecodeError:
            continue
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _xyxy_to_xywh(box: Iterable[float]) -> list[float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    return [x1 + w * 0.5, y1 + h * 0.5, w, h]


def _box_area(box: Iterable[float]) -> float:
    x1, y1, x2, y2 = [float(v) for v in box]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _iou(left: Iterable[float], right: Iterable[float]) -> float:
    l = [float(v) for v in left]
    r = [float(v) for v in right]
    x1 = max(l[0], r[0])
    y1 = max(l[1], r[1])
    x2 = min(l[2], r[2])
    y2 = min(l[3], r[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = _box_area(l) + _box_area(r) - inter
    return inter / union if union > 0 else 0.0


def _is_person_detection(det: dict[str, Any]) -> bool:
    return det.get("class_name") == "person" or int(det.get("class_id", -1)) == 0


def _person_detections(frame_record: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    out: list[tuple[int, dict[str, Any]]] = []
    for det_index, det in enumerate(frame_record.get("detections", []) or []):
        if not isinstance(det, dict) or not _is_person_detection(det):
            continue
        bbox = det.get("bbox_xyxy")
        if isinstance(bbox, list) and len(bbox) == 4:
            out.append((int(det_index), det))
    return out


def _build_results(detections: list[tuple[int, dict[str, Any]]]) -> _TrackerResults:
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
    for _idx, det in detections:
        box = [float(v) for v in det["bbox_xyxy"]]
        xyxy.append(box)
        xywh.append(_xyxy_to_xywh(box))
        conf.append(float(det.get("score", 0.0)))
        cls.append(float(det.get("class_id", 0)))
    return _TrackerResults(
        conf=np.asarray(conf, dtype=np.float32),
        xywh=np.asarray(xywh, dtype=np.float32),
        xyxy=np.asarray(xyxy, dtype=np.float32),
        cls=np.asarray(cls, dtype=np.float32),
    )


def _best_source_det_index(
    track_box: list[float],
    track_score: float,
    detections: list[tuple[int, dict[str, Any]]],
) -> tuple[int | None, float]:
    best_index: int | None = None
    best_score = -1.0
    best_iou = 0.0
    for det_index, det in detections:
        det_box = [float(v) for v in det["bbox_xyxy"]]
        det_iou = _iou(track_box, det_box)
        score_gap = abs(float(det.get("score", 0.0)) - float(track_score))
        combined = det_iou - 0.02 * score_gap
        if combined > best_score:
            best_score = combined
            best_iou = det_iou
            best_index = int(det_index)
    return best_index, float(best_iou)


def _make_args(
    *,
    track_high_thresh: float,
    track_low_thresh: float,
    new_track_thresh: float,
    match_thresh: float,
    track_buffer: int,
    fuse_score: bool,
    gmc_method: str = "sparseOptFlow",
    proximity_thresh: float = 0.50,
    appearance_thresh: float = 0.25,
    with_reid: bool = False,
    model: str = "auto",
) -> SimpleNamespace:
    return SimpleNamespace(
        track_high_thresh=float(track_high_thresh),
        track_low_thresh=float(track_low_thresh),
        new_track_thresh=float(new_track_thresh),
        match_thresh=float(match_thresh),
        track_buffer=int(track_buffer),
        fuse_score=bool(fuse_score),
        gmc_method=str(gmc_method),
        proximity_thresh=float(proximity_thresh),
        appearance_thresh=float(appearance_thresh),
        with_reid=bool(with_reid),
        model=str(model),
    )


class RealtimeByteTrackAdapter:
    """Frame-by-frame ByteTrack adapter for future realtime target_state bridge work.

    This wraps Ultralytics BYTETracker without modifying its internals. It consumes
    detector records in the same bbox_xyxy/score/class schema used by the current
    detector JSON and emits runtime TrackRecord-compatible dictionaries.
    """

    def __init__(
        self,
        *,
        tracker_type: str = "bytetrack",
        frame_rate: int = 30,
        track_high_thresh: float = 0.50,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.60,
        match_thresh: float = 0.80,
        track_buffer: int = 30,
        fuse_score: bool = True,
        gmc_method: str = "sparseOptFlow",
        proximity_thresh: float = 0.50,
        appearance_thresh: float = 0.25,
        with_reid: bool = False,
        model: str = "auto",
    ) -> None:
        ensure_ultralytics_config_dir()
        from ultralytics.trackers.byte_tracker import BYTETracker  # noqa: WPS433
        import ultralytics  # noqa: WPS433

        tracker_type = str(tracker_type).lower()
        if tracker_type == "bytetrack":
            tracker_cls = BYTETracker
        elif tracker_type == "botsort":
            from ultralytics.trackers.bot_sort import BOTSORT  # noqa: WPS433

            tracker_cls = BOTSORT
        else:
            raise ValueError(f"Unsupported tracker_type={tracker_type!r}. Use bytetrack or botsort.")

        self.tracker_type = tracker_type
        self._tracker_cls = tracker_cls
        self._ultralytics_version = getattr(ultralytics, "__version__", None)
        self.frame_rate = int(frame_rate)
        self.params = {
            "tracker_type": tracker_type,
            "track_high_thresh": float(track_high_thresh),
            "track_low_thresh": float(track_low_thresh),
            "new_track_thresh": float(new_track_thresh),
            "match_thresh": float(match_thresh),
            "track_buffer": int(track_buffer),
            "fuse_score": bool(fuse_score),
            "gmc_method": str(gmc_method),
            "proximity_thresh": float(proximity_thresh),
            "appearance_thresh": float(appearance_thresh),
            "with_reid": bool(with_reid),
            "model": str(model),
        }
        tracker_args = {key: value for key, value in self.params.items() if key != "tracker_type"}
        self.tracker = tracker_cls(_make_args(**tracker_args), frame_rate=self.frame_rate)

    def update(
        self,
        *,
        frame_index: int,
        frame_bgr,
        detections: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        pairs = [(idx, det) for idx, det in enumerate(detections) if isinstance(det, dict) and _is_person_detection(det)]
        pairs = [(idx, det) for idx, det in pairs if isinstance(det.get("bbox_xyxy"), list) and len(det["bbox_xyxy"]) == 4]
        results = _build_results(pairs)
        outputs = self.tracker.update(results, img=frame_bgr)
        rows: list[dict[str, Any]] = []
        for item in outputs:
            if len(item) < 6:
                continue
            x1, y1, x2, y2, track_id, score = item[:6]
            bbox = [float(x1), float(y1), float(x2), float(y2)]
            source_det_index, source_iou = _best_source_det_index(bbox, float(score), pairs)
            rows.append(
                {
                    "frame_index": int(frame_index),
                    "track_id": int(track_id),
                    "bbox_xyxy": bbox,
                    "score": float(score),
                    "source_det_index": source_det_index,
                    "source_iou": source_iou,
                    "tracker": f"{self.tracker_type}_realtime_adapter",
                }
            )
        return rows

    def metadata(self) -> dict[str, Any]:
        return {
            "adapter": "RealtimeByteTrackAdapter",
            "tracker_type": self.tracker_type,
            "ultralytics_version": self._ultralytics_version,
            "tracker_source_file": inspect.getsourcefile(self._tracker_cls),
            "frame_rate": self.frame_rate,
            "parameters": self.params,
            "contract": {
                "bbox_format": "pixel xyxy",
                "required_output_keys": ["frame_index", "track_id", "bbox_xyxy", "score"],
                "consumer": "reid/runtime/run_case_runtime_cli.py TrackRecord-compatible stream",
            },
        }


def _read_frame_or_none(cap: cv2.VideoCapture, frame_index: int):
    if not cap.isOpened():
        return None
    pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    if pos != frame_index:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    return frame if ok else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test the realtime ByteTrack adapter from an existing detector JSON.")
    parser.add_argument("--detection-json", required=True)
    parser.add_argument("--video-path", required=True)
    parser.add_argument("--out-jsonl", required=True)
    parser.add_argument("--out-metadata-json", required=True)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means all frames from the detection JSON.")
    parser.add_argument("--tracker-type", choices=["bytetrack", "botsort"], default="bytetrack")
    parser.add_argument("--frame-rate", type=int, default=30)
    parser.add_argument("--track-high-thresh", type=float, default=0.50)
    parser.add_argument("--track-low-thresh", type=float, default=0.10)
    parser.add_argument("--new-track-thresh", type=float, default=0.60)
    parser.add_argument("--match-thresh", type=float, default=0.80)
    parser.add_argument("--track-buffer", type=int, default=30)
    parser.add_argument("--fuse-score", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gmc-method", default="sparseOptFlow")
    parser.add_argument("--proximity-thresh", type=float, default=0.50)
    parser.add_argument("--appearance-thresh", type=float, default=0.25)
    parser.add_argument("--with-reid", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--botsort-model", default="auto")
    args = parser.parse_args()

    detection_json = Path(args.detection_json).resolve()
    video_path = Path(args.video_path).resolve()
    out_jsonl = Path(args.out_jsonl).resolve()
    out_metadata_json = Path(args.out_metadata_json).resolve()
    if not detection_json.exists():
        raise FileNotFoundError(f"Missing detection JSON: {detection_json}")
    if not video_path.exists():
        raise FileNotFoundError(f"Missing video: {video_path}")

    frames = _read_json(detection_json)
    if not isinstance(frames, list):
        raise ValueError(f"Detection JSON root must be a frame list: {detection_json}")
    if int(args.max_frames) > 0:
        frames = frames[: int(args.max_frames)]

    adapter = RealtimeByteTrackAdapter(
        tracker_type=args.tracker_type,
        frame_rate=int(args.frame_rate),
        track_high_thresh=float(args.track_high_thresh),
        track_low_thresh=float(args.track_low_thresh),
        new_track_thresh=float(args.new_track_thresh),
        match_thresh=float(args.match_thresh),
        track_buffer=int(args.track_buffer),
        fuse_score=bool(args.fuse_score),
        gmc_method=args.gmc_method,
        proximity_thresh=float(args.proximity_thresh),
        appearance_thresh=float(args.appearance_thresh),
        with_reid=bool(args.with_reid),
        model=args.botsort_model,
    )
    cap = cv2.VideoCapture(str(video_path))
    rows: list[dict[str, Any]] = []
    empty_frames = 0
    for pos, frame_record in enumerate(frames):
        frame_index = int(frame_record.get("frame_index", pos))
        frame_bgr = _read_frame_or_none(cap, frame_index)
        detections = list(frame_record.get("detections", []) or [])
        frame_rows = adapter.update(frame_index=frame_index, frame_bgr=frame_bgr, detections=detections)
        if not frame_rows:
            empty_frames += 1
        rows.extend(frame_rows)
    cap.release()

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_metadata_json.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    metadata = {
        **adapter.metadata(),
        "created_at_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "python_executable": sys.executable,
        "detection_json": str(detection_json),
        "video_path": str(video_path),
        "out_jsonl": str(out_jsonl),
        "frame_count": len(frames),
        "track_record_count": len(rows),
        "track_id_count": len({int(row["track_id"]) for row in rows}),
        "empty_output_frame_count": int(empty_frames),
    }
    out_metadata_json.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
