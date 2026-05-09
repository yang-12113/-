from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO

from detector_mainline_common import (
    DOCS_ROOT,
    PROJECT_ROOT,
    assert_project_venv,
    ensure_dir,
    ensure_within,
)

RUNTIME_ROOT = PROJECT_ROOT / "reid" / "runtime"
if str(RUNTIME_ROOT) not in sys.path:
    sys.path.insert(0, str(RUNTIME_ROOT))
from track_adapter import sanitize_detection_frames

DEFAULT_VIDEO = None  # must be provided via --video argument
DEFAULT_MODEL = Path(
    r"D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt"
).resolve()
DEFAULT_OUT_JSON = (DOCS_ROOT / "video_detection_json" / "case01_reentry_real_yolo.json").resolve()
PERSON_CLASS_ID = 0
PERSON_CLASS_NAME = "person"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to input video file.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--imgsz", type=int, default=896)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.60)
    parser.add_argument("--device", default="0")
    parser.add_argument("--sanitize-out-json", default=None, help="Optional sanitized sidecar JSON path; raw --out-json is not replaced.")
    parser.add_argument("--sanitizer-report-json", default=None, help="Optional sanitizer report JSON path.")
    parser.add_argument("--sanitizer-containment-overlap-thresh", type=float, default=0.90)
    parser.add_argument("--sanitizer-score-gap-thresh", type=float, default=0.18)
    return parser


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def make_detection(xyxy: list[float], score: float, width: int, height: int) -> dict[str, Any]:
    x1, y1, x2, y2 = xyxy
    x1 = clamp(float(x1), 0.0, float(width))
    y1 = clamp(float(y1), 0.0, float(height))
    x2 = clamp(float(x2), 0.0, float(width))
    y2 = clamp(float(y2), 0.0, float(height))
    return {
        "bbox_xyxy": [x1, y1, x2, y2],
        "score": float(score),
        "class_name": PERSON_CLASS_NAME,
        "class_id": PERSON_CLASS_ID,
    }


def sort_detections(detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        detections,
        key=lambda item: (
            -float(item["score"]),
            float(item["bbox_xyxy"][0]),
            float(item["bbox_xyxy"][1]),
            float(item["bbox_xyxy"][2]),
            float(item["bbox_xyxy"][3]),
        ),
    )


def validate_records(
    *,
    records: list[dict[str, Any]],
    expected_frame_count: int,
    width: int,
    height: int,
) -> None:
    if len(records) != expected_frame_count:
        raise RuntimeError(
            f"Frame record count mismatch: expected={expected_frame_count} actual={len(records)}"
        )

    for expected_index, record in enumerate(records):
        frame_index = record.get("frame_index")
        if frame_index != expected_index:
            raise RuntimeError(f"frame_index mismatch at position {expected_index}: {frame_index}")

        detections = record.get("detections")
        if not isinstance(detections, list):
            raise RuntimeError(f"detections must be a list at frame {expected_index}")

        for detection in detections:
            keys = set(detection.keys())
            if keys != {"bbox_xyxy", "score", "class_name", "class_id"}:
                raise RuntimeError(
                    f"Unexpected detection keys at frame {expected_index}: {sorted(keys)}"
                )
            if detection["class_name"] != PERSON_CLASS_NAME or detection["class_id"] != PERSON_CLASS_ID:
                raise RuntimeError(f"Non-person detection found at frame {expected_index}")

            x1, y1, x2, y2 = detection["bbox_xyxy"]
            if not (0.0 <= x1 <= width and 0.0 <= x2 <= width and 0.0 <= y1 <= height and 0.0 <= y2 <= height):
                raise RuntimeError(
                    f"bbox outside original video coords at frame {expected_index}: {detection['bbox_xyxy']}"
                )
            if x2 < x1 or y2 < y1:
                raise RuntimeError(
                    f"Invalid bbox ordering at frame {expected_index}: {detection['bbox_xyxy']}"
                )
            score = float(detection["score"])
            if not (0.0 <= score <= 1.0):
                raise RuntimeError(f"Invalid score at frame {expected_index}: {score}")


def main() -> int:
    assert_project_venv()

    parser = build_parser()
    args = parser.parse_args()

    video_path = Path(args.video).resolve()
    model_path = Path(args.model).resolve()
    out_json = Path(args.out_json).resolve()
    tmp_json = out_json.with_suffix(out_json.suffix + ".tmp")

    if not video_path.exists():
        raise FileNotFoundError(f"Video does not exist: {video_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model does not exist: {model_path}")

    ensure_within(out_json.parent, DOCS_ROOT, "output directory")
    ensure_dir(out_json.parent)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    metadata_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        raise RuntimeError(f"Invalid fps from video metadata: {fps}")
    if metadata_frame_count <= 0:
        raise RuntimeError(f"Invalid frame count from video metadata: {metadata_frame_count}")
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid video size from metadata: width={width} height={height}")

    model = YOLO(str(model_path))
    records: list[dict[str, Any]] = []
    frame_index = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            results = model.predict(
                source=frame,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                device=args.device,
                classes=[PERSON_CLASS_ID],
                verbose=False,
                save=False,
                stream=False,
            )
            result = results[0]

            detections: list[dict[str, Any]] = []
            if result.boxes is not None and len(result.boxes) > 0:
                xyxy_tensor = result.boxes.xyxy.cpu()
                conf_tensor = result.boxes.conf.cpu()
                cls_tensor = result.boxes.cls.cpu()
                for xyxy, score, cls_id in zip(xyxy_tensor.tolist(), conf_tensor.tolist(), cls_tensor.tolist()):
                    if int(cls_id) != PERSON_CLASS_ID:
                        continue
                    detections.append(make_detection(xyxy=xyxy, score=float(score), width=width, height=height))

            records.append(
                {
                    "frame_index": frame_index,
                    "timestamp": frame_index / fps,
                    "detections": sort_detections(detections),
                }
            )
            frame_index += 1
    finally:
        cap.release()

    actual_frame_count = frame_index
    if actual_frame_count != metadata_frame_count:
        raise RuntimeError(
            f"Decoded frame count mismatch: metadata={metadata_frame_count} decoded={actual_frame_count}"
        )

    validate_records(
        records=records,
        expected_frame_count=metadata_frame_count,
        width=width,
        height=height,
    )

    if tmp_json.exists():
        tmp_json.unlink()
    try:
        tmp_json.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        payload = json.loads(tmp_json.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise RuntimeError("Output JSON is not a top-level array")
        if len(payload) != metadata_frame_count:
            raise RuntimeError(
                f"Persisted JSON length mismatch: expected={metadata_frame_count} actual={len(payload)}"
            )
        tmp_json.replace(out_json)
    except Exception:
        if tmp_json.exists():
            tmp_json.unlink()
        raise

    sanitizer_summary = None
    sanitize_out_json = Path(args.sanitize_out_json).resolve() if args.sanitize_out_json else None
    sanitizer_report_json = Path(args.sanitizer_report_json).resolve() if args.sanitizer_report_json else None
    if sanitize_out_json:
        ensure_within(sanitize_out_json.parent, DOCS_ROOT, "sanitized output directory")
        ensure_dir(sanitize_out_json.parent)
        sanitized_records, sanitizer_events, sanitizer_summary = sanitize_detection_frames(
            records,
            enabled=True,
            containment_overlap_thresh=float(args.sanitizer_containment_overlap_thresh),
            score_gap_thresh=float(args.sanitizer_score_gap_thresh),
        )
        validate_records(
            records=sanitized_records,
            expected_frame_count=metadata_frame_count,
            width=width,
            height=height,
        )
        sanitize_tmp_json = sanitize_out_json.with_suffix(sanitize_out_json.suffix + ".tmp")
        if sanitize_tmp_json.exists():
            sanitize_tmp_json.unlink()
        try:
            sanitize_tmp_json.write_text(json.dumps(sanitized_records, ensure_ascii=False, indent=2), encoding="utf-8")
            sanitize_tmp_json.replace(sanitize_out_json)
        except Exception:
            if sanitize_tmp_json.exists():
                sanitize_tmp_json.unlink()
            raise

        if sanitizer_report_json:
            ensure_within(sanitizer_report_json.parent, DOCS_ROOT, "sanitizer report directory")
            ensure_dir(sanitizer_report_json.parent)
            report_payload = {
                "raw_json": str(out_json),
                "sanitized_json": str(sanitize_out_json),
                "summary": sanitizer_summary,
                "event_count": len(sanitizer_events),
                "events": sanitizer_events,
            }
            sanitizer_report_json.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "video_path": str(video_path),
        "out_json": str(out_json),
        "video_total_frames": metadata_frame_count,
        "json_frame_records": len(records),
        "all_frames_output": len(records) == metadata_frame_count,
        "person_only_without_tracking": True,
        "fps": fps,
        "width": width,
        "height": height,
        "project_root": str(PROJECT_ROOT),
        "model_path": str(model_path),
        "sanitize_out_json": str(sanitize_out_json) if sanitize_out_json else None,
        "sanitizer_report_json": str(sanitizer_report_json) if sanitizer_report_json else None,
        "sanitizer_summary": sanitizer_summary,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
