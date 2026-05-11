from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

try:
    from ultralytics_config import ensure_ultralytics_config_dir
except ImportError:  # pragma: no cover - package import fallback
    from .ultralytics_config import ensure_ultralytics_config_dir


RUNTIME_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = RUNTIME_DIR.parents[1]
DEFAULT_DETECTION_JSON = PROJECT_ROOT / "docs" / "delivery" / "mp4_detector_test.json"
DEFAULT_VIDEO = None  # must be provided via --video-path argument


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def detect_ultralytics() -> dict[str, object]:
    result: dict[str, object] = {}
    ensure_ultralytics_config_dir()
    try:
        import ultralytics  # type: ignore

        result["ultralytics_available"] = True
        result["ultralytics_version"] = getattr(ultralytics, "__version__", "unknown")
    except Exception as exc:  # pragma: no cover - diagnostic script
        result["ultralytics_available"] = False
        result["ultralytics_error"] = repr(exc)

    try:
        byte_spec = importlib.util.find_spec("ultralytics.trackers.byte_tracker")
        trackers_spec = importlib.util.find_spec("ultralytics.trackers")
    except Exception as exc:  # pragma: no cover - diagnostic script
        byte_spec = None
        trackers_spec = None
        result["ultralytics_tracker_probe_error"] = repr(exc)
    result["ultralytics_trackers_available"] = trackers_spec is not None
    result["byte_tracker_available"] = byte_spec is not None
    result["byte_tracker_origin"] = byte_spec.origin if byte_spec is not None else None

    tracker_yaml_candidates = [
        PROJECT_ROOT / ".venv" / "Lib" / "site-packages" / "ultralytics" / "cfg" / "trackers" / "bytetrack.yaml",
        PROJECT_ROOT / ".venv_reid" / "Lib" / "site-packages" / "ultralytics" / "cfg" / "trackers" / "bytetrack.yaml",
    ]
    existing = [str(path) for path in tracker_yaml_candidates if path.exists()]
    result["bytetrack_yaml_candidates"] = [str(path) for path in tracker_yaml_candidates]
    result["bytetrack_yaml_existing"] = existing
    result["bytetrack_yaml_available"] = bool(existing)
    return result


def audit_detection_json(path: Path) -> dict[str, object]:
    frames = read_json(path)
    if not isinstance(frames, list):
        return {"ok": False, "reason": "detection JSON root is not a list"}

    frame_count = len(frames)
    person_count = 0
    bad_frames = []
    score_values = []
    for pos, frame in enumerate(frames):
        if not isinstance(frame, dict):
            bad_frames.append({"index": pos, "reason": "frame is not object"})
            continue
        detections = frame.get("detections", [])
        if not isinstance(detections, list):
            bad_frames.append({"frame_index": frame.get("frame_index"), "reason": "detections is not list"})
            continue
        for det_index, det in enumerate(detections):
            if not isinstance(det, dict):
                bad_frames.append({"frame_index": frame.get("frame_index"), "det_index": det_index, "reason": "det is not object"})
                continue
            is_person = det.get("class_name") == "person" or det.get("class_id") == 0
            if not is_person:
                continue
            bbox = det.get("bbox_xyxy")
            score = det.get("score")
            if not (isinstance(bbox, list) and len(bbox) == 4):
                bad_frames.append({"frame_index": frame.get("frame_index"), "det_index": det_index, "reason": "missing bbox_xyxy[4]"})
                continue
            try:
                [float(v) for v in bbox]
                score_values.append(float(score))
            except Exception:
                bad_frames.append({"frame_index": frame.get("frame_index"), "det_index": det_index, "reason": "bbox/score not numeric"})
                continue
            person_count += 1

    return {
        "ok": not bad_frames,
        "frame_count": frame_count,
        "person_detection_count": person_count,
        "score_min": min(score_values) if score_values else None,
        "score_max": max(score_values) if score_values else None,
        "bad_record_count": len(bad_frames),
        "bad_record_examples": bad_frames[:10],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Readiness audit for wiring ByteTrack into ReID runtime.")
    parser.add_argument("--detection-json", default=str(DEFAULT_DETECTION_JSON))
    parser.add_argument("--video-path", default=str(DEFAULT_VIDEO))
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    detection_json = Path(args.detection_json).resolve()
    video_path = Path(args.video_path).resolve()

    payload = {
        "project_root": str(PROJECT_ROOT),
        "python_executable": sys.executable,
        "detection_json": str(detection_json),
        "detection_json_exists": detection_json.exists(),
        "video_path": str(video_path),
        "video_exists": video_path.exists(),
        "ultralytics": detect_ultralytics(),
        "detection_schema": audit_detection_json(detection_json) if detection_json.exists() else {"ok": False, "reason": "missing detection json"},
        "required_adapter_contract": {
            "output_type": "list[schemas.TrackRecord]",
            "fields": ["frame_index", "track_id", "bbox_xyxy", "score", "source_det_index"],
            "do_not_change": ["IdentityRegistry", "IdentityManager", "TargetState schema", "YOLO detector outputs"],
        },
        "ready_for_next_step": False,
        "next_step": "Implement ByteTrack -> TrackRecord conversion in track_adapter.build_tracks(...) after choosing the runtime Python environment.",
    }
    payload["ready_for_next_step"] = bool(
        payload["detection_json_exists"]
        and payload["video_exists"]
        and payload["ultralytics"].get("byte_tracker_available")
        and payload["ultralytics"].get("bytetrack_yaml_available")
        and payload["detection_schema"].get("ok")
    )

    text = json.dumps(payload, ensure_ascii=False, indent=2)
    print(text)
    if args.out_json:
        out = Path(args.out_json).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
