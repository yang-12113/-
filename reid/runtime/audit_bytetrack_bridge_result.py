from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


KEY_FRAMES = [121, 131, 134, 135, 203, 207, 238, 377, 413, 441]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except Exception as exc:
            raise RuntimeError(f"Failed to parse {path}:{line_number}: {exc}") from exc
    return rows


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


def detection_frames_by_index(detection_json: Path) -> dict[int, dict[str, Any]]:
    frames = read_json(detection_json)
    return {int(frame.get("frame_index", pos)): frame for pos, frame in enumerate(frames)}


def audit_track_contract(tracks_jsonl: Path, detection_json: Path) -> dict[str, Any]:
    rows = read_jsonl(tracks_jsonl)
    frames = detection_frames_by_index(detection_json)
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    track_ids = set()
    frame_ids = set()
    source_iou_values = []
    for row_number, row in enumerate(rows, start=1):
        missing = [key for key in ["frame_index", "track_id", "bbox_xyxy", "score"] if key not in row]
        if missing:
            errors.append({"row": row_number, "error": f"missing keys {missing}"})
            continue
        frame_index = int(row["frame_index"])
        track_id = int(row["track_id"])
        bbox = row["bbox_xyxy"]
        if not (isinstance(bbox, list) and len(bbox) == 4):
            errors.append({"row": row_number, "frame_index": frame_index, "error": "bbox_xyxy must have 4 values"})
            continue
        if float(bbox[2]) <= float(bbox[0]) or float(bbox[3]) <= float(bbox[1]):
            errors.append({"row": row_number, "frame_index": frame_index, "error": "bbox has non-positive size"})
        if row.get("source_det_index") is not None:
            det_index = int(row["source_det_index"])
            dets = frames.get(frame_index, {}).get("detections", [])
            if not (0 <= det_index < len(dets)):
                errors.append({"row": row_number, "frame_index": frame_index, "error": "source_det_index out of range"})
            else:
                det_bbox = dets[det_index].get("bbox_xyxy")
                if isinstance(det_bbox, list) and len(det_bbox) == 4:
                    match_iou = iou([float(v) for v in bbox], [float(v) for v in det_bbox])
                    source_iou_values.append(match_iou)
                    if match_iou < 0.50:
                        warnings.append(
                            {
                                "row": row_number,
                                "frame_index": frame_index,
                                "track_id": track_id,
                                "source_det_index": det_index,
                                "source_iou": match_iou,
                            }
                        )
        track_ids.add(track_id)
        frame_ids.add(frame_index)
    expected_frames = set(frames)
    missing_frames = sorted(expected_frames - frame_ids)
    return {
        "tracks_jsonl": str(tracks_jsonl),
        "detection_json": str(detection_json),
        "ok": not errors,
        "line_count": len(rows),
        "frame_count": len(frame_ids),
        "expected_frame_count": len(expected_frames),
        "missing_output_frame_count": len(missing_frames),
        "missing_output_frame_examples": missing_frames[:20],
        "track_id_count": len(track_ids),
        "track_ids": sorted(track_ids),
        "source_iou_min": min(source_iou_values) if source_iou_values else None,
        "source_iou_mean": sum(source_iou_values) / len(source_iou_values) if source_iou_values else None,
        "warnings": warnings[:30],
        "warning_count": len(warnings),
        "errors": errors[:30],
        "error_count": len(errors),
    }


def summarize_runtime_result(label: str, result_dir: Path) -> dict[str, Any]:
    summary_path = result_dir / "run_summary.json"
    state_path = result_dir / "target_state.jsonl"
    event_path = result_dir / "reid_events.jsonl"
    summary = read_json(summary_path) if summary_path.exists() else {}
    states = read_jsonl(state_path) if state_path.exists() else []
    events = read_jsonl(event_path) if event_path.exists() else []
    visibility = Counter(row.get("visibility_state") for row in states)
    target_identity_ids = sorted({row.get("target_identity_id") for row in states if row.get("target_identity_id") is not None})
    keyframes = {
        str(frame): next((row for row in states if int(row.get("frame_index", -1)) == frame), None)
        for frame in KEY_FRAMES
    }
    return {
        "label": label,
        "result_dir": str(result_dir),
        "summary_counts": {
            "num_frames": summary.get("num_frames"),
            "num_tracks_records": summary.get("num_tracks_records"),
            "num_visible_frames": summary.get("num_visible_frames"),
            "num_uncertain_frames": summary.get("num_uncertain_frames"),
            "num_lost_frames": summary.get("num_lost_frames"),
            "num_prediction_frames": summary.get("num_prediction_frames"),
            "tracker_mode": summary.get("tracker_mode"),
            "tracks_jsonl_path": summary.get("tracks_jsonl_path"),
        },
        "visibility_counts": dict(visibility),
        "target_identity_ids": target_identity_ids,
        "target_identity_constant": len(target_identity_ids) <= 1,
        "keyframes": keyframes,
        "event_counts": dict(Counter(row.get("event_type") for row in events)),
    }


def summarize_handoff(handoff_target_state: Path | None) -> dict[str, Any] | None:
    if handoff_target_state is None or not handoff_target_state.exists():
        return None
    rows = read_jsonl(handoff_target_state)
    states = Counter(row.get("state") for row in rows)
    keyframes = {
        str(frame): next((row for row in rows if int(row.get("frame_id", -1)) == frame), None)
        for frame in KEY_FRAMES
    }
    return {
        "target_state": str(handoff_target_state),
        "rows": len(rows),
        "state_counts": dict(states),
        "target_ids": sorted({row.get("target_id") for row in rows if row.get("target_id") is not None}),
        "keyframes": keyframes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit ByteTrack tracks JSONL and compare formal runtime outputs.")
    parser.add_argument("--tracks-jsonl", required=True)
    parser.add_argument("--detection-json", required=True)
    parser.add_argument("--bytetrack-result-dir", required=True)
    parser.add_argument("--baseline-result-dir", required=True)
    parser.add_argument("--handoff-target-state", default=None)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    tracks_jsonl = Path(args.tracks_jsonl).resolve()
    detection_json = Path(args.detection_json).resolve()
    bytetrack_result_dir = Path(args.bytetrack_result_dir).resolve()
    baseline_result_dir = Path(args.baseline_result_dir).resolve()
    handoff_target_state = Path(args.handoff_target_state).resolve() if args.handoff_target_state else None
    out_json = Path(args.out_json).resolve()

    payload = {
        "track_contract": audit_track_contract(tracks_jsonl, detection_json),
        "runtime_results": {
            "bytetrack_bridge": summarize_runtime_result("bytetrack_bridge", bytetrack_result_dir),
            "baseline": summarize_runtime_result("baseline", baseline_result_dir),
        },
        "handoff": summarize_handoff(handoff_target_state),
        "interpretation": (
            "ByteTrack is evaluated only as short-term tracks feeding the formal ReID runtime. "
            "Handoff target_id is reported as smoke output only and is not treated as ground-truth identity."
        ),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
