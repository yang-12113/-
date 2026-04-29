from __future__ import annotations

import argparse
import json
from pathlib import Path


REQUIRED_KEYS = ["frame_index", "track_id", "bbox_xyxy", "score"]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_detection_counts(path: Path | None) -> dict[int, int]:
    if path is None:
        return {}
    frames = read_json(path)
    counts: dict[int, int] = {}
    for frame in frames:
        if not isinstance(frame, dict):
            continue
        frame_index = int(frame.get("frame_index", -1))
        detections = frame.get("detections", []) or []
        counts[frame_index] = len(detections) if isinstance(detections, list) else 0
    return counts


def check_tracks(path: Path, detection_json: Path | None = None) -> dict[str, object]:
    detection_counts = load_detection_counts(detection_json)
    errors = []
    warnings = []
    line_count = 0
    frame_indexes: set[int] = set()
    track_ids: set[int] = set()
    none_source_det_index = 0

    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        line_count += 1
        try:
            row = json.loads(line)
        except Exception as exc:
            errors.append({"line_number": line_number, "reason": f"json parse failed: {exc}"})
            continue
        missing = [key for key in REQUIRED_KEYS if key not in row]
        if missing:
            errors.append({"line_number": line_number, "reason": f"missing required keys: {missing}"})
            continue
        try:
            frame_index = int(row["frame_index"])
            track_id = int(row["track_id"])
            bbox = [float(v) for v in row["bbox_xyxy"]]
            score = float(row["score"])
        except Exception as exc:
            errors.append({"line_number": line_number, "reason": f"type conversion failed: {exc}"})
            continue
        if len(bbox) != 4:
            errors.append({"line_number": line_number, "reason": "bbox_xyxy must contain 4 values"})
            continue
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            errors.append({"line_number": line_number, "reason": "bbox_xyxy has non-positive area"})
        if not (0.0 <= score <= 1.0):
            warnings.append({"line_number": line_number, "reason": f"score outside [0,1]: {score}"})

        source_det_index = row.get("source_det_index")
        if source_det_index is None:
            none_source_det_index += 1
        elif detection_counts:
            det_index = int(source_det_index)
            det_count = detection_counts.get(frame_index)
            if det_count is None:
                errors.append({"line_number": line_number, "reason": f"frame_index {frame_index} not present in detection json"})
            elif det_index < 0 or det_index >= det_count:
                errors.append(
                    {
                        "line_number": line_number,
                        "reason": f"source_det_index {det_index} outside detection count {det_count}",
                    }
                )

        frame_indexes.add(frame_index)
        track_ids.add(track_id)

    return {
        "ok": not errors,
        "tracks_jsonl": str(path),
        "detection_json": str(detection_json) if detection_json is not None else None,
        "line_count": line_count,
        "frame_count": len(frame_indexes),
        "track_id_count": len(track_ids),
        "none_source_det_index_count": none_source_det_index,
        "errors": errors[:50],
        "error_count": len(errors),
        "warnings": warnings[:50],
        "warning_count": len(warnings),
        "contract": {
            "required_keys": REQUIRED_KEYS,
            "bbox_format": "xyxy pixel coordinates",
            "source_det_index": "Optional but recommended; when present it should index the same-frame detection JSON detections list.",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate TrackRecord JSONL before feeding it to ReID runtime.")
    parser.add_argument("--tracks-jsonl", required=True)
    parser.add_argument("--detection-json", default=None)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    tracks_jsonl = Path(args.tracks_jsonl).resolve()
    detection_json = Path(args.detection_json).resolve() if args.detection_json else None
    payload = check_tracks(tracks_jsonl, detection_json)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    print(text)
    if args.out_json:
        out = Path(args.out_json).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return 0 if payload["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
