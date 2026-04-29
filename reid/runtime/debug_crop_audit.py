from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from run_case_runtime_cli import bbox_iou, box_area, box_size, intersection_area, max_overlap_ratio
from track_adapter import build_tracks_naive_iou, load_detection_json
from utils import crop_xyxy, read_frame


def read_json(path: Path) -> dict[str, object]:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except Exception:
            pass
    raise RuntimeError(f"cannot read json: {path}")


def parse_frames(spec: str) -> set[int]:
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            start, end = part.split(":", 1)
            out.update(range(int(start), int(end) + 1))
        else:
            out.add(int(part))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Export and audit ReID crops from a case video/detection JSON.")
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--frames", default="0:30")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--pad", type=float, default=0.10)
    parser.add_argument("--no-save-images", action="store_true")
    args = parser.parse_args()

    case_dir = Path(args.case_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    case_meta = read_json(case_dir / "case_meta.json")
    frames = load_detection_json(str(Path(case_meta["detection_json_path"])))
    wanted = parse_frames(args.frames)
    tracks = build_tracks_naive_iou(frames)
    tracks_by_frame: dict[int, list[object]] = {}
    for track in tracks:
        if int(track.frame_index) in wanted:
            tracks_by_frame.setdefault(int(track.frame_index), []).append(track)

    rows = []
    for frame_index in sorted(wanted):
        cur_tracks = tracks_by_frame.get(frame_index, [])
        if not cur_tracks:
            continue
        frame_bgr = read_frame(str(Path(case_meta["video_path"])), frame_index)
        h, w = frame_bgr.shape[:2]
        for track in cur_tracks:
            raw_crop = crop_xyxy(frame_bgr, track.bbox_xyxy, pad=0.0)
            padded_crop = crop_xyxy(frame_bgr, track.bbox_xyxy, pad=args.pad)
            width, height = box_size(track.bbox_xyxy)
            overlap = max_overlap_ratio(track, cur_tracks)
            clipped = (
                float(track.bbox_xyxy[0]) <= 0.0
                or float(track.bbox_xyxy[1]) <= 0.0
                or float(track.bbox_xyxy[2]) >= w
                or float(track.bbox_xyxy[3]) >= h
            )
            suspicious = bool(overlap > 0.34 or width <= 8 or height <= 8 or width / max(1.0, height) > 0.75)
            row = {
                "frame_index": frame_index,
                "track_id": int(track.track_id),
                "bbox_xyxy": list(track.bbox_xyxy),
                "det_score": float(track.score),
                "bbox_width": float(width),
                "bbox_height": float(height),
                "bbox_area": float(box_area(track.bbox_xyxy)),
                "raw_crop_shape_hwc": list(raw_crop.shape) if raw_crop is not None else None,
                "padded_crop_shape_hwc": list(padded_crop.shape) if padded_crop is not None else None,
                "max_overlap_ratio": float(overlap),
                "clipped_by_frame": bool(clipped),
                "suspicious_crop": suspicious,
            }
            if not args.no_save_images and padded_crop is not None:
                crop_path = out_dir / f"f{frame_index:06d}_trk{int(track.track_id):03d}.jpg"
                cv2.imwrite(str(crop_path), padded_crop)
                row["crop_path"] = str(crop_path)
            rows.append(row)

    jsonl = out_dir / "crop_audit.jsonl"
    summary = {
        "case_dir": str(case_dir),
        "frames": args.frames,
        "rows": len(rows),
        "suspicious_rows": sum(1 for row in rows if row["suspicious_crop"]),
        "jsonl": str(jsonl),
    }
    jsonl.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    (out_dir / "crop_audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
