from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

try:
    from .utils import crop_xyxy
except ImportError:
    from utils import crop_xyxy


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULT_DIR = PROJECT_ROOT / "reid" / "runtime" / "results" / "ab_market_mars_balanced64_mp4_detector_test_20260425"
DEFAULT_OUT_DIR = PROJECT_ROOT / "reid" / "annotation_packages" / "orchard_reid_target_fix_test_video_287_403_20260425"


def read_json(path: Path) -> dict:
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except Exception:
            continue
    raise RuntimeError(f"failed to read json: {path}")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def safe_slug(text: object, limit: int = 96) -> str:
    out = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_")
    return (out or "item")[:limit]


def parse_frame_range(text: str) -> tuple[int, int]:
    if ":" not in text:
        value = int(text)
        return value, value
    start, end = text.split(":", 1)
    return int(start), int(end)


def bbox_area(bbox: list[float] | None) -> float:
    if not bbox:
        return 0.0
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def draw_box(img, bbox, color, label):
    if not bbox:
        return
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1, x2 = max(0, min(w - 1, x1)), max(0, min(w - 1, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(0, min(h - 1, y2))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    cv2.putText(img, label, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def overlay_label(img, text):
    out = img.copy()
    h, w = out.shape[:2]
    bar_h = min(max(26, h // 7), 44)
    cv2.rectangle(out, (0, 0), (w, bar_h), (0, 0, 0), -1)
    cv2.putText(out, text[:80], (4, bar_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def write_contact_sheet(items: list[dict], out_path: Path, cols: int = 6, cell_w: int = 150, cell_h: int = 260) -> None:
    if not items:
        return
    rows = int(np.ceil(len(items) / cols))
    sheet = np.full((rows * cell_h, cols * cell_w, 3), 242, dtype=np.uint8)
    for idx, item in enumerate(items):
        img = cv2.imread(str(item["crop_abs_path"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        label = f"r{item['row_id']} f{item['frame_index']} t{item['track_id']} {item['suggested_role']}"
        img = overlay_label(img, label)
        h, w = img.shape[:2]
        scale = min(cell_w / max(1, w), cell_h / max(1, h))
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        x = (idx % cols) * cell_w + (cell_w - nw) // 2
        y = (idx // cols) * cell_h + (cell_h - nh) // 2
        sheet[y : y + nh, x : x + nw] = resized
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)


def frame_set(start: int, end: int, step: int, event_frames: set[int]) -> set[int]:
    frames = set(range(start, end + 1, max(1, step)))
    frames.update(f for f in event_frames if start <= f <= end)
    frames.update({start, end})
    return frames


def _build_indexes(result_dir: Path) -> dict[str, object]:
    target_rows = read_jsonl(result_dir / "target_state.jsonl")
    tracks_rows = read_jsonl(result_dir / "tracks.jsonl")
    candidate_rows = read_jsonl(result_dir / "target_candidate_log.jsonl")
    quality_rows = read_jsonl(result_dir / "track_quality_log.jsonl")
    events_rows = read_jsonl(result_dir / "reid_events.jsonl")

    tracks_by_key = {(int(r["frame_index"]), int(r["track_id"])): r for r in tracks_rows if r.get("track_id") is not None}
    cand_by_key = {(int(r["frame_index"]), int(r["track_id"])): r for r in candidate_rows if r.get("track_id") is not None}
    quality_by_key = {(int(r["frame_index"]), int(r["track_id"])): r for r in quality_rows if r.get("track_id") is not None}
    target_by_frame = {int(r["frame_index"]): r for r in target_rows}
    events_by_frame: dict[int, list[dict]] = defaultdict(list)
    for row in events_rows:
        events_by_frame[int(row.get("frame_index", -1))].append(row)
    return {
        "target_by_frame": target_by_frame,
        "tracks_by_key": tracks_by_key,
        "cand_by_key": cand_by_key,
        "quality_by_key": quality_by_key,
        "events_by_frame": events_by_frame,
    }


def _extract_crops_and_labels(
    indexes: dict,
    cap: cv2.VideoCapture,
    crops_dir: Path,
    previews_dir: Path,
    out_dir: Path,
    video_path: Path,
    result_dir: Path,
    selected_frames: set[int],
    crop_pad: float,
) -> tuple[list[dict], dict[str, list[dict]], int]:
    labels: list[dict] = []
    sheet_groups: dict[str, list[dict]] = defaultdict(list)
    row_id = 1

    for frame_index in sorted(selected_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        target = indexes["target_by_frame"].get(frame_index, {})
        target_track_id = target.get("target_track_id")
        preview = frame.copy()
        candidate_track_ids = sorted(tid for (f, tid) in indexes["tracks_by_key"].keys() if f == frame_index)

        if target.get("target_bbox_xyxy"):
            draw_box(preview, target["target_bbox_xyxy"], (0, 255, 255), "target_state")
        if target.get("predicted_bbox_xyxy"):
            draw_box(preview, target["predicted_bbox_xyxy"], (255, 0, 255), "predicted")

        for track_id in candidate_track_ids:
            track = indexes["tracks_by_key"].get((frame_index, track_id), {})
            cand = indexes["cand_by_key"].get((frame_index, track_id), {})
            quality = indexes["quality_by_key"].get((frame_index, track_id), {})
            bbox = track.get("bbox_xyxy")
            if not bbox:
                continue

            is_target_track = target_track_id == track_id
            is_candidate = bool(cand)
            if is_target_track:
                suggested_role = "runtime_target_track"
            elif is_candidate:
                suggested_role = "target_candidate"
            else:
                suggested_role = "other_track"

            color = (0, 255, 0) if is_target_track else ((255, 180, 0) if is_candidate else (180, 180, 180))
            draw_box(preview, bbox, color, f"t{track_id} {suggested_role}")

            crop = crop_xyxy(frame, bbox, pad=crop_pad)
            if crop is None or crop.size == 0:
                continue
            track_dir = crops_dir / f"track_{track_id:03d}"
            track_dir.mkdir(parents=True, exist_ok=True)
            crop_rel = Path("crops") / f"track_{track_id:03d}" / f"row_{row_id:04d}_f{frame_index:06d}_trk{track_id}.jpg"
            crop_abs = out_dir / crop_rel
            cv2.imwrite(str(crop_abs), crop)

            event_types = [r.get("event_type") for r in indexes["events_by_frame"].get(frame_index, [])]
            row = {
                "row_id": row_id,
                "review_status": "",
                "person_id": "",
                "ignore_reason": "",
                "reviewer": "",
                "review_note": "",
                "suggested_role": suggested_role,
                "crop_rel_path": str(crop_rel).replace("\\", "/"),
                "source_video": str(video_path),
                "source_result_dir": str(result_dir),
                "frame_index": frame_index,
                "bbox_xyxy": json.dumps(bbox),
                "bbox_area": f"{bbox_area(bbox):.2f}",
                "track_id": track_id,
                "runtime_identity_id": track.get("identity_id", ""),
                "track_score": track.get("score", ""),
                "target_visibility_state": target.get("visibility_state", ""),
                "target_track_id": target_track_id if target_track_id is not None else "",
                "target_identity_id": target.get("target_identity_id", ""),
                "target_identity_score": target.get("identity_score", ""),
                "is_runtime_target_track": "1" if is_target_track else "0",
                "is_target_candidate": "1" if is_candidate else "0",
                "appearance_score": cand.get("appearance_score", ""),
                "spatial_score": cand.get("spatial_score", ""),
                "quality_score": cand.get("quality_score", quality.get("quality_score", "")),
                "effective_score": cand.get("effective_score", ""),
                "merged_suspicious": cand.get("merged_suspicious", quality.get("merged_suspicious", "")),
                "quality_reasons": json.dumps(cand.get("quality_reasons", quality.get("quality_reasons", [])), ensure_ascii=False),
                "max_overlap_ratio": cand.get("max_overlap_ratio", ""),
                "max_pair_iou": quality.get("max_pair_iou", ""),
                "max_overlap_over_smaller": quality.get("max_overlap_over_smaller", ""),
                "frame_events": json.dumps(event_types, ensure_ascii=False),
            }
            labels.append(row)
            sheet_groups[f"track_{track_id:03d}"].append({**row, "crop_abs_path": str(crop_abs)})
            sheet_groups[suggested_role].append({**row, "crop_abs_path": str(crop_abs)})
            row_id += 1

        preview_path = previews_dir / f"frame_{frame_index:06d}.jpg"
        cv2.imwrite(str(preview_path), preview)

    return labels, sheet_groups, row_id


def _write_labels_and_sheets(
    out_dir: Path,
    labels: list[dict],
    sheet_groups: dict[str, list[dict]],
    sheets_dir: Path,
) -> Path:
    fieldnames = [
        "row_id",
        "review_status",
        "person_id",
        "ignore_reason",
        "reviewer",
        "review_note",
        "suggested_role",
        "crop_rel_path",
        "source_video",
        "source_result_dir",
        "frame_index",
        "bbox_xyxy",
        "bbox_area",
        "track_id",
        "runtime_identity_id",
        "track_score",
        "target_visibility_state",
        "target_track_id",
        "target_identity_id",
        "target_identity_score",
        "is_runtime_target_track",
        "is_target_candidate",
        "appearance_score",
        "spatial_score",
        "quality_score",
        "effective_score",
        "merged_suspicious",
        "quality_reasons",
        "max_overlap_ratio",
        "max_pair_iou",
        "max_overlap_over_smaller",
        "frame_events",
    ]
    labels_csv = out_dir / "labels_template.csv"
    with labels_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(labels)

    for group, items in sorted(sheet_groups.items()):
        write_contact_sheet(items, sheets_dir / f"{safe_slug(group)}.jpg")

    return labels_csv


def _write_window_package_summary(
    out_dir: Path,
    result_dir: Path,
    video_path: Path,
    start: int,
    end: int,
    frame_step: int,
    selected_frames: set[int],
    labels: list[dict],
    sheet_groups: dict[str, list[dict]],
    labels_csv: Path,
) -> dict:
    readme = f"""# Focused ReID Labeling Package

This package targets a known error window where a candidate ReID model treated uncertain frames as visible.

- Result dir: `{result_dir}`
- Video: `{video_path}`
- Frame window: `{start}:{end}`
- Crops: `{len(labels)}`

## What you must fill

Copy `labels_template.csv` to `labels_filled.csv`, then fill only these review columns:

- `review_status`: `accept`, `ignore`, or `uncertain`
- `person_id`: real human ID, for example `P001_target_white`, `P002_other_pattern`, `P003_other_gray`
- `ignore_reason`: required for `ignore` or `uncertain`, for example `merged`, `blur`, `edge_clipped`, `too_small`, `uncertain_identity`, `not_person`
- `reviewer`: your name or initials
- `review_note`: optional

## How to decide person_id

- Same real person across frames gets the same `person_id`.
- Do not trust `track_id`, `runtime_identity_id`, or `suggested_role`.
- If a crop contains two people or a body is too occluded, mark it `ignore` with `ignore_reason=merged` or `uncertain_identity`.
- If you are not sure, use `uncertain`; do not guess.
- The training target is true identity, not clothing color, but descriptive IDs are okay.

## How to review faster

- Open `contact_sheets/runtime_target_track.jpg` first.
- Then open `contact_sheets/target_candidate.jpg`.
- Then inspect per-track sheets such as `contact_sheets/track_002.jpg`.
- Open `frame_previews/frame_000320.jpg` style files to see full-frame context and nearby boxes.

## QA after filling

```powershell
D:\\orchard_farmer_group1\\.venv_reid\\Scripts\\python.exe D:\\orchard_farmer_group1\\reid\\runtime\\qa_reid_annotation_package.py --package-dir {out_dir} --labels-csv {out_dir}\\labels_filled.csv --out-json {out_dir}\\qa_report_filled.json
```
"""
    (out_dir / "README_labeling_instructions.md").write_text(readme, encoding="utf-8")

    summary_payload = {
        "result_dir": str(result_dir),
        "video_path": str(video_path),
        "out_dir": str(out_dir),
        "frame_start": start,
        "frame_end": end,
        "frame_step": frame_step,
        "selected_frame_count": len(selected_frames),
        "crop_count": len(labels),
        "labels_template_csv": str(labels_csv),
        "contact_sheet_count": len(sheet_groups),
        "preview_frame_count": len(selected_frames),
        "note": "Rows are not truth labels. Human review is required before training.",
    }
    (out_dir / "package_summary.json").write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_payload


def build_package(
    result_dir: Path,
    video_path: Path | None,
    out_dir: Path,
    frames: str,
    frame_step: int,
    crop_pad: float,
    overwrite: bool,
) -> dict:
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise SystemExit(f"output dir already exists and is not empty: {out_dir} (use --overwrite)")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = read_json(result_dir / "run_summary.json")
    if video_path is None:
        video_path = Path(str(summary.get("video_path", "")))
    if not video_path.exists():
        raise FileNotFoundError(f"video not found: {video_path}")

    start, end = parse_frame_range(frames)
    indexes = _build_indexes(result_dir)
    event_frames = {
        f
        for f, rows in indexes["events_by_frame"].items()
        if any(
            r.get("event_type")
            in {
                "TARGET_REENTERED_REID",
                "TARGET_TRACK_SWITCHED_COMPETITIVE",
                "TARGET_CURRENT_TRACK_REJECTED_MERGED",
                "TARGET_BBOX_REFINED",
                "TARGET_FEATURE_UPDATE_SUPPRESSED_SUSPICIOUS",
                "TARGET_GALLERY_REFRESH_SUPPRESSED_SUSPICIOUS",
            }
            for r in rows
        )
    }
    selected_frames = frame_set(start, end, frame_step, event_frames)

    crops_dir = out_dir / "crops"
    previews_dir = out_dir / "frame_previews"
    sheets_dir = out_dir / "contact_sheets"
    for path in (crops_dir, previews_dir, sheets_dir):
        path.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video_path}")

    labels, sheet_groups, _row_id = _extract_crops_and_labels(
        indexes, cap, crops_dir, previews_dir, out_dir, video_path, result_dir, selected_frames, crop_pad,
    )
    cap.release()

    labels_csv = _write_labels_and_sheets(out_dir, labels, sheet_groups, sheets_dir)

    return _write_window_package_summary(
        out_dir, result_dir, video_path, start, end, frame_step, selected_frames, labels, sheet_groups, labels_csv,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a focused ReID annotation package for a frame window.")
    parser.add_argument("--result-dir", default=str(DEFAULT_RESULT_DIR))
    parser.add_argument("--video-path", default="")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--frames", default="287:403")
    parser.add_argument("--frame-step", type=int, default=2)
    parser.add_argument("--crop-pad", type=float, default=0.03)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    payload = build_package(
        result_dir=Path(args.result_dir).resolve(),
        video_path=Path(args.video_path).resolve() if args.video_path else None,
        out_dir=Path(args.out_dir).resolve(),
        frames=args.frames,
        frame_step=args.frame_step,
        crop_pad=args.crop_pad,
        overwrite=args.overwrite,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
