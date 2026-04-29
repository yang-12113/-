from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "reid" / "runtime" / "results"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def latest_obstacle_run(results_dir: Path) -> Path:
    candidates = []
    for path in results_dir.iterdir():
        if path.is_dir() and (path / "obstacle_state_live.jsonl").exists():
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError(f"No obstacle_state_live.jsonl found under {results_dir}")
    return max(candidates, key=lambda p: (p / "obstacle_state_live.jsonl").stat().st_mtime)


def choose_video(run_dir: Path, explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    for name in ("live_raw.mp4", "live_overlay.mp4"):
        p = run_dir / name
        if p.exists() and p.stat().st_size > 1024:
            return p
    return None


def frame_index(row: dict[str, Any]) -> int:
    try:
        return int(row.get("frame_index", 0))
    except (TypeError, ValueError):
        return 0


def row_classes(row: dict[str, Any]) -> str:
    classes = Counter()
    for item in row.get("obstacle_bboxes") or []:
        classes[str(item.get("class_name", "?"))] += 1
    return ",".join(f"{name}:{count}" for name, count in classes.most_common())


def reject_reasons(row: dict[str, Any]) -> str:
    reasons = Counter()
    for item in row.get("filtered_detections") or []:
        for reason in item.get("reject_reasons") or []:
            reasons[str(reason)] += 1
    return ",".join(f"{name}:{count}" for name, count in reasons.most_common())


def select_rows(rows: list[dict[str, Any]], max_frames: int, background_stride: int) -> list[tuple[str, dict[str, Any]]]:
    selected: list[tuple[str, dict[str, Any]]] = []

    mask_rows = [r for r in rows if int((r.get("mask_summary") or {}).get("mask_count", 0) or 0) > 0]
    filtered_rows = [r for r in rows if r.get("filtered_detections")]
    risk_rows = [r for r in rows if (r.get("risk_zone") or {}).get("front")]
    background_rows = [
        r
        for r in rows
        if frame_index(r) > 0
        and frame_index(r) % max(1, background_stride) == 0
        and not (r.get("risk_zone") or {}).get("front")
        and int((r.get("mask_summary") or {}).get("mask_count", 0) or 0) == 0
    ]

    quotas = {
        "mask": max(1, int(max_frames * 0.45)),
        "filtered": max(1, int(max_frames * 0.25)),
        "risk": max(1, int(max_frames * 0.15)),
        "background": max(1, int(max_frames * 0.15)),
    }
    for reason, candidates in (
        ("mask", mask_rows),
        ("filtered", filtered_rows),
        ("risk", risk_rows),
        ("background", background_rows),
    ):
        step = max(1, len(candidates) // quotas[reason]) if candidates else 1
        for row in candidates[::step][: quotas[reason]]:
            selected.append((reason, row))

    dedup: dict[int, tuple[str, dict[str, Any]]] = {}
    reason_priority = {"mask": 0, "risk": 1, "filtered": 2, "background": 3}
    for reason, row in selected:
        idx = frame_index(row)
        if idx <= 0:
            continue
        existing = dedup.get(idx)
        if existing is None or reason_priority[reason] < reason_priority[existing[0]]:
            dedup[idx] = (reason, row)
    return [dedup[idx] for idx in sorted(dedup)[:max_frames]]


def extract_frames(video_path: Path | None, selected: list[tuple[str, dict[str, Any]]], out_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    cap = cv2.VideoCapture(str(video_path)) if video_path else None
    video_ok = bool(cap is not None and cap.isOpened())
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if video_ok else 0

    for order, (reason, row) in enumerate(selected, 1):
        idx = frame_index(row)
        out_name = f"{order:04d}_{reason}_frame{idx:06d}.jpg"
        out_path = out_dir / out_name
        image_written = False
        if video_ok and idx > 0:
            # Runtime frame_index is 1-based in normal runs.
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, idx - 1))
            ok, frame = cap.read()
            if ok and frame is not None:
                cv2.imwrite(str(out_path), frame)
                image_written = True
        records.append(
            {
                "order": order,
                "reason": reason,
                "frame_index": idx,
                "image_path": str(out_path) if image_written else "",
                "image_written": image_written,
                "video_path": str(video_path) if video_path else "",
                "video_frame_count": frame_count,
                "mask_count": int((row.get("mask_summary") or {}).get("mask_count", 0) or 0),
                "mask_coverage_ratio": float((row.get("mask_summary") or {}).get("coverage_ratio", 0.0) or 0.0),
                "risk_front": bool((row.get("risk_zone") or {}).get("front")),
                "risk_zone": row.get("risk_zone") or {},
                "confidence": float(row.get("confidence", 0.0) or 0.0),
                "classes": row_classes(row),
                "reject_reasons": reject_reasons(row),
                "temporal_hold": bool(row.get("temporal_hold")),
            }
        )

    if cap is not None:
        cap.release()
    return records


def write_manifest(records: list[dict[str, Any]], out_dir: Path, run_dir: Path, rows: list[dict[str, Any]], video_path: Path | None) -> None:
    classes = Counter()
    rejects = Counter()
    for row in rows:
        for item in row.get("obstacle_bboxes") or []:
            classes[str(item.get("class_name", "?"))] += 1
        for item in row.get("filtered_detections") or []:
            for reason in item.get("reject_reasons") or []:
                rejects[str(reason)] += 1

    summary = {
        "created_at_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "run_dir": str(run_dir),
        "video_path": str(video_path) if video_path else None,
        "total_rows": len(rows),
        "selected_frames": len(records),
        "image_written_count": sum(1 for r in records if r["image_written"]),
        "mask_rows": sum(1 for r in rows if int((r.get("mask_summary") or {}).get("mask_count", 0) or 0) > 0),
        "risk_front_rows": sum(1 for r in rows if (r.get("risk_zone") or {}).get("front")),
        "filtered_rows": sum(1 for r in rows if r.get("filtered_detections")),
        "class_counts": dict(classes.most_common()),
        "reject_reason_counts": dict(rejects.most_common()),
        "manifest_json": str(out_dir / "manifest.json"),
        "manifest_csv": str(out_dir / "manifest.csv"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        if records:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract obstacle sidecar review frames from a runtime result directory.")
    parser.add_argument("--run-dir", default="", help="Runtime result directory. Defaults to latest directory with obstacle_state_live.jsonl.")
    parser.add_argument("--video", default="", help="Optional video path. Defaults to live_raw.mp4 or live_overlay.mp4 in run dir.")
    parser.add_argument("--out-dir", default="", help="Output directory for review images and manifest.")
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--background-stride", type=int, default=60)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = Path(args.run_dir) if args.run_dir else latest_obstacle_run(RESULTS_DIR)
    obstacle_log = run_dir / "obstacle_state_live.jsonl"
    rows = read_jsonl(obstacle_log)
    if not rows:
        raise RuntimeError(f"No rows found in {obstacle_log}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "reid" / "runtime" / "results" / f"obstacle_review_frames_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = choose_video(run_dir, args.video or None)
    selected = select_rows(rows, max_frames=max(1, int(args.max_frames)), background_stride=max(1, int(args.background_stride)))
    records = extract_frames(video_path, selected, out_dir)
    write_manifest(records, out_dir, run_dir, rows, video_path)
    print(json.dumps(json.loads((out_dir / "summary.json").read_text(encoding="utf-8")), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
