#!/usr/bin/env python3
"""Render handoff target_state overlays for offline review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import cv2


PACKAGE_ROOT = Path(__file__).resolve().parent
KEY_FRAMES = {121, 201, 203, 207, 441}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render handoff target_state overlay video.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--target-state", required=True)
    parser.add_argument("--out-video", required=True)
    parser.add_argument("--out-summary-json", default=None)
    return parser.parse_args()


def resolve_path(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = PACKAGE_ROOT / path
    return path


def load_target_state(path: Path) -> Dict[int, Dict[str, Any]]:
    rows: Dict[int, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            frame_id = int(row.get("frame_id", line_number - 1))
            rows[frame_id] = row
    return rows


def draw_overlay(frame, row: Dict[str, Any] | None, frame_index: int):
    output = frame.copy()
    is_key = frame_index in KEY_FRAMES
    color = (0, 255, 255) if is_key else (0, 255, 0)
    if row:
        bbox = row.get("bbox")
        if bbox is not None:
            x1, y1, x2, y2 = [int(round(float(value))) for value in bbox]
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2 if not is_key else 4)
        text = (
            f"frame={frame_index} state={row.get('state')} valid={row.get('valid')} "
            f"target_id={row.get('target_id')} conf={row.get('confidence')}"
        )
    else:
        text = f"frame={frame_index} state=missing"
        color = (0, 0, 255)
    if is_key:
        cv2.putText(output, "KEYFRAME", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(output, text, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return output


def main() -> int:
    args = parse_args()
    video_path = resolve_path(args.video)
    target_state_path = resolve_path(args.target_state)
    out_video = resolve_path(args.out_video)
    out_video.parent.mkdir(parents=True, exist_ok=True)
    out_summary = resolve_path(args.out_summary_json) if args.out_summary_json else out_video.with_suffix(".render_summary.json")

    target_states = load_target_state(target_state_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open video writer: {out_video}")

    frame_index = 0
    written = 0
    missing_target_rows: List[int] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            row = target_states.get(frame_index)
            if row is None:
                missing_target_rows.append(frame_index)
            writer.write(draw_overlay(frame, row, frame_index))
            written += 1
            frame_index += 1
    finally:
        cap.release()
        writer.release()

    summary = {
        "video": str(video_path),
        "target_state": str(target_state_path),
        "out_video": str(out_video),
        "fps": fps,
        "width": width,
        "height": height,
        "target_state_rows": len(target_states),
        "written_frames": written,
        "key_frames": sorted(KEY_FRAMES),
        "missing_target_row_count": len(missing_target_rows),
        "missing_target_row_examples": missing_target_rows[:20],
    }
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

