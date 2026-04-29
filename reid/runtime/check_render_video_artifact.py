from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def same_path(a: str | Path | None, b: str | Path | None) -> bool:
    if a is None or b is None:
        return False
    return Path(a).resolve() == Path(b).resolve()


def inspect_video(video_path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "path": str(video_path),
        "exists": video_path.exists(),
        "size_bytes": video_path.stat().st_size if video_path.exists() and video_path.is_file() else None,
        "nonempty": video_path.exists() and video_path.is_file() and video_path.stat().st_size > 0,
        "opened": False,
        "frame_count": None,
        "fps": None,
        "width": None,
        "height": None,
    }
    if not info["nonempty"]:
        return info

    cap = cv2.VideoCapture(str(video_path))
    try:
        info["opened"] = bool(cap.isOpened())
        if info["opened"]:
            info["frame_count"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            info["fps"] = float(cap.get(cv2.CAP_PROP_FPS))
            info["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            info["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="Check rendered ReID result video artifact.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--render-summary", required=True)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    video_path = Path(args.video).resolve()
    summary_path = Path(args.render_summary).resolve()
    result_dir = Path(args.result_dir).resolve()

    payload: dict[str, Any] = {
        "video": inspect_video(video_path),
        "render_summary_path": str(summary_path),
        "render_summary_exists": summary_path.exists(),
        "result_dir": str(result_dir),
        "checks": {},
        "errors": [],
        "ok": True,
    }

    summary = None
    try:
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing render summary: {summary_path}")
        summary = read_json(summary_path)
        payload["render_summary"] = summary
        payload["checks"]["summary_parse_ok"] = True
    except Exception as exc:
        payload["checks"]["summary_parse_ok"] = False
        payload["errors"].append(str(exc))

    video_info = payload["video"]
    basic_video_ok = (
        bool(video_info["nonempty"])
        and bool(video_info["opened"])
        and int(video_info["frame_count"] or 0) > 0
        and float(video_info["fps"] or 0.0) > 0.0
        and int(video_info["width"] or 0) > 0
        and int(video_info["height"] or 0) > 0
    )
    payload["checks"]["basic_video_ok"] = basic_video_ok
    if not basic_video_ok:
        payload["errors"].append("Rendered video is missing, empty, or not readable by OpenCV.")

    if isinstance(summary, dict):
        summary_video_ok = same_path(summary.get("out_video"), video_path)
        summary_result_ok = same_path(summary.get("result_dir"), result_dir)
        frame_count_ok = int(summary.get("written_frames") or 0) == int(video_info["frame_count"] or -1)
        payload["checks"]["summary_out_video_matches"] = summary_video_ok
        payload["checks"]["summary_result_dir_matches"] = summary_result_ok
        payload["checks"]["summary_written_frames_matches_video"] = frame_count_ok
        if not summary_video_ok:
            payload["errors"].append("render_summary.out_video does not match --video.")
        if not summary_result_ok:
            payload["errors"].append("render_summary.result_dir does not match --result-dir.")
        if not frame_count_ok:
            payload["errors"].append("render_summary.written_frames does not match OpenCV frame_count.")

    payload["ok"] = not payload["errors"]

    if args.out_json:
        out_json = Path(args.out_json).resolve()
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
