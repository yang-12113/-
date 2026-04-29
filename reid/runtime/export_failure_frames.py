from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def main() -> int:
    ap = argparse.ArgumentParser(description="Export suspicious windows into frame folders")
    ap.add_argument("--video-path", required=True)
    ap.add_argument("--audit-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-windows", type=int, default=20)
    args = ap.parse_args()

    video_path = Path(args.video_path).resolve()
    audit_json = Path(args.audit_json).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not video_path.exists():
        raise FileNotFoundError(f"Missing video: {video_path}")
    if not audit_json.exists():
        raise FileNotFoundError(f"Missing audit json: {audit_json}")

    audit = json.loads(audit_json.read_text(encoding="utf-8-sig"))
    windows = list(audit.get("suspicious_windows", []))[: args.max_windows]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    exported = []
    for idx, item in enumerate(windows):
        reason = str(item.get("reason", "unknown"))
        export_start = int(item.get("export_start", 0))
        export_end = int(item.get("export_end", export_start))

        subdir = out_dir / f"{idx:03d}_{reason}_{export_start}_{export_end}"
        subdir.mkdir(parents=True, exist_ok=True)

        frame_count = 0
        for fi in range(export_start, export_end + 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok:
                continue
            out_path = subdir / f"frame_{fi:04d}.jpg"
            cv2.imwrite(str(out_path), frame)
            frame_count += 1

        exported.append({
            "index": idx,
            "reason": reason,
            "export_start": export_start,
            "export_end": export_end,
            "saved_frames": frame_count,
            "dir": str(subdir),
        })

    cap.release()

    summary = {
        "video_path": str(video_path),
        "audit_json": str(audit_json),
        "out_dir": str(out_dir),
        "exported_windows": exported,
    }

    summary_path = out_dir / "export_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("export_summary =", summary_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
