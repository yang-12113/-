from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from reid_backend import OSNetCheckpointBackend
from track_adapter import build_tracks_naive_iou, load_detection_json
from utils import crop_xyxy, read_frame

RUNTIME_DIR = Path(__file__).resolve().parent
DEFAULT_RUNTIME_CONFIG = RUNTIME_DIR / "runtime_checkpoint_config.json"


def read_json(path: Path) -> dict[str, object]:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except Exception:
            pass
    raise RuntimeError(f"cannot read json: {path}")


def parse_ranges(spec: str) -> set[int]:
    frames: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            start, end = part.split(":", 1)
            frames.update(range(int(start), int(end) + 1))
        else:
            frames.add(int(part))
    return frames


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure ReID embedding stability for selected short-term tracks.")
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--track-ids", required=True, help="Comma-separated short-term track ids.")
    parser.add_argument("--frames", required=True, help="Frame ranges, e.g. 0:180,200:230.")
    parser.add_argument("--runtime-config", default=str(DEFAULT_RUNTIME_CONFIG))
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    case_dir = Path(args.case_dir).resolve()
    case_meta = read_json(case_dir / "case_meta.json")
    wanted_tracks = {int(x) for x in args.track_ids.split(",") if x.strip()}
    wanted_frames = parse_ranges(args.frames)
    tracks = build_tracks_naive_iou(load_detection_json(str(Path(case_meta["detection_json_path"]))))
    tracks_by_frame: dict[int, list[object]] = {}
    for track in tracks:
        if int(track.frame_index) in wanted_frames and int(track.track_id) in wanted_tracks:
            tracks_by_frame.setdefault(int(track.frame_index), []).append(track)

    backend = OSNetCheckpointBackend(runtime_cfg_path=args.runtime_config)
    rows = []
    last_by_track: dict[int, dict[str, object]] = {}
    for frame_index in sorted(tracks_by_frame):
        frame_bgr = read_frame(str(Path(case_meta["video_path"])), frame_index)
        cur_tracks = tracks_by_frame[frame_index]
        crops = []
        ids = []
        for track in cur_tracks:
            crop = crop_xyxy(frame_bgr, track.bbox_xyxy, pad=0.10)
            if crop is None:
                continue
            crops.append(crop)
            ids.append(int(track.track_id))
        if not crops:
            continue
        feats = backend.infer(crops)
        for track_id, feat in zip(ids, feats):
            previous = last_by_track.get(track_id)
            row = {
                "frame_index": frame_index,
                "track_id": track_id,
                "feature_norm": float(np.linalg.norm(feat)),
                "cosine_to_previous_same_track": None,
                "delta_frames": None,
            }
            if previous is not None:
                row["cosine_to_previous_same_track"] = float(np.dot(previous["feature"], feat))
                row["delta_frames"] = int(frame_index - int(previous["frame_index"]))
            last_by_track[track_id] = {"frame_index": frame_index, "feature": feat}
            rows.append(row)

    cosines = [row["cosine_to_previous_same_track"] for row in rows if row["cosine_to_previous_same_track"] is not None]
    summary = {
        "case_dir": str(case_dir),
        "track_ids": sorted(wanted_tracks),
        "frames": args.frames,
        "rows": len(rows),
        "pair_count": len(cosines),
        "cosine_mean": float(np.mean(cosines)) if cosines else None,
        "cosine_min": float(np.min(cosines)) if cosines else None,
        "feature_norm_mean": float(np.mean([row["feature_norm"] for row in rows])) if rows else None,
        "rows_detail": rows,
    }
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
