from __future__ import annotations

import argparse
import json
from pathlib import Path

from track_adapter import build_tracks_naive_iou, load_detection_json


def read_json(path: Path) -> dict[str, object]:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except Exception:
            pass
    raise RuntimeError(f"cannot read json: {path}")


def read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_frames(spec: str) -> set[int]:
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
    parser = argparse.ArgumentParser(description="Join runtime target state, candidates, events, and tracks for frame-level debugging.")
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--frames", required=True)
    parser.add_argument("--target-identity-id", type=int, default=1)
    parser.add_argument("--out-jsonl", required=True)
    args = parser.parse_args()

    case_dir = Path(args.case_dir).resolve()
    result_dir = Path(args.result_dir).resolve()
    wanted = parse_frames(args.frames)
    case_meta = read_json(case_dir / "case_meta.json")
    tracks = build_tracks_naive_iou(load_detection_json(str(Path(case_meta["detection_json_path"]))))
    track_rows = [track.__dict__ for track in tracks if int(track.frame_index) in wanted]
    target_states = {int(row["frame_index"]): row for row in read_jsonl(result_dir / "target_state.jsonl")}
    candidate_rows = read_jsonl(result_dir / "target_candidate_log.jsonl")
    events = read_jsonl(result_dir / "reid_events.jsonl")

    candidates_by_frame: dict[int, list[dict[str, object]]] = {}
    for row in candidate_rows:
        if int(row.get("frame_index", -1)) in wanted:
            candidates_by_frame.setdefault(int(row["frame_index"]), []).append(row)

    events_by_frame: dict[int, list[dict[str, object]]] = {}
    for row in events:
        if int(row.get("frame_index", -1)) in wanted:
            events_by_frame.setdefault(int(row["frame_index"]), []).append(row)

    tracks_by_frame: dict[int, list[dict[str, object]]] = {}
    for row in track_rows:
        tracks_by_frame.setdefault(int(row["frame_index"]), []).append(row)

    out_rows = []
    for frame_index in sorted(wanted):
        out_rows.append(
            {
                "frame_index": frame_index,
                "target_identity_id": int(args.target_identity_id),
                "target_state": target_states.get(frame_index),
                "tracks": tracks_by_frame.get(frame_index, []),
                "target_candidates": candidates_by_frame.get(frame_index, []),
                "events": events_by_frame.get(frame_index, []),
            }
        )

    out = Path(args.out_jsonl).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in out_rows), encoding="utf-8")
    print(json.dumps({"out_jsonl": str(out), "frames": len(out_rows)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
