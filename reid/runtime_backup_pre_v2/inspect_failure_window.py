from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect a suspicious frame window by merging runtime artifacts")
    ap.add_argument("--result-dir", required=True)
    ap.add_argument("--start-frame", type=int, required=True)
    ap.add_argument("--end-frame", type=int, required=True)
    ap.add_argument("--out-prefix", required=True)
    args = ap.parse_args()

    result_dir = Path(args.result_dir).resolve()
    start_frame = int(args.start_frame)
    end_frame = int(args.end_frame)
    out_prefix = Path(args.out_prefix).resolve()
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    target_state = read_jsonl(result_dir / "target_state.jsonl")
    target_candidate = read_jsonl(result_dir / "target_candidate_log.jsonl")
    track_quality = read_jsonl(result_dir / "track_quality_log.jsonl")
    reid_events = read_jsonl(result_dir / "reid_events.jsonl")
    sanitizer_events = read_jsonl(result_dir / "detection_sanitizer_events.jsonl")

    state_by_frame = {}
    for row in target_state:
        fi = int(row["frame_index"])
        if start_frame <= fi <= end_frame:
            state_by_frame[fi] = row

    cand_by_frame = defaultdict(list)
    for row in target_candidate:
        fi = int(row["frame_index"])
        if start_frame <= fi <= end_frame:
            cand_by_frame[fi].append(row)

    quality_by_frame = defaultdict(list)
    for row in track_quality:
        fi = int(row["frame_index"])
        if start_frame <= fi <= end_frame:
            quality_by_frame[fi].append(row)

    events_by_frame = defaultdict(list)
    for row in reid_events:
        fi = int(row["frame_index"])
        if start_frame <= fi <= end_frame:
            events_by_frame[fi].append(row)

    sanitizer_by_frame = defaultdict(list)
    for row in sanitizer_events:
        fi = row.get("frame_index")
        if fi is None:
            continue
        fi = int(fi)
        if start_frame <= fi <= end_frame:
            sanitizer_by_frame[fi].append(row)

    frame_rows = []
    for fi in range(start_frame, end_frame + 1):
        state = state_by_frame.get(fi, {})
        candidates = cand_by_frame.get(fi, [])
        qualities = quality_by_frame.get(fi, [])
        events = events_by_frame.get(fi, [])
        sanitizers = sanitizer_by_frame.get(fi, [])

        best_candidate = None
        if candidates:
            best_candidate = sorted(
                candidates,
                key=lambda x: (
                    float(x.get("effective_score", -1.0)),
                    float(x.get("appearance_score", -1.0)),
                    float(x.get("spatial_score", -1.0)),
                ),
                reverse=True,
            )[0]

        target_track_id = state.get("target_track_id")
        target_track_quality = None
        if target_track_id is not None:
            for q in qualities:
                if int(q.get("track_id", -1)) == int(target_track_id):
                    target_track_quality = q
                    break

        frame_rows.append({
            "frame_index": fi,
            "visibility_state": state.get("visibility_state"),
            "target_locked": state.get("target_locked"),
            "target_identity_id": state.get("target_identity_id"),
            "target_track_id": state.get("target_track_id"),
            "identity_score": state.get("identity_score"),
            "best_candidate_track_id": best_candidate.get("track_id") if best_candidate else None,
            "best_candidate_effective_score": best_candidate.get("effective_score") if best_candidate else None,
            "best_candidate_appearance_score": best_candidate.get("appearance_score") if best_candidate else None,
            "best_candidate_spatial_score": best_candidate.get("spatial_score") if best_candidate else None,
            "best_candidate_quality_score": best_candidate.get("quality_score") if best_candidate else None,
            "best_candidate_merged_suspicious": best_candidate.get("merged_suspicious") if best_candidate else None,
            "best_candidate_quality_reasons": "|".join(best_candidate.get("quality_reasons", [])) if best_candidate else "",
            "target_track_quality_score": target_track_quality.get("quality_score") if target_track_quality else None,
            "target_track_merged_suspicious": target_track_quality.get("merged_suspicious") if target_track_quality else None,
            "target_track_quality_reasons": "|".join(target_track_quality.get("quality_reasons", [])) if target_track_quality else "",
            "num_candidates": len(candidates),
            "num_quality_rows": len(qualities),
            "num_reid_events": len(events),
            "event_types": "|".join(str(e.get("event_type")) for e in events),
            "num_sanitizer_events": len(sanitizers),
            "sanitizer_reasons": "|".join(str(e.get("reason")) for e in sanitizers),
        })

    json_path = out_prefix.with_suffix(".json")
    csv_path = out_prefix.with_suffix(".csv")

    json_path.write_text(json.dumps(frame_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(frame_rows[0].keys()) if frame_rows else [])
        if frame_rows:
            writer.writeheader()
            writer.writerows(frame_rows)

    print("json_out =", json_path)
    print("csv_out  =", csv_path)
    print(json.dumps(frame_rows[:10], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
