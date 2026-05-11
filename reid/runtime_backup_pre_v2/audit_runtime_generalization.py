from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as exc:
                raise RuntimeError(f"Failed to parse {path} line {line_number}: {exc}") from exc
    return rows


def require_file(path: Path, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not a file: {path}")
    return path


def duplicate_frame_assignments(identity_rows: list[dict[str, Any]]) -> dict[str, Any]:
    duplicate_identity_frames = []
    duplicate_track_frames = []
    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in identity_rows:
        by_frame[int(row["frame_index"])].append(row)

    for frame_index, rows in sorted(by_frame.items()):
        identity_counts = Counter(int(row["identity_id"]) for row in rows if row.get("identity_id") is not None)
        track_counts = Counter(int(row["track_id"]) for row in rows if row.get("track_id") is not None)
        duplicate_identities = {str(k): v for k, v in identity_counts.items() if v > 1}
        duplicate_tracks = {str(k): v for k, v in track_counts.items() if v > 1}
        if duplicate_identities:
            duplicate_identity_frames.append({"frame_index": frame_index, "duplicates": duplicate_identities})
        if duplicate_tracks:
            duplicate_track_frames.append({"frame_index": frame_index, "duplicates": duplicate_tracks})

    return {
        "duplicate_identity_frame_count": len(duplicate_identity_frames),
        "duplicate_track_frame_count": len(duplicate_track_frames),
        "duplicate_identity_examples": duplicate_identity_frames[:20],
        "duplicate_track_examples": duplicate_track_frames[:20],
    }


def target_identity_consistency(target_rows: list[dict[str, Any]]) -> dict[str, Any]:
    ids = [
        int(row["target_identity_id"])
        for row in target_rows
        if row.get("target_identity_id") is not None
    ]
    visible_rows = [row for row in target_rows if row.get("visibility_state") == "BOUND_VISIBLE"]
    visible_track_ids = [
        int(row["target_track_id"])
        for row in visible_rows
        if row.get("target_track_id") is not None
    ]
    return {
        "target_identity_ids": sorted(set(ids)),
        "target_identity_constant": len(set(ids)) <= 1,
        "target_state_rows": len(target_rows),
        "visible_rows": len(visible_rows),
        "visible_track_id_changes": sum(
            1
            for prev, cur in zip(visible_track_ids, visible_track_ids[1:])
            if prev != cur
        ),
        "visibility_counts": dict(Counter(str(row.get("visibility_state")) for row in target_rows)),
    }


def identity_lifetime_stats(identity_rows: list[dict[str, Any]], target_identity_id: int | None) -> dict[str, Any]:
    by_identity: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in identity_rows:
        if row.get("identity_id") is not None:
            by_identity[int(row["identity_id"])].append(row)

    identities = []
    for identity_id, rows in sorted(by_identity.items()):
        frames = sorted(int(row["frame_index"]) for row in rows)
        tracks = sorted({int(row["track_id"]) for row in rows if row.get("track_id") is not None})
        gaps = [b - a for a, b in zip(frames, frames[1:])]
        identities.append(
            {
                "identity_id": identity_id,
                "is_target": target_identity_id is not None and identity_id == target_identity_id,
                "record_count": len(rows),
                "first_frame": frames[0] if frames else None,
                "last_frame": frames[-1] if frames else None,
                "track_ids": tracks,
                "track_id_count": len(tracks),
                "max_frame_gap": max(gaps) if gaps else 0,
            }
        )

    non_target_multi_track = [
        row for row in identities if not row["is_target"] and row["track_id_count"] > 1
    ]
    return {
        "identity_count": len(identities),
        "identities": identities,
        "non_target_multi_track_count": len(non_target_multi_track),
        "non_target_multi_track_examples": non_target_multi_track[:20],
    }


def event_quality_stats(
    events: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    track_quality_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    event_counts = Counter(str(row.get("event_type")) for row in events)
    suspicious_candidates = [
        row for row in candidates if bool(row.get("merged_suspicious", False))
    ]
    suspicious_generic_tracks = [
        row for row in track_quality_rows if bool(row.get("merged_suspicious", False))
    ]
    candidate_count = len(candidates)
    generic_count = len(track_quality_rows)
    return {
        "event_counts": dict(event_counts),
        "quality_suspicious_events": int(event_counts.get("TRACK_CROP_QUALITY_SUSPICIOUS", 0)),
        "target_candidate_quality_suspicious_events": int(event_counts.get("TARGET_CANDIDATE_QUALITY_SUSPICIOUS", 0)),
        "target_bbox_refined_events": int(event_counts.get("TARGET_BBOX_REFINED", 0)),
        "target_competitive_switch_events": int(event_counts.get("TARGET_TRACK_SWITCHED_COMPETITIVE", 0)),
        "candidate_rows": candidate_count,
        "candidate_merged_suspicious_rows": len(suspicious_candidates),
        "candidate_merged_suspicious_ratio": (
            len(suspicious_candidates) / candidate_count if candidate_count else None
        ),
        "generic_track_quality_rows": generic_count,
        "generic_track_merged_suspicious_rows": len(suspicious_generic_tracks),
        "generic_track_merged_suspicious_ratio": (
            len(suspicious_generic_tracks) / generic_count if generic_count else None
        ),
        "generic_quality_reason_counts": dict(
            Counter(reason for row in suspicious_generic_tracks for reason in row.get("quality_reasons", []))
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit runtime identity invariants beyond case-specific keyframes.")
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--max-generic-suspicious-ratio", type=float, default=0.35)
    parser.add_argument("--max-target-refined-events", type=int, default=40)
    args = parser.parse_args()

    result_dir = Path(args.result_dir).resolve()
    summary = read_json(require_file(result_dir / "run_summary.json", "run_summary.json"))
    target_rows = read_jsonl(require_file(result_dir / "target_state.jsonl", "target_state.jsonl"))
    identity_rows = read_jsonl(require_file(result_dir / "identity_tracks.jsonl", "identity_tracks.jsonl"))
    events = read_jsonl(require_file(result_dir / "reid_events.jsonl", "reid_events.jsonl"))
    candidate_log = read_jsonl(require_file(result_dir / "target_candidate_log.jsonl", "target_candidate_log.jsonl"))
    track_quality_path = result_dir / "track_quality_log.jsonl"
    track_quality_log = read_jsonl(track_quality_path) if track_quality_path.exists() else []

    target_identity_id = summary.get("target_identity_id")
    target_identity_id = int(target_identity_id) if target_identity_id is not None else None

    target_check = target_identity_consistency(target_rows)
    duplicate_check = duplicate_frame_assignments(identity_rows)
    lifetime_check = identity_lifetime_stats(identity_rows, target_identity_id)
    event_check = event_quality_stats(events, candidate_log, track_quality_log)

    invariant_ok = (
        target_check["target_identity_constant"]
        and duplicate_check["duplicate_identity_frame_count"] == 0
        and duplicate_check["duplicate_track_frame_count"] == 0
    )
    strict_failures: list[str] = []
    generic_ratio = event_check.get("generic_track_merged_suspicious_ratio")
    if args.strict:
        if generic_ratio is None:
            strict_failures.append("missing generic track quality ratio")
        elif float(generic_ratio) > float(args.max_generic_suspicious_ratio):
            strict_failures.append(
                f"generic suspicious ratio {generic_ratio:.4f} exceeds {args.max_generic_suspicious_ratio:.4f}"
            )
        refined_events = int(event_check.get("target_bbox_refined_events", 0))
        if refined_events > int(args.max_target_refined_events):
            strict_failures.append(
                f"TARGET_BBOX_REFINED count {refined_events} exceeds {args.max_target_refined_events}"
            )
    ok = invariant_ok and not strict_failures

    payload = {
        "result_dir": str(result_dir),
        "case_id": summary.get("case_id"),
        "ok": ok,
        "strict": bool(args.strict),
        "strict_failures": strict_failures,
        "target_check": target_check,
        "same_frame_assignment_check": duplicate_check,
        "identity_lifetime_check": lifetime_check,
        "event_quality_stats": event_check,
        "interpretation": (
            "This is an invariant audit, not proof of global ReID generalization. "
            "High suspicious/refined event counts indicate runtime still depends on defensive crop-quality logic."
        ),
    }

    if args.out_json:
        out_json = Path(args.out_json).resolve()
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
