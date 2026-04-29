from __future__ import annotations

import argparse
import json
from pathlib import Path

from verify_runtime_common import load_jsonl, read_json, verify_identity_keyframes, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Systemic runtime ReID regression checks.")
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--target-identity-id", type=int, default=1)
    args = parser.parse_args()

    case_dir = Path(args.case_dir).resolve()
    result_dir = Path(args.result_dir).resolve()
    target_state_path = result_dir / "target_state.jsonl"
    identity_tracks_path = result_dir / "identity_tracks.jsonl"
    events_path = result_dir / "reid_events.jsonl"
    expected_path = case_dir / "expected_identity_keyframes.json"

    keyframe_checks, identity_consistency, keyframes_passed = verify_identity_keyframes(expected_path, target_state_path)
    identity_rows = load_jsonl(identity_tracks_path) if identity_tracks_path.exists() else []
    target_rows = load_jsonl(target_state_path)
    events = load_jsonl(events_path) if events_path.exists() else []

    rows_have_ids = all(row.get("identity_id") is not None and row.get("track_id") is not None for row in identity_rows)
    target_identity_values = {
        int(row["target_identity_id"])
        for row in target_rows
        if row.get("target_identity_id") is not None
    }
    target_identity_constant = target_identity_values == {int(args.target_identity_id)}
    competitive_switch_events = [
        row for row in events if row.get("event_type") == "TARGET_TRACK_SWITCHED_COMPETITIVE"
    ]
    suspicious_events = [
        row for row in events if row.get("event_type") in {"TRACK_CROP_QUALITY_SUSPICIOUS", "TARGET_CURRENT_TRACK_REJECTED_MERGED"}
    ]

    payload = {
        "case_dir": str(case_dir),
        "result_dir": str(result_dir),
        "keyframes_passed": bool(keyframes_passed),
        "identity_consistency": identity_consistency,
        "identity_tracks_have_identity_and_track": bool(rows_have_ids),
        "target_identity_values": sorted(target_identity_values),
        "target_identity_constant": bool(target_identity_constant),
        "competitive_switch_event_count": len(competitive_switch_events),
        "suspicious_crop_event_count": len(suspicious_events),
        "keyframe_checks": keyframe_checks,
        "passed": bool(keyframes_passed and rows_have_ids and target_identity_constant),
    }
    out = result_dir / "systemic_regression.json"
    write_json(out, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
