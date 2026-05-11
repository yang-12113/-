from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_audit_data(result_dir: Path) -> dict[str, Any]:
    """Load target_state, run_summary, and classify rows by visibility."""
    target_state_path = result_dir / "target_state.jsonl"
    run_summary_path = result_dir / "run_summary.json"
    if not target_state_path.exists():
        raise FileNotFoundError(f"Missing {target_state_path}")
    rows = read_jsonl(target_state_path)
    summary = {}
    if run_summary_path.exists():
        summary = json.loads(run_summary_path.read_text(encoding="utf-8-sig"))
    visible_rows = [r for r in rows if r.get("visibility_state") == "BOUND_VISIBLE"]
    uncertain_rows = [r for r in rows if r.get("visibility_state") == "BOUND_UNCERTAIN"]
    lost_rows = [r for r in rows if r.get("visibility_state") == "BOUND_LOST"]
    return {
        "rows": rows, "summary": summary,
        "visible_rows": visible_rows, "uncertain_rows": uncertain_rows, "lost_rows": lost_rows,
    }


def _detect_switches(rows: list[dict], window_radius: int) -> dict[str, list]:
    """Detect identity switches, track switches, visibility transitions, and suspicious windows."""
    identity_switches: list[dict] = []
    track_switches: list[dict] = []
    visibility_transitions: list[dict] = []
    suspicious_windows: list[dict] = []
    prev = None
    current_nonvisible_start = None

    for r in rows:
        fi = int(r["frame_index"])
        vis = r.get("visibility_state")
        tid = r.get("target_identity_id")
        trk = r.get("target_track_id")
        locked = bool(r.get("target_locked"))

        if prev is not None:
            prev_vis = prev.get("visibility_state")
            prev_tid = prev.get("target_identity_id")
            prev_trk = prev.get("target_track_id")
            prev_locked = bool(prev.get("target_locked"))
            if prev_vis != vis:
                visibility_transitions.append({"frame_index": fi, "from_visibility": prev_vis, "to_visibility": vis})
            if (prev_vis == "BOUND_VISIBLE" and vis == "BOUND_VISIBLE" and prev_locked and locked
                    and prev_tid is not None and tid is not None and int(prev_tid) != int(tid)):
                identity_switches.append({
                    "frame_index": fi, "prev_identity_id": int(prev_tid), "new_identity_id": int(tid),
                    "prev_track_id": prev_trk, "new_track_id": trk,
                })
            if (prev_vis == "BOUND_VISIBLE" and vis == "BOUND_VISIBLE" and prev_locked and locked
                    and prev_trk is not None and trk is not None and int(prev_trk) != int(trk)):
                track_switches.append({"frame_index": fi, "prev_track_id": int(prev_trk), "new_track_id": int(trk), "identity_id": tid})

        if vis != "BOUND_VISIBLE":
            if current_nonvisible_start is None:
                current_nonvisible_start = fi
        else:
            if current_nonvisible_start is not None:
                suspicious_windows.append({
                    "reason": "non_visible_run", "start_frame": current_nonvisible_start, "end_frame": fi - 1,
                    "export_start": max(0, current_nonvisible_start - window_radius), "export_end": fi - 1 + window_radius,
                })
                current_nonvisible_start = None
        prev = r

    if current_nonvisible_start is not None:
        suspicious_windows.append({
            "reason": "non_visible_run", "start_frame": current_nonvisible_start,
            "end_frame": int(rows[-1]["frame_index"]),
            "export_start": max(0, current_nonvisible_start - window_radius), "export_end": int(rows[-1]["frame_index"]),
        })
    for item in identity_switches:
        fi = int(item["frame_index"])
        suspicious_windows.append({"reason": "identity_switch", "center_frame": fi, "export_start": max(0, fi - window_radius), "export_end": fi + window_radius})
    for item in track_switches:
        fi = int(item["frame_index"])
        suspicious_windows.append({"reason": "track_switch_visible", "center_frame": fi, "export_start": max(0, fi - window_radius), "export_end": fi + window_radius})

    return {
        "identity_switches": identity_switches, "track_switches": track_switches,
        "visibility_transitions": visibility_transitions, "suspicious_windows": suspicious_windows,
    }


def _collect_event_and_quality_stats(result_dir: Path) -> dict[str, Any]:
    """Collect event type stats and suspicious candidate/quality counts."""
    event_stats: dict[str, int] = {}
    reid_events_path = result_dir / "reid_events.jsonl"
    if reid_events_path.exists():
        for r in read_jsonl(reid_events_path):
            k = str(r.get("event_type", "UNKNOWN"))
            event_stats[k] = event_stats.get(k, 0) + 1

    candidate_suspicious = candidate_total = 0
    target_candidate_log_path = result_dir / "target_candidate_log.jsonl"
    if target_candidate_log_path.exists():
        for r in read_jsonl(target_candidate_log_path):
            candidate_total += 1
            if bool(r.get("merged_suspicious", False)):
                candidate_suspicious += 1

    generic_suspicious = generic_total = 0
    track_quality_log_path = result_dir / "track_quality_log.jsonl"
    if track_quality_log_path.exists():
        for r in read_jsonl(track_quality_log_path):
            generic_total += 1
            if bool(r.get("merged_suspicious", False)):
                generic_suspicious += 1

    return {
        "event_stats": event_stats,
        "candidate_suspicious": candidate_suspicious, "candidate_total": candidate_total,
        "generic_suspicious": generic_suspicious, "generic_total": generic_total,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit target identity / track switching from target_state.jsonl")
    ap.add_argument("--result-dir", required=True)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--window-radius", type=int, default=12)
    args = ap.parse_args()

    result_dir = Path(args.result_dir).resolve()
    data = _load_audit_data(result_dir)
    rows, summary = data["rows"], data["summary"]

    switches = _detect_switches(rows, args.window_radius)
    stats = _collect_event_and_quality_stats(result_dir)

    payload = {
        "result_dir": str(result_dir),
        "case_id": summary.get("case_id"),
        "final_state": summary.get("final_state"),
        "num_frames": len(rows),
        "num_visible_rows": len(data["visible_rows"]),
        "num_uncertain_rows": len(data["uncertain_rows"]),
        "num_lost_rows": len(data["lost_rows"]),
        "identity_switch_count": len(switches["identity_switches"]),
        "track_switch_count_visible": len(switches["track_switches"]),
        "visibility_transition_count": len(switches["visibility_transitions"]),
        "identity_switches": switches["identity_switches"],
        "track_switches": switches["track_switches"],
        "visibility_transitions": switches["visibility_transitions"][:200],
        "event_type_stats": stats["event_stats"],
        "target_candidate_suspicious": {
            "count": stats["candidate_suspicious"], "total": stats["candidate_total"],
            "ratio": (stats["candidate_suspicious"] / stats["candidate_total"]) if stats["candidate_total"] else None,
        },
        "generic_track_suspicious": {
            "count": stats["generic_suspicious"], "total": stats["generic_total"],
            "ratio": (stats["generic_suspicious"] / stats["generic_total"]) if stats["generic_total"] else None,
        },
        "suspicious_windows": switches["suspicious_windows"],
    }

    out_path = Path(args.out_json).resolve() if args.out_json else (result_dir / "target_switch_audit.json")
    write_json(out_path, payload)
    print("audit_out =", out_path)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
