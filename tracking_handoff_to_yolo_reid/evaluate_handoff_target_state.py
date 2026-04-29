#!/usr/bin/env python3
"""Evaluate handoff target_state output and compare it with orchard runtime baselines."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


PACKAGE_ROOT = Path(__file__).resolve().parent
KEY_FRAMES = [121, 201, 203, 207, 441]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate handoff target_state.jsonl.")
    parser.add_argument("--target-state", required=True, help="Handoff target_state.jsonl path.")
    parser.add_argument(
        "--runtime-baseline",
        action="append",
        default=[],
        help="Optional baseline in name=runtime_result_dir form. Can be repeated.",
    )
    parser.add_argument("--out-dir", required=True, help="Directory for JSON and Markdown reports.")
    parser.add_argument("--expected-frames", type=int, default=442)
    parser.add_argument("--max-lost-threshold", type=int, default=30)
    parser.add_argument("--visible-drop-tolerance", type=int, default=30)
    parser.add_argument("--lost-increase-tolerance", type=int, default=20)
    return parser.parse_args()


def resolve_path(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = PACKAGE_ROOT / path
    return path


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except Exception as exc:
                raise RuntimeError(f"Failed to parse JSONL at {path}:{line_number}: {exc}") from exc
    return rows


def read_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8-sig"))


def bbox_center(bbox: Optional[Iterable[float]]) -> Optional[Tuple[float, float]]:
    if bbox is None:
        return None
    values = [float(value) for value in bbox]
    if len(values) != 4:
        return None
    return ((values[0] + values[2]) / 2.0, (values[1] + values[3]) / 2.0)


def bbox_area(bbox: Optional[Iterable[float]]) -> Optional[float]:
    if bbox is None:
        return None
    values = [float(value) for value in bbox]
    if len(values) != 4:
        return None
    return max(0.0, values[2] - values[0]) * max(0.0, values[3] - values[1])


def dist(left: Tuple[float, float], right: Tuple[float, float]) -> float:
    return math.hypot(left[0] - right[0], left[1] - right[1])


def max_consecutive(rows: List[Dict[str, Any]], predicate) -> int:
    current = 0
    maximum = 0
    for row in rows:
        if predicate(row):
            current += 1
            maximum = max(maximum, current)
        else:
            current = 0
    return maximum


def top_jumps(rows: List[Dict[str, Any]], limit: int = 10) -> Dict[str, List[Dict[str, Any]]]:
    center_jumps: List[Dict[str, Any]] = []
    area_jumps: List[Dict[str, Any]] = []
    speed_jumps: List[Dict[str, Any]] = []
    previous_center: Optional[Tuple[float, float]] = None
    previous_area: Optional[float] = None
    previous_speed: Optional[float] = None

    for row in rows:
        frame_id = int(row.get("frame_id", row.get("frame_index", -1)))
        bbox = row.get("bbox") or row.get("target_bbox_xyxy")
        center = row.get("center")
        if center is not None and len(center) == 2:
            current_center = (float(center[0]), float(center[1]))
        else:
            current_center = bbox_center(bbox)
        current_area = row.get("area")
        current_area = float(current_area) if current_area is not None else bbox_area(bbox)

        current_speed: Optional[float] = None
        if current_center is not None and previous_center is not None:
            center_delta = dist(current_center, previous_center)
            current_speed = center_delta
            center_jumps.append({"frame": frame_id, "center_delta": center_delta, "state": row.get("state") or row.get("visibility_state")})
        if current_area is not None and previous_area is not None:
            area_delta = abs(current_area - previous_area)
            area_ratio = current_area / previous_area if previous_area > 1e-9 else None
            area_jumps.append({"frame": frame_id, "area_delta": area_delta, "area_ratio": area_ratio, "state": row.get("state") or row.get("visibility_state")})
        if current_speed is not None and previous_speed is not None:
            speed_jumps.append({"frame": frame_id, "speed_delta": abs(current_speed - previous_speed), "speed": current_speed, "state": row.get("state") or row.get("visibility_state")})

        if current_center is not None:
            previous_center = current_center
        if current_area is not None:
            previous_area = current_area
        if current_speed is not None:
            previous_speed = current_speed

    return {
        "center_jumps": sorted(center_jumps, key=lambda item: item["center_delta"], reverse=True)[:limit],
        "area_jumps": sorted(area_jumps, key=lambda item: item["area_delta"], reverse=True)[:limit],
        "speed_jumps": sorted(speed_jumps, key=lambda item: item["speed_delta"], reverse=True)[:limit],
    }


def summarize_handoff(rows: List[Dict[str, Any]], target_state_path: Path) -> Dict[str, Any]:
    valid_counts = Counter("valid" if row.get("valid") else "invalid" for row in rows)
    state_counts = Counter(str(row.get("state")) for row in rows)
    target_ids = sorted({row.get("target_id") for row in rows if row.get("target_id") is not None})
    keyframe_rows = {
        str(frame): next((row for row in rows if int(row.get("frame_id", -1)) == frame), None)
        for frame in KEY_FRAMES
    }
    comparable = {
        "visible_like": sum(1 for row in rows if row.get("valid") and row.get("state") in {"tracking", "reidentified"}),
        "uncertain_like": sum(1 for row in rows if row.get("valid") and row.get("state") in {"occluded", "extrapolated"}),
        "lost_like": sum(1 for row in rows if (not row.get("valid")) or row.get("state") == "lost"),
    }
    return {
        "path": str(target_state_path),
        "rows": len(rows),
        "first_row": rows[0] if rows else None,
        "last_row": rows[-1] if rows else None,
        "valid_counts": dict(valid_counts),
        "state_counts": dict(state_counts),
        "target_ids": target_ids,
        "target_id_stable": len(target_ids) <= 1,
        "reidentified_count": int(state_counts.get("reidentified", 0)),
        "max_consecutive_invalid_or_lost": max_consecutive(rows, lambda row: (not row.get("valid")) or row.get("state") == "lost"),
        "max_consecutive_invalid": max_consecutive(rows, lambda row: not row.get("valid")),
        "max_consecutive_lost": max_consecutive(rows, lambda row: row.get("state") == "lost"),
        "comparable_counts": comparable,
        "keyframes": keyframe_rows,
        "jump_stats": top_jumps(rows),
    }


def summarize_runtime_baseline(name: str, result_dir: Path) -> Dict[str, Any]:
    target_path = result_dir / "target_state.jsonl"
    run_summary = read_json_if_exists(result_dir / "run_summary.json") or {}
    rows = load_jsonl(target_path) if target_path.exists() else []
    states = Counter(str(row.get("visibility_state") or row.get("state")) for row in rows)
    identity_ids = sorted({row.get("target_identity_id") for row in rows if row.get("target_identity_id") is not None})
    track_ids = sorted({row.get("target_track_id") for row in rows if row.get("target_track_id") is not None})
    keyframe_rows = {
        str(frame): next((row for row in rows if int(row.get("frame_index", row.get("frame_id", -1))) == frame), None)
        for frame in KEY_FRAMES
    }
    comparable = {
        "visible_like": int(states.get("BOUND_VISIBLE", 0)),
        "uncertain_like": int(states.get("BOUND_UNCERTAIN", 0)),
        "lost_like": int(states.get("BOUND_LOST", 0)),
    }
    return {
        "name": name,
        "result_dir": str(result_dir),
        "rows": len(rows),
        "run_summary_counts": {
            "num_frames": run_summary.get("num_frames"),
            "num_visible_frames": run_summary.get("num_visible_frames"),
            "num_uncertain_frames": run_summary.get("num_uncertain_frames"),
            "num_lost_frames": run_summary.get("num_lost_frames"),
            "num_tracks_records": run_summary.get("num_tracks_records"),
            "num_identity_records": run_summary.get("num_identity_records"),
            "num_unique_identity_ids": run_summary.get("num_unique_identity_ids"),
        },
        "state_counts": dict(states),
        "target_identity_ids": identity_ids,
        "target_track_ids": track_ids,
        "comparable_counts": comparable,
        "first_row": rows[0] if rows else None,
        "last_row": rows[-1] if rows else None,
        "keyframes": keyframe_rows,
        "jump_stats": top_jumps(rows),
    }


def parse_runtime_baselines(values: List[str]) -> Dict[str, Path]:
    baselines: Dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--runtime-baseline must be name=path, got {value!r}")
        name, path_text = value.split("=", 1)
        baselines[name.strip()] = resolve_path(path_text.strip())
    return baselines


def decide(handoff: Dict[str, Any], baselines: Dict[str, Dict[str, Any]], args: argparse.Namespace) -> Tuple[str, List[str]]:
    reasons: List[str] = []
    rows = int(handoff["rows"])
    if rows < max(1, int(args.expected_frames * 0.9)):
        reasons.append(f"handoff rows {rows} are below 90% of expected_frames={args.expected_frames}")
    if not handoff["target_id_stable"]:
        reasons.append(f"handoff target_id is not stable: {handoff['target_ids']}")
    if int(handoff["max_consecutive_invalid_or_lost"]) > int(args.max_lost_threshold):
        reasons.append(
            f"max_consecutive_invalid_or_lost={handoff['max_consecutive_invalid_or_lost']} exceeds {args.max_lost_threshold}"
        )

    rootfix = baselines.get("rootfix_v2")
    if rootfix:
        handoff_counts = handoff["comparable_counts"]
        rootfix_counts = rootfix["comparable_counts"]
        if handoff_counts["visible_like"] < rootfix_counts["visible_like"] - int(args.visible_drop_tolerance):
            reasons.append(
                f"visible_like {handoff_counts['visible_like']} is more than {args.visible_drop_tolerance} below rootfix_v2 {rootfix_counts['visible_like']}"
            )
        if handoff_counts["lost_like"] > rootfix_counts["lost_like"] + int(args.lost_increase_tolerance):
            reasons.append(
                f"lost_like {handoff_counts['lost_like']} is more than {args.lost_increase_tolerance} above rootfix_v2 {rootfix_counts['lost_like']}"
            )

    if reasons:
        return "hold_for_tracking_fix", reasons
    return "needs_manual_video_review", [
        "Automatic metrics passed hard gates, but handoff TargetManager lacks rootfix_v2 suspicious-crop protection and target identity semantics; review rendered key frames before bridge precheck."
    ]


def markdown_report(report: Dict[str, Any]) -> str:
    handoff = report["handoff"]
    lines = [
        "# Handoff Target State Evaluation",
        "",
        f"Decision: `{report['decision']}`",
        "",
        "## Handoff Summary",
        "",
        f"- Rows: {handoff['rows']}",
        f"- Valid counts: `{handoff['valid_counts']}`",
        f"- State counts: `{handoff['state_counts']}`",
        f"- Target IDs: `{handoff['target_ids']}`",
        f"- Max consecutive invalid/lost: `{handoff['max_consecutive_invalid_or_lost']}`",
        f"- Comparable counts: `{handoff['comparable_counts']}`",
        "",
        "## Adapter Summaries",
        "",
        f"- Detector: `{report.get('detector_summary')}`",
        f"- ReID: `{report.get('reid_summary')}`",
        "",
        "## Baseline Comparison",
        "",
    ]
    for name, baseline in report["runtime_baselines"].items():
        lines.extend(
            [
                f"### {name}",
                "",
                f"- Rows: {baseline['rows']}",
                f"- State counts: `{baseline['state_counts']}`",
                f"- Comparable counts: `{baseline['comparable_counts']}`",
                f"- Target identity IDs: `{baseline['target_identity_ids']}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Top Jump Frames",
            "",
            f"- Center jumps: `{handoff['jump_stats']['center_jumps'][:5]}`",
            f"- Area jumps: `{handoff['jump_stats']['area_jumps'][:5]}`",
            f"- Speed jumps: `{handoff['jump_stats']['speed_jumps'][:5]}`",
            "",
            "## Decision Reasons",
            "",
        ]
    )
    lines.extend([f"- {reason}" for reason in report["decision_reasons"]])
    lines.extend(
        [
            "",
            "## Risk Notes",
            "",
            "- Handoff `target_id` stability is not equivalent to orchard runtime `target_identity_id` correctness.",
            "- Handoff TargetManager prioritizes direct track hold and lacks rootfix_v2 suspicious crop / feature-bank suppression.",
            "- This report is offline evidence only and does not prove car bridge readiness without rendered video review.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    target_state_path = resolve_path(args.target_state)
    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(target_state_path)
    handoff = summarize_handoff(rows, target_state_path)
    baseline_paths = parse_runtime_baselines(args.runtime_baseline)
    baselines = {
        name: summarize_runtime_baseline(name, path)
        for name, path in baseline_paths.items()
    }
    decision, reasons = decide(handoff, baselines, args)

    detector_summary = read_json_if_exists(target_state_path.parent / "detector_adapter_summary.json")
    reid_summary = read_json_if_exists(target_state_path.parent / "reid_adapter_summary.json")

    report = {
        "decision": decision,
        "decision_reasons": reasons,
        "schema_mapping": {
            "handoff_visible_like": "valid=true and state in {tracking,reidentified}",
            "handoff_uncertain_like": "valid=true and state in {occluded,extrapolated}",
            "handoff_lost_like": "valid=false or state=lost",
            "runtime_visible_like": "visibility_state=BOUND_VISIBLE",
            "runtime_uncertain_like": "visibility_state=BOUND_UNCERTAIN",
            "runtime_lost_like": "visibility_state=BOUND_LOST",
            "identity_warning": "handoff target_id is not equivalent to runtime target_identity_id",
        },
        "handoff": handoff,
        "runtime_baselines": baselines,
        "detector_summary": detector_summary,
        "reid_summary": reid_summary,
    }

    json_path = out_dir / "handoff_eval_report.json"
    md_path = out_dir / "handoff_eval_report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(report), encoding="utf-8")
    print(json.dumps({"ok": True, "decision": decision, "json": str(json_path), "markdown": str(md_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

