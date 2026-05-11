from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

MIN_REQUIRED_CLEARANCE_M = 0.20
NO_CONTROL_ACTION = "NO_CONTROL_SHADOW_ONLY"


def _safe_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line_index, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                yield {"_parse_error": f"json_decode_error_line_{line_index}", "raw_line": text[:240]}
                continue
            if isinstance(payload, dict):
                yield payload
            else:
                yield {"_parse_error": f"json_root_not_object_line_{line_index}"}


def _track_list(payload: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("tracked_objects", "objects", "tracks"):
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return []


def _is_obstacle(item: dict[str, Any]) -> bool:
    class_name = str(item.get("class_name", item.get("label", ""))).strip().lower()
    return class_name == "obstacle" or class_name.startswith("obstacle:")


def _bbox_xyxy(item: dict[str, Any]) -> list[float] | None:
    value = item.get("bbox", item.get("bbox_xyxy"))
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        return [float(v) for v in value]
    except (TypeError, ValueError):
        return None


def _image_width(payload: dict[str, Any]) -> float:
    for key in ("bbox_width", "image_width", "source_width", "frame_width"):
        value = _safe_float(payload.get(key))
        if value is not None and value > 1.0:
            return value
    return 640.0


def _zone_for_track(payload: dict[str, Any], item: dict[str, Any]) -> str:
    bbox = _bbox_xyxy(item)
    if bbox is None:
        return "unknown"
    center_x = (bbox[0] + bbox[2]) * 0.5
    width = max(1.0, _image_width(payload))
    if center_x < width / 3.0:
        return "left"
    if center_x > width * 2.0 / 3.0:
        return "right"
    return "center"


def _distance_m(item: dict[str, Any]) -> tuple[float | None, str | None]:
    for key in ("min_distance_m", "nearest_distance_m", "distance_m", "weighted_distance_m"):
        value = _safe_float(item.get(key))
        if value is not None and value >= 0.0:
            return value, key
    return None, None


def _metric_valid(item: dict[str, Any]) -> tuple[bool, str]:
    distance, key = _distance_m(item)
    if distance is None:
        return False, "missing_metric_distance"
    if _safe_int(item.get("lidar_points_count", item.get("points_count", 0))) <= 0:
        return False, "no_lidar_points"
    status = str(item.get("status", "ok")).strip().lower()
    if status not in {"", "ok", "valid", "tracked", "distance_ok", "measured"}:
        return False, f"status_{status}"
    return True, str(key)


def _payload_stale(payload: dict[str, Any], stale_ms: int) -> bool:
    if stale_ms <= 0:
        return False
    stamp = _safe_float(payload.get("stamp"))
    if stamp is None:
        return True
    stamp_ms = int(stamp * 1000) if stamp < 10_000_000_000 else int(stamp)
    return int(time.time() * 1000) - stamp_ms > stale_ms


def decide_avoidance_state(
    payload: dict[str, Any],
    *,
    required_clearance_m: float = MIN_REQUIRED_CLEARANCE_M,
    front_watch_distance_m: float = 1.0,
    stale_ms: int = 0,
) -> dict[str, Any]:
    if float(required_clearance_m) < MIN_REQUIRED_CLEARANCE_M:
        raise ValueError(f"required_clearance_m must be >= {MIN_REQUIRED_CLEARANCE_M:.2f}")

    stale = _payload_stale(payload, int(stale_ms))
    scan_available = bool(payload.get("scan_available", False))
    zone_nearest: dict[str, float | None] = {"left": None, "center": None, "right": None}
    zone_metric_counts = Counter()
    zone_visual_counts = Counter()
    invalid_metric_reasons = Counter()
    obstacles: list[dict[str, Any]] = []
    metric_valid_any = False
    visual_only_any = False

    for item in _track_list(payload):
        if not _is_obstacle(item):
            continue
        zone = _zone_for_track(payload, item)
        distance, distance_key = _distance_m(item)
        metric_ok, metric_reason = _metric_valid(item)
        effective_metric_ok = bool(scan_available and metric_ok)
        if effective_metric_ok and zone in zone_nearest:
            metric_valid_any = True
            zone_metric_counts[zone] += 1
            current = zone_nearest[zone]
            zone_nearest[zone] = distance if current is None else min(current, distance)  # type: ignore[arg-type]
        else:
            visual_only_any = True
            zone_visual_counts[zone] += 1
            invalid_metric_reasons[metric_reason if scan_available else "scan_unavailable"] += 1
        obstacles.append(
            {
                "track_id": item.get("track_id"),
                "class_name": item.get("class_name"),
                "zone": zone,
                "bbox": _bbox_xyxy(item),
                "metric_valid": bool(effective_metric_ok),
                "metric_reason": metric_reason if scan_available else "scan_unavailable",
                "distance_m": distance,
                "distance_key": distance_key,
                "lidar_points_count": _safe_int(item.get("lidar_points_count", item.get("points_count", 0))),
                "status": item.get("status"),
            }
        )

    center_nearest = zone_nearest["center"]
    left_nearest = zone_nearest["left"]
    right_nearest = zone_nearest["right"]
    front_blocked = bool(center_nearest is not None and center_nearest <= float(front_watch_distance_m))

    avoidance_state = "CLEAR"
    recommended_direction = "forward_review"
    reason = "no_metric_obstacle_blocking_path"

    if stale or not scan_available:
        avoidance_state = "INVALID_SENSOR"
        recommended_direction = "hold_or_slow_review"
        reason = "attention_stale" if stale else "scan_unavailable"
    elif not obstacles:
        avoidance_state = "CLEAR"
        recommended_direction = "forward_review"
        reason = "no_obstacle_tracks"
    elif visual_only_any and not metric_valid_any:
        avoidance_state = "SLOW"
        recommended_direction = "hold_or_slow_review"
        reason = "visual_obstacle_without_lidar_metric"
    elif front_blocked:
        left_ok = left_nearest is None or left_nearest >= float(required_clearance_m)
        right_ok = right_nearest is None or right_nearest >= float(required_clearance_m)
        if left_ok and not right_ok:
            avoidance_state = "AVOID_LEFT"
            recommended_direction = "left_review"
            reason = "center_blocked_left_clearer"
        elif right_ok and not left_ok:
            avoidance_state = "AVOID_RIGHT"
            recommended_direction = "right_review"
            reason = "center_blocked_right_clearer"
        elif left_ok and right_ok:
            if (left_nearest or float("inf")) >= (right_nearest or float("inf")):
                avoidance_state = "AVOID_LEFT"
                recommended_direction = "left_review"
                reason = "center_blocked_left_at_least_as_clear"
            else:
                avoidance_state = "AVOID_RIGHT"
                recommended_direction = "right_review"
                reason = "center_blocked_right_clearer"
        else:
            avoidance_state = "BLOCKED_STOP"
            recommended_direction = "blocked_no_safe_path"
            reason = "center_blocked_no_side_clearance"
    elif metric_valid_any:
        avoidance_state = "CLEAR"
        recommended_direction = "forward_review"
        reason = "metric_obstacles_not_blocking_center"

    # Object-distance attention does not prove full path clearance unless a
    # lower-level scan/free-space module explicitly supplies that proof.
    clearance_proven = bool(payload.get("clearance_proven", False))
    if avoidance_state in {"AVOID_LEFT", "AVOID_RIGHT", "CLEAR"} and not clearance_proven:
        reason = f"{reason}_clearance_not_proven"

    command_shadow = {
        "linear_x_mps": 0.0 if avoidance_state in {"BLOCKED_STOP", "INVALID_SENSOR"} else (0.05 if avoidance_state == "SLOW" else 0.08),
        "angular_z_radps": 0.0,
    }
    if avoidance_state == "AVOID_LEFT":
        command_shadow["linear_x_mps"] = 0.04
        command_shadow["angular_z_radps"] = 0.20
    elif avoidance_state == "AVOID_RIGHT":
        command_shadow["linear_x_mps"] = 0.04
        command_shadow["angular_z_radps"] = -0.20

    return {
        "stamp": float(time.time()),
        "source_stamp": payload.get("stamp"),
        "frame_index": payload.get("frame_index"),
        "avoidance_state": avoidance_state,
        "recommended_direction": recommended_direction,
        "reason": reason,
        "required_clearance_m": float(required_clearance_m),
        "front_watch_distance_m": float(front_watch_distance_m),
        "front_blocked": bool(front_blocked),
        "left_clearance_m": payload.get("left_clearance_m"),
        "center_clearance_m": payload.get("center_clearance_m"),
        "right_clearance_m": payload.get("right_clearance_m"),
        "left_nearest_obstacle_m": left_nearest,
        "center_nearest_obstacle_m": center_nearest,
        "right_nearest_obstacle_m": right_nearest,
        "metric_valid": bool(metric_valid_any),
        "clearance_proven": bool(clearance_proven),
        "clearance_evidence": payload.get("clearance_evidence") if clearance_proven else "attention_object_distances_only",
        "full_scan_available": bool(payload.get("full_scan_available", False)),
        "control_action": NO_CONTROL_ACTION,
        "vehicle_command": None,
        "shadow_command": command_shadow,
        "safety_flags": {
            "scan_stale": bool(stale),
            "vision_stale": bool(stale),
            "scan_unavailable": not scan_available,
            "no_lidar_points": bool(visual_only_any and not metric_valid_any),
            "calibration_missing": not bool(payload.get("calibration_valid", False)),
            "low_confidence": bool(any(_safe_float(item.get("confidence")) is not None and _safe_float(item.get("confidence")) < 0.35 for item in _track_list(payload))),
            "edge_case": bool(invalid_metric_reasons),
            "clearance_not_proven": not clearance_proven,
            "no_control_output": True,
        },
        "zone_metric_counts": dict(zone_metric_counts),
        "zone_visual_counts": dict(zone_visual_counts),
        "invalid_metric_reasons": dict(invalid_metric_reasons),
        "obstacle_count": int(len(obstacles)),
        "obstacles": obstacles,
    }


def _write_summary(path: Path, rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    state_counts = Counter(str(row.get("avoidance_state")) for row in rows)
    reason_counts = Counter(str(row.get("reason")) for row in rows)
    danger_frames = [
        row.get("frame_index")
        for row in rows
        if row.get("avoidance_state") in {"SLOW", "AVOID_LEFT", "AVOID_RIGHT", "BLOCKED_STOP", "INVALID_SENSOR"}
    ]
    summary = {
        "ok": True,
        "created_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "input_attention_jsonl": str(args.attention_jsonl) if args.attention_jsonl else None,
        "input_attention_latest_json": str(args.attention_latest_json) if args.attention_latest_json else None,
        "out_jsonl": str(args.out_jsonl),
        "required_clearance_m": float(args.required_clearance_m),
        "front_watch_distance_m": float(args.front_watch_distance_m),
        "row_count": int(len(rows)),
        "metric_valid_rows": int(sum(1 for row in rows if row.get("metric_valid"))),
        "clearance_proven_rows": int(sum(1 for row in rows if row.get("clearance_proven"))),
        "front_blocked_rows": int(sum(1 for row in rows if row.get("front_blocked"))),
        "state_counts": dict(state_counts),
        "reason_counts": dict(reason_counts),
        "danger_frame_count": int(len(danger_frames)),
        "danger_frame_examples": danger_frames[:50],
        "safety_contract": {
            "shadow_only": True,
            "control_action": NO_CONTROL_ACTION,
            "does_not_publish_velocity_topics": True,
            "required_clearance_m_minimum": MIN_REQUIRED_CLEARANCE_M,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lidar-grounded shadow planner from /attention/tracked_objects_json.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--attention-jsonl", default="")
    source.add_argument("--attention-latest-json", default="")
    parser.add_argument("--out-jsonl", required=True)
    parser.add_argument("--summary-json", default="")
    parser.add_argument("--required-clearance-m", type=float, default=MIN_REQUIRED_CLEARANCE_M)
    parser.add_argument("--front-watch-distance-m", type=float, default=1.0)
    parser.add_argument("--stale-ms", type=int, default=-1)
    parser.add_argument("--poll-sec", type=float, default=0.05)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--print", action="store_true", dest="print_rows")
    args = parser.parse_args()
    if float(args.required_clearance_m) < MIN_REQUIRED_CLEARANCE_M:
        parser.error(f"--required-clearance-m must be >= {MIN_REQUIRED_CLEARANCE_M:.2f}")
    return args


def main() -> int:
    args = parse_args()
    stale_ms = int(args.stale_ms)
    if stale_ms < 0:
        stale_ms = 0 if args.attention_jsonl else 300
    out_path = Path(args.out_jsonl).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    max_frames = int(args.max_frames)

    with out_path.open("w", encoding="utf-8") as out:
        if args.attention_jsonl:
            for payload in _iter_jsonl(Path(args.attention_jsonl).resolve()):
                row = decide_avoidance_state(
                    payload,
                    required_clearance_m=float(args.required_clearance_m),
                    front_watch_distance_m=float(args.front_watch_distance_m),
                    stale_ms=stale_ms,
                )
                rows.append(row)
                line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                out.write(line + "\n")
                if args.print_rows:
                    print(line)
                if max_frames > 0 and len(rows) >= max_frames:
                    break
        else:
            latest = Path(args.attention_latest_json).resolve()
            last_text = None
            while True:
                try:
                    text = latest.read_text(encoding="utf-8-sig")
                except OSError:
                    time.sleep(max(0.01, float(args.poll_sec)))
                    continue
                if text != last_text:
                    last_text = text
                    try:
                        payload = json.loads(text)
                    except json.JSONDecodeError:
                        payload = {"_parse_error": "latest_json_decode_error"}
                    row = decide_avoidance_state(
                        payload,
                        required_clearance_m=float(args.required_clearance_m),
                        front_watch_distance_m=float(args.front_watch_distance_m),
                        stale_ms=stale_ms,
                    )
                    rows.append(row)
                    line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                    out.write(line + "\n")
                    out.flush()
                    if args.print_rows:
                        print(line)
                    if max_frames > 0 and len(rows) >= max_frames:
                        break
                time.sleep(max(0.01, float(args.poll_sec)))

    if args.summary_json:
        _write_summary(Path(args.summary_json).resolve(), rows, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
