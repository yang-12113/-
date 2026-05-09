from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


NO_CONTROL_ACTION = "NO_CONTROL_SHADOW_ONLY"
MIN_REQUIRED_CLEARANCE_M = 0.20


def _read_json(path: Path) -> Any:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return json.loads(path.read_text(encoding=encoding))
        except UnicodeDecodeError:
            continue
    return json.loads(path.read_text(encoding="utf-8-sig"))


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


def _safe_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _track_list(payload: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("tracked_objects", "objects", "tracks"):
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    if "class_name" in payload and "bbox" in payload:
        return [payload]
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


def _bbox_center_x(item: dict[str, Any]) -> float | None:
    bbox = _bbox_xyxy(item)
    if bbox is None:
        return None
    return (float(bbox[0]) + float(bbox[2])) * 0.5


def _image_width(payload: dict[str, Any]) -> float:
    for key in ("bbox_width", "image_width", "source_width", "frame_width"):
        width = _safe_float(payload.get(key))
        if width is not None and width > 1:
            return width
    return 640.0


def _zone_for_track(payload: dict[str, Any], item: dict[str, Any]) -> str:
    cx = _bbox_center_x(item)
    if cx is None:
        return "unknown"
    width = max(1.0, _image_width(payload))
    if cx < width / 3.0:
        return "left"
    if cx > width * 2.0 / 3.0:
        return "right"
    return "center"


def _distance_m(item: dict[str, Any]) -> tuple[float | None, str | None]:
    for key in ("min_distance_m", "nearest_distance_m", "distance_m", "weighted_distance_m"):
        value = _safe_float(item.get(key))
        if value is not None and value >= 0.0:
            return value, key
    return None, None


def _metric_valid(item: dict[str, Any]) -> tuple[bool, str]:
    distance, distance_key = _distance_m(item)
    if distance is None:
        return False, "missing_metric_distance"
    points = _safe_int(item.get("lidar_points_count", item.get("points_count", 0)), 0)
    if points <= 0:
        return False, "no_lidar_points"
    status = str(item.get("status", "ok")).strip().lower()
    if status not in {"", "ok", "valid", "tracked", "distance_ok", "measured"}:
        return False, f"status_{status}"
    return True, str(distance_key)


def decide_shadow_state(
    payload: dict[str, Any],
    *,
    required_clearance_m: float,
    front_watch_distance_m: float,
    stale_ms: int,
) -> dict[str, Any]:
    now_ms = int(time.time() * 1000)
    stamp = _safe_float(payload.get("stamp"))
    stamp_ms = int(stamp * 1000) if stamp is not None and stamp < 10_000_000_000 else int(stamp or now_ms)
    stale = bool(stale_ms > 0 and now_ms - stamp_ms > stale_ms)
    obstacles = []
    zone_nearest: dict[str, float | None] = {"left": None, "center": None, "right": None}
    zone_metric_counts = Counter()
    zone_visual_counts = Counter()
    invalid_metric_reasons = Counter()
    metric_valid_any = False
    visual_only_any = False

    for item in _track_list(payload):
        if not _is_obstacle(item):
            continue
        zone = _zone_for_track(payload, item)
        distance, distance_key = _distance_m(item)
        metric_ok, metric_reason = _metric_valid(item)
        if metric_ok:
            metric_valid_any = True
            zone_metric_counts[zone] += 1
            if zone in zone_nearest:
                current = zone_nearest[zone]
                zone_nearest[zone] = distance if current is None else min(current, distance)  # type: ignore[arg-type]
        else:
            visual_only_any = True
            zone_visual_counts[zone] += 1
            invalid_metric_reasons[metric_reason] += 1
        obstacles.append(
            {
                "track_id": item.get("track_id"),
                "class_name": item.get("class_name"),
                "zone": zone,
                "bbox": _bbox_xyxy(item),
                "metric_valid": bool(metric_ok),
                "metric_reason": metric_reason,
                "distance_m": distance,
                "distance_key": distance_key,
                "lidar_points_count": _safe_int(item.get("lidar_points_count", item.get("points_count", 0)), 0),
                "status": item.get("status"),
            }
        )

    center_nearest = zone_nearest.get("center")
    front_blocked = bool(center_nearest is not None and center_nearest <= float(front_watch_distance_m))
    left_open_hint = zone_nearest.get("left") is None
    right_open_hint = zone_nearest.get("right") is None

    reason = "no_obstacle_tracks"
    recommended_direction = "no_obstacle_continue_review"
    if stale:
        recommended_direction = "hold_or_slow_review"
        reason = "attention_payload_stale"
    elif not obstacles:
        reason = "no_obstacle_tracks"
    elif visual_only_any and not metric_valid_any:
        recommended_direction = "hold_or_slow_review"
        reason = "visual_obstacle_without_lidar_metric"
    elif front_blocked:
        left_dist = zone_nearest.get("left")
        right_dist = zone_nearest.get("right")
        if left_open_hint and right_open_hint:
            recommended_direction = "left_or_right_review"
            reason = "center_metric_obstacle_side_zones_without_metric_obstacle"
        elif left_open_hint:
            recommended_direction = "left_review"
            reason = "center_metric_obstacle_left_without_metric_obstacle"
        elif right_open_hint:
            recommended_direction = "right_review"
            reason = "center_metric_obstacle_right_without_metric_obstacle"
        elif (left_dist or 0.0) > (right_dist or 0.0):
            recommended_direction = "left_review"
            reason = "center_metric_obstacle_left_farther_than_right"
        elif (right_dist or 0.0) > (left_dist or 0.0):
            recommended_direction = "right_review"
            reason = "center_metric_obstacle_right_farther_than_left"
        else:
            recommended_direction = "blocked_no_safe_path"
            reason = "center_metric_obstacle_no_better_side_hint"
    elif metric_valid_any:
        recommended_direction = "forward_review"
        reason = "metric_obstacles_not_blocking_center"

    # /attention/tracked_objects_json only contains object distances, not a full
    # free-space scan. Do not claim a physical 0.2 m route clearance from this
    # message alone.
    clearance_proven = bool(payload.get("clearance_proven", False))

    return {
        "stamp": float(time.time()),
        "source_stamp": payload.get("stamp"),
        "frame_index": payload.get("frame_index"),
        "required_clearance_m": float(required_clearance_m),
        "front_watch_distance_m": float(front_watch_distance_m),
        "front_blocked": bool(front_blocked),
        "left_clearance_m": payload.get("left_clearance_m"),
        "center_clearance_m": payload.get("center_clearance_m"),
        "right_clearance_m": payload.get("right_clearance_m"),
        "left_nearest_obstacle_m": zone_nearest.get("left"),
        "center_nearest_obstacle_m": zone_nearest.get("center"),
        "right_nearest_obstacle_m": zone_nearest.get("right"),
        "metric_valid": bool(metric_valid_any),
        "clearance_proven": bool(clearance_proven),
        "clearance_evidence": "attention_object_distances_only" if not clearance_proven else payload.get("clearance_evidence"),
        "full_scan_available": bool(payload.get("full_scan_available", False)),
        "recommended_direction": recommended_direction,
        "reason": reason,
        "control_action": NO_CONTROL_ACTION,
        "vehicle_command": None,
        "safety_flags": {
            "attention_stale": bool(stale),
            "visual_obstacle_without_lidar_metric": bool(visual_only_any and not metric_valid_any),
            "clearance_not_proven_without_scan": not clearance_proven,
            "no_control_output": True,
        },
        "zone_metric_counts": dict(zone_metric_counts),
        "zone_visual_counts": dict(zone_visual_counts),
        "invalid_metric_reasons": dict(invalid_metric_reasons),
        "obstacle_count": int(len(obstacles)),
        "obstacles": obstacles,
    }


def _write_summary(path: Path, rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    direction_counts = Counter(str(row.get("recommended_direction")) for row in rows)
    reason_counts = Counter(str(row.get("reason")) for row in rows)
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
        "front_blocked_rows": int(sum(1 for row in rows if row.get("front_blocked"))),
        "clearance_proven_rows": int(sum(1 for row in rows if row.get("clearance_proven"))),
        "direction_counts": dict(direction_counts),
        "reason_counts": dict(reason_counts),
        "safety_contract": {
            "shadow_only": True,
            "control_action": NO_CONTROL_ACTION,
            "does_not_publish_velocity_topics": True,
            "does_not_claim_0p2m_clearance_without_scan_free_space": True,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Shadow-only obstacle avoidance planner from /attention/tracked_objects_json records.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--attention-jsonl", default="", help="Recorded /attention/tracked_objects_json JSONL.")
    source.add_argument("--attention-latest-json", default="", help="Poll a latest /attention/tracked_objects_json JSON file.")
    parser.add_argument("--out-jsonl", required=True)
    parser.add_argument("--summary-json", default="")
    parser.add_argument("--required-clearance-m", type=float, default=MIN_REQUIRED_CLEARANCE_M)
    parser.add_argument("--front-watch-distance-m", type=float, default=1.0)
    parser.add_argument(
        "--stale-ms",
        type=int,
        default=-1,
        help="Stale threshold for live latest-json mode. Default: 300 for live polling, 0 for recorded JSONL replay.",
    )
    parser.add_argument("--poll-sec", type=float, default=0.05)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means all records / until interrupted for latest-json mode.")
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
                row = decide_shadow_state(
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
                    row = decide_shadow_state(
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
