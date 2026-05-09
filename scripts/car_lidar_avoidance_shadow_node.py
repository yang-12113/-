#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

MIN_REQUIRED_CLEARANCE_M = 0.20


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


def _tracks(payload: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("tracked_objects", "tracks", "objects"):
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return []


def _is_obstacle(item: dict[str, Any]) -> bool:
    class_name = str(item.get("class_name", "")).lower()
    return class_name == "obstacle" or class_name.startswith("obstacle:")


def _bbox_center_x(payload: dict[str, Any], item: dict[str, Any]) -> tuple[float | None, float]:
    bbox = item.get("bbox", item.get("bbox_xyxy"))
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None, 640.0
    width = _safe_float(payload.get("bbox_width")) or _safe_float(payload.get("image_width")) or _safe_float(payload.get("source_width")) or 640.0
    return (float(bbox[0]) + float(bbox[2])) * 0.5, max(1.0, width)


def _zone(payload: dict[str, Any], item: dict[str, Any]) -> str:
    cx, width = _bbox_center_x(payload, item)
    if cx is None:
        return "unknown"
    if cx < width / 3.0:
        return "left"
    if cx > width * 2.0 / 3.0:
        return "right"
    return "center"


def _distance(item: dict[str, Any]) -> float | None:
    for key in ("min_distance_m", "nearest_distance_m", "distance_m", "weighted_distance_m"):
        value = _safe_float(item.get(key))
        if value is not None and value >= 0.0:
            return value
    return None


def _metric_ok(item: dict[str, Any]) -> bool:
    if _distance(item) is None:
        return False
    if _safe_int(item.get("lidar_points_count", 0)) <= 0:
        return False
    return str(item.get("status", "ok")).lower() in {"", "ok", "valid", "measured", "tracked"}


def _valid_scan_range(value: float, scan: LaserScan) -> bool:
    return math.isfinite(value) and float(scan.range_min) <= value <= float(scan.range_max)


def _sector_min(scan: LaserScan, start_deg: float, end_deg: float) -> tuple[float | None, int]:
    if scan.angle_increment == 0.0 or not scan.ranges:
        return None, 0
    start = math.radians(min(start_deg, end_deg))
    end = math.radians(max(start_deg, end_deg))
    values: list[float] = []
    # Some LSLiDAR drivers publish angles as 0..2*pi. Normalize every beam to
    # [-pi, pi] so sectors such as -35..35 correctly include the wrap-around
    # region near 2*pi. Missing this makes right/front obstacles invisible.
    for i, raw in enumerate(scan.ranges):
        value = float(raw)
        if not _valid_scan_range(value, scan):
            continue
        angle = float(scan.angle_min) + i * float(scan.angle_increment)
        normalized = math.atan2(math.sin(angle), math.cos(angle))
        if start <= normalized <= end:
            values.append(value)
    if not values:
        return None, 0
    return min(values), len(values)


def scan_sector_summary(scan: LaserScan | None, *, center_half_angle_deg: float, side_angle_deg: float) -> dict[str, Any]:
    if scan is None:
        return {"scan_metric_valid": False, "scan_points_count": 0, "scan_nearest": {"left": None, "center": None, "right": None}}
    center, center_count = _sector_min(scan, -center_half_angle_deg, center_half_angle_deg)
    left, left_count = _sector_min(scan, center_half_angle_deg, side_angle_deg)
    right, right_count = _sector_min(scan, -side_angle_deg, -center_half_angle_deg)
    total = center_count + left_count + right_count
    return {
        "scan_metric_valid": total > 0,
        "scan_points_count": total,
        "scan_nearest": {"left": left, "center": center, "right": right},
        "scan_sector_points": {"left": left_count, "center": center_count, "right": right_count},
    }


def _merge_nearest(primary: float | None, candidate: float | None) -> float | None:
    if candidate is None:
        return primary
    if primary is None:
        return candidate
    return min(primary, candidate)


def decide(
    payload: dict[str, Any],
    *,
    required_clearance_m: float,
    side_clearance_m: float,
    front_watch_distance_m: float,
    stale_ms: int,
    scan_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    now_ms = int(time.time() * 1000)
    stamp = _safe_float(payload.get("stamp"))
    stamp_ms = int(stamp * 1000) if stamp is not None and stamp < 10_000_000_000 else int(stamp or 0)
    stale = bool(stale_ms > 0 and (stamp is None or now_ms - stamp_ms > stale_ms))
    scan_available = bool(payload.get("scan_available", False))
    nearest: dict[str, float | None] = {"left": None, "center": None, "right": None}
    visual_only = False
    metric_any = False
    obstacle_count = 0
    for item in _tracks(payload):
        if not _is_obstacle(item):
            continue
        obstacle_count += 1
        zone = _zone(payload, item)
        distance = _distance(item)
        if scan_available and _metric_ok(item) and zone in nearest:
            metric_any = True
            current = nearest[zone]
            nearest[zone] = distance if current is None else min(current, distance)  # type: ignore[arg-type]
        else:
            visual_only = True
    raw_scan_metric = False
    raw_scan_nearest: dict[str, float | None] = {"left": None, "center": None, "right": None}
    raw_scan_points = 0
    if scan_summary:
        raw_scan_metric = bool(scan_summary.get("scan_metric_valid", False))
        raw_scan_points = _safe_int(scan_summary.get("scan_points_count", 0))
        raw_scan_nearest_raw = scan_summary.get("scan_nearest")
        if isinstance(raw_scan_nearest_raw, dict):
            for zone in ("left", "center", "right"):
                raw_scan_nearest[zone] = _safe_float(raw_scan_nearest_raw.get(zone))
                nearest[zone] = _merge_nearest(nearest[zone], raw_scan_nearest[zone])
    metric_any = bool(metric_any or raw_scan_metric)
    center = nearest["center"]
    front_blocked = bool(center is not None and center <= front_watch_distance_m)
    state = "CLEAR"
    direction = "forward_review"
    reason = "no_metric_obstacle_blocking_path"
    if stale or not scan_available:
        state = "INVALID_SENSOR"
        direction = "hold_or_slow_review"
        reason = "attention_stale" if stale else "scan_unavailable"
    elif obstacle_count == 0 and not raw_scan_metric:
        reason = "no_obstacle_tracks_no_scan_metric"
    elif visual_only and not metric_any:
        state = "SLOW"
        direction = "hold_or_slow_review"
        reason = "visual_obstacle_without_lidar_metric"
    elif front_blocked:
        side_required = max(required_clearance_m, side_clearance_m)
        left_ok = nearest["left"] is not None and nearest["left"] >= side_required
        right_ok = nearest["right"] is not None and nearest["right"] >= side_required
        if left_ok and not right_ok:
            state, direction, reason = "AVOID_LEFT", "left_review", "front_lidar_blocked_left_clearer"
        elif right_ok and not left_ok:
            state, direction, reason = "AVOID_RIGHT", "right_review", "front_lidar_blocked_right_clearer"
        elif left_ok and right_ok:
            if float(nearest["left"] or 0.0) >= float(nearest["right"] or 0.0):
                state, direction, reason = "AVOID_LEFT", "left_review", "front_lidar_blocked_left_clearer"
            else:
                state, direction, reason = "AVOID_RIGHT", "right_review", "front_lidar_blocked_right_clearer"
        else:
            state, direction, reason = "BLOCKED_STOP", "blocked_no_safe_path", "front_lidar_blocked_no_side_clearance"
    command = {"linear_x_mps": 0.0, "angular_z_radps": 0.0}
    if state == "CLEAR":
        command["linear_x_mps"] = 0.08
    elif state == "SLOW":
        command["linear_x_mps"] = 0.02
    elif state == "AVOID_LEFT":
        command.update({"linear_x_mps": 0.03, "angular_z_radps": 0.35})
    elif state == "AVOID_RIGHT":
        command.update({"linear_x_mps": 0.03, "angular_z_radps": -0.35})
    return {
        "stamp": time.time(),
        "source_stamp": payload.get("stamp"),
        "frame_index": payload.get("frame_index"),
        "avoidance_state": state,
        "recommended_direction": direction,
        "reason": reason,
        "required_clearance_m": required_clearance_m,
        "side_clearance_m": side_clearance_m,
        "front_watch_distance_m": front_watch_distance_m,
        "front_blocked": front_blocked,
        "metric_valid": metric_any,
        "raw_scan_metric_valid": raw_scan_metric,
        "raw_scan_points_count": raw_scan_points,
        "raw_scan_nearest": raw_scan_nearest,
        "scan_sector_points": (scan_summary or {}).get("scan_sector_points") if scan_summary else None,
        "clearance_proven": bool(payload.get("clearance_proven", False)),
        "left_nearest_obstacle_m": nearest["left"],
        "center_nearest_obstacle_m": nearest["center"],
        "right_nearest_obstacle_m": nearest["right"],
        "control_action": "NO_CONTROL_SHADOW_ONLY",
        "vehicle_command": None,
        "shadow_command": command,
        "safety_flags": {
            "scan_stale": stale,
            "vision_stale": stale,
            "scan_unavailable": not scan_available,
            "no_lidar_points": bool(not metric_any),
            "clearance_not_proven": not bool(payload.get("clearance_proven", False)),
            "no_control_output": True,
        },
    }


class AvoidanceShadowNode(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("lidar_avoidance_shadow_node")
        self.args = args
        self.latest_scan: LaserScan | None = None
        self.state_pub = self.create_publisher(String, args.state_topic, 10)
        self.shadow_cmd_pub = self.create_publisher(Twist, args.shadow_cmd_topic, 10)
        self.sub = self.create_subscription(String, args.attention_topic, self._on_attention, 10)
        self.scan_sub = self.create_subscription(LaserScan, args.scan_topic, self._on_scan, 10)
        self.get_logger().info(
            f"shadow planner listening {args.attention_topic} + {args.scan_topic}, publishing state={args.state_topic}, "
            f"shadow_cmd={args.shadow_cmd_topic}; no vehicle command output"
        )

    def _on_scan(self, msg: LaserScan) -> None:
        self.latest_scan = msg

    def _on_attention(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError as exc:
            self.get_logger().warn(f"bad attention json: {exc}")
            return
        row = decide(
            payload,
            required_clearance_m=float(self.args.required_clearance_m),
            side_clearance_m=float(self.args.side_clearance_m),
            front_watch_distance_m=float(self.args.front_watch_distance_m),
            stale_ms=int(self.args.stale_ms),
            scan_summary=scan_sector_summary(
                self.latest_scan,
                center_half_angle_deg=float(self.args.scan_center_half_angle_deg),
                side_angle_deg=float(self.args.scan_side_angle_deg),
            ),
        )
        self.state_pub.publish(String(data=json.dumps(row, ensure_ascii=False, separators=(",", ":"))))
        command = row.get("shadow_command") or {}
        twist = Twist()
        twist.linear.x = float(command.get("linear_x_mps") or 0.0)
        twist.angular.z = float(command.get("angular_z_radps") or 0.0)
        self.shadow_cmd_pub.publish(twist)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Shadow-only obstacle avoidance state node.")
    parser.add_argument("--attention-topic", default="/attention/tracked_objects_json")
    parser.add_argument("--scan-topic", default="/scan")
    parser.add_argument("--state-topic", default="/avoidance/state_json")
    parser.add_argument("--shadow-cmd-topic", default="/avoidance/cmd_vel_shadow")
    parser.add_argument("--required-clearance-m", type=float, default=MIN_REQUIRED_CLEARANCE_M)
    parser.add_argument("--side-clearance-m", type=float, default=0.45)
    parser.add_argument("--front-watch-distance-m", type=float, default=0.80)
    parser.add_argument("--scan-center-half-angle-deg", type=float, default=35.0)
    parser.add_argument("--scan-side-angle-deg", type=float, default=90.0)
    parser.add_argument("--stale-ms", type=int, default=500)
    args = parser.parse_args()
    if float(args.required_clearance_m) < MIN_REQUIRED_CLEARANCE_M:
        raise SystemExit(f"--required-clearance-m must be >= {MIN_REQUIRED_CLEARANCE_M:.2f}")
    if args.state_topic in {"/cmd_vel", "/car_cmd_vel", "/track_cmd_vel"} or args.shadow_cmd_topic in {"/cmd_vel", "/car_cmd_vel", "/track_cmd_vel"}:
        raise SystemExit("Refusing to publish shadow outputs to vehicle command topics.")
    return args


def main() -> int:
    rclpy.init()
    node = AvoidanceShadowNode(parse_args())
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
