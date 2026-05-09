#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from typing import Any

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return out if math.isfinite(out) else float(default)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _bbox_width(payload: dict[str, Any]) -> float:
    mode = str(payload.get("bbox_coord_mode", "")).lower()
    if mode == "letterbox":
        return max(1.0, _safe_float(payload.get("bbox_width"), 640.0))
    return max(
        1.0,
        _safe_float(payload.get("image_width"), _safe_float(payload.get("source_width"), _safe_float(payload.get("bbox_width"), 640.0))),
    )


def _valid_range(value: float, scan: LaserScan) -> bool:
    return math.isfinite(value) and float(scan.range_min) <= value <= float(scan.range_max)


def _weighted_distance(ranges: list[float]) -> float | None:
    if not ranges:
        return None
    # Conservative but less noisy than pure min: lower quartile when available.
    sorted_ranges = sorted(ranges)
    idx = min(len(sorted_ranges) - 1, max(0, int(round((len(sorted_ranges) - 1) * 0.25))))
    return float(sorted_ranges[idx])


class LidarTrackDistanceNode(Node):
    """ROS2 shadow node: /vision/tracks_json + /scan -> /attention/tracked_objects_json.

    This node publishes only std_msgs/String attention JSON. It does not publish
    velocity or vehicle commands.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("lidar_track_distance_node")
        self.args = args
        self.latest_scan: LaserScan | None = None
        self.scan_sub = self.create_subscription(LaserScan, args.scan_topic, self._on_scan, 10)
        self.tracks_sub = self.create_subscription(String, args.tracks_topic, self._on_tracks, 10)
        self.publisher = self.create_publisher(String, args.out_topic, 10)
        self.get_logger().info(
            f"listening tracks={args.tracks_topic} scan={args.scan_topic}, publishing {args.out_topic}, "
            f"camera_hfov_deg={args.camera_hfov_deg}, yaw_offset_deg={args.camera_yaw_offset_deg}"
        )

    def _on_scan(self, msg: LaserScan) -> None:
        self.latest_scan = msg

    def _angle_window_for_bbox(self, payload: dict[str, Any], track: dict[str, Any]) -> tuple[float, float]:
        bbox = track.get("bbox", track.get("bbox_xyxy"))
        if not isinstance(bbox, list) or len(bbox) != 4:
            return 0.0, 0.0
        width_px = _bbox_width(payload)
        x1, _y1, x2, _y2 = [_safe_float(v) for v in bbox]
        cx = (x1 + x2) * 0.5
        bw = max(1.0, abs(x2 - x1))
        hfov = math.radians(float(self.args.camera_hfov_deg))
        yaw_offset = math.radians(float(self.args.camera_yaw_offset_deg))
        center_norm = (cx / width_px) - 0.5
        # Positive image x is right. LaserScan convention commonly uses positive
        # angles to the left, so use a negative sign and allow yaw offset tuning.
        center_angle = -center_norm * hfov + yaw_offset
        half_window = max(math.radians(float(self.args.min_angle_window_deg)), (bw / width_px) * hfov * 0.5)
        return center_angle - half_window, center_angle + half_window

    def _ranges_for_window(self, scan: LaserScan, left_angle: float, right_angle: float) -> list[float]:
        lo = min(left_angle, right_angle)
        hi = max(left_angle, right_angle)
        scan_lo = float(scan.angle_min)
        scan_hi = float(scan.angle_max)
        lo = max(lo, scan_lo)
        hi = min(hi, scan_hi)
        if hi < lo or float(scan.angle_increment) == 0.0:
            return []
        start = max(0, int(math.floor((lo - scan_lo) / float(scan.angle_increment))))
        end = min(len(scan.ranges) - 1, int(math.ceil((hi - scan_lo) / float(scan.angle_increment))))
        values = []
        for idx in range(start, end + 1):
            value = float(scan.ranges[idx])
            if _valid_range(value, scan):
                values.append(value)
        return values

    def _enrich_track(self, payload: dict[str, Any], track: dict[str, Any], scan: LaserScan | None) -> dict[str, Any]:
        out = dict(track)
        out.setdefault("bbox", track.get("bbox_xyxy"))
        out["status"] = "no_scan"
        out["distance_m"] = None
        out["min_distance_m"] = None
        out["nearest_distance_m"] = None
        out["weighted_distance_m"] = None
        out["median_camera_z_m"] = None
        out["lidar_points_count"] = 0
        if scan is None:
            return out
        left_angle, right_angle = self._angle_window_for_bbox(payload, track)
        ranges = self._ranges_for_window(scan, left_angle, right_angle)
        out["angle_window_rad"] = [float(left_angle), float(right_angle)]
        out["lidar_points_count"] = int(len(ranges))
        if not ranges:
            out["status"] = "no_lidar_points"
            return out
        nearest = float(min(ranges))
        weighted = _weighted_distance(ranges)
        median = float(statistics.median(ranges))
        out["status"] = "ok"
        out["distance_m"] = nearest
        out["min_distance_m"] = nearest
        out["nearest_distance_m"] = nearest
        out["weighted_distance_m"] = weighted
        out["median_camera_z_m"] = median
        return out

    def _on_tracks(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError as exc:
            self.get_logger().warn(f"bad tracks json: {exc}")
            return
        if not isinstance(payload, dict):
            return
        tracks = payload.get("tracks")
        if not isinstance(tracks, list):
            return
        scan = self.latest_scan
        enriched_tracks = [self._enrich_track(payload, track, scan) for track in tracks if isinstance(track, dict)]
        out = {
            "stamp": time.time(),
            "source_stamp": payload.get("stamp"),
            "frame_index": payload.get("frame_index"),
            "source_width": payload.get("source_width"),
            "source_height": payload.get("source_height"),
            "bbox_width": payload.get("bbox_width"),
            "bbox_height": payload.get("bbox_height"),
            "bbox_coord_mode": payload.get("bbox_coord_mode"),
            "tracks": enriched_tracks,
            "tracked_objects": enriched_tracks,
            "scan_available": scan is not None,
            "track_count": len(enriched_tracks),
            "safety_contract": {
                "publishes_only": self.args.out_topic,
                "does_not_publish": ["/cmd_vel", "/car_cmd_vel", "/track_cmd_vel"],
                "control_action": "NO_CONTROL_SHADOW_ONLY",
            },
        }
        text = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
        self.publisher.publish(String(data=text))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Shadow lidar distance enricher for /vision/tracks_json.")
    parser.add_argument("--tracks-topic", default="/vision/tracks_json")
    parser.add_argument("--scan-topic", default="/scan")
    parser.add_argument("--out-topic", default="/attention/tracked_objects_json")
    parser.add_argument("--camera-hfov-deg", type=float, default=69.0)
    parser.add_argument("--camera-yaw-offset-deg", type=float, default=0.0)
    parser.add_argument("--min-angle-window-deg", type=float, default=2.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.out_topic in {"/cmd_vel", "/car_cmd_vel", "/track_cmd_vel"}:
        raise SystemExit("Refusing to publish to a velocity command topic.")
    rclpy.init()
    node = LidarTrackDistanceNode(args)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
