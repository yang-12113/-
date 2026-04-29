#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path
from typing import Any

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


def _now_ms() -> int:
    return int(time.time() * 1000)


def _write_status(path: Path | None, status: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _validate_tracks_payload(payload: dict[str, Any]) -> tuple[bool, str]:
    if not isinstance(payload, dict):
        return False, "payload_not_object"
    if not isinstance(payload.get("tracks"), list):
        return False, "missing_tracks_list"
    if "source_width" not in payload or "source_height" not in payload:
        return False, "missing_source_dimensions"
    if payload.get("bbox_coord_mode") == "letterbox":
        if "bbox_width" not in payload or "bbox_height" not in payload:
            return False, "missing_letterbox_dimensions"
    for index, track in enumerate(payload.get("tracks") or []):
        if not isinstance(track, dict):
            return False, f"track_{index}_not_object"
        for key in ("track_id", "class_name", "confidence", "bbox"):
            if key not in track:
                return False, f"track_{index}_missing_{key}"
        bbox = track.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            return False, f"track_{index}_bad_bbox"
    return True, "ok"


class VisionTracksUdpBridge(Node):
    """Receiver-only bridge: UDP JSON -> ROS2 std_msgs/String on /vision/tracks_json.

    This node intentionally publishes no velocity, serial, motor, chassis, cmd_vel,
    track_cmd_vel, or car_cmd_vel commands. It only republishes validated track JSON.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("vision_tracks_udp_bridge")
        self.topic = str(args.topic)
        self.publisher = self.create_publisher(String, self.topic, 10)
        self.status_file = Path(args.status_file).resolve() if args.status_file else None
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((str(args.listen_host), int(args.listen_port)))
        self.sock.setblocking(False)
        self.received_count = 0
        self.published_count = 0
        self.invalid_count = 0
        self.decode_error_count = 0
        self.last_error = None
        self.last_stamp = None
        self.last_track_count = 0
        self.listen_host = str(args.listen_host)
        self.listen_port = int(args.listen_port)
        self.timer = self.create_timer(0.01, self._poll_socket)
        self._write_status("started")

    def _write_status(self, reason: str) -> None:
        _write_status(
            self.status_file,
            {
                "reason": reason,
                "updated_ms": _now_ms(),
                "topic": self.topic,
                "listen_host": self.listen_host,
                "listen_port": self.listen_port,
                "received_count": int(self.received_count),
                "published_count": int(self.published_count),
                "invalid_count": int(self.invalid_count),
                "decode_error_count": int(self.decode_error_count),
                "last_error": self.last_error,
                "last_stamp": self.last_stamp,
                "last_track_count": int(self.last_track_count),
                "safety_contract": {
                    "publishes_only": self.topic,
                    "does_not_publish": ["/cmd_vel", "/car_cmd_vel", "/track_cmd_vel"],
                    "message_type": "std_msgs/msg/String",
                },
            },
        )

    def _poll_socket(self) -> None:
        drained = 0
        while drained < 50:
            drained += 1
            try:
                data, _addr = self.sock.recvfrom(65535)
            except BlockingIOError:
                break
            self.received_count += 1
            try:
                text = data.decode("utf-8")
                payload = json.loads(text)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self.decode_error_count += 1
                self.last_error = f"decode_error:{type(exc).__name__}"
                self._write_status("decode_error")
                continue
            ok, reason = _validate_tracks_payload(payload)
            if not ok:
                self.invalid_count += 1
                self.last_error = reason
                self._write_status("invalid_payload")
                continue
            msg = String()
            msg.data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            self.publisher.publish(msg)
            self.published_count += 1
            self.last_error = None
            self.last_stamp = payload.get("stamp")
            self.last_track_count = len(payload.get("tracks") or [])
            self._write_status("published")

    def destroy_node(self) -> bool:
        self._write_status("stopped")
        self.sock.close()
        return super().destroy_node()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Receiver-only UDP to /vision/tracks_json std_msgs/String bridge.")
    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=8892)
    parser.add_argument("--topic", default="/vision/tracks_json")
    parser.add_argument("--status-file", default="/tmp/vision_tracks_json_bridge_status.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.topic in {"/cmd_vel", "/car_cmd_vel", "/track_cmd_vel"}:
        raise SystemExit("Refusing to publish to a velocity command topic.")
    rclpy.init()
    node = VisionTracksUdpBridge(args)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
