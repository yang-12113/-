#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import time
from typing import Iterable

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import LaserScan


def _valid_range(value: float, scan: LaserScan) -> bool:
    return math.isfinite(value) and float(scan.range_min) <= value <= float(scan.range_max)


class SafetyCmdGateNode(Node):
    """LaserScan safety gate for bench use.

    By default this node does not publish to vehicle command topics. It only
    republishes gated commands to a shadow topic. Real output requires
    --enable-output and should be used only after bench approval.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("safety_cmd_gate_node")
        self.args = args
        self.latest_scan: LaserScan | None = None
        self.latest_scan_time: float = 0.0
        self.latest_cmd: Twist | None = None
        self.latest_cmd_time = 0.0
        self.scan_sub = self.create_subscription(LaserScan, args.scan_topic, self._on_scan, 10)
        self.cmd_sub = self.create_subscription(Twist, args.input_topic, self._on_cmd, 10)
        self.pub = self.create_publisher(Twist, args.output_topic, 10)
        self.timer = self.create_timer(0.05, self._tick)
        mode = "REAL_OUTPUT_ENABLED" if args.enable_output else "SHADOW_ONLY"
        self.get_logger().warn(
            f"mode={mode}, output_mode={args.output_mode}, input={args.input_topic}, output={args.output_topic}"
        )

    def _on_scan(self, msg: LaserScan) -> None:
        self.latest_scan = msg
        self.latest_scan_time = time.time()

    def _on_cmd(self, msg: Twist) -> None:
        self.latest_cmd = msg
        self.latest_cmd_time = time.time()

    def _front_ranges(self, scan: LaserScan) -> Iterable[float]:
        half = math.radians(float(self.args.front_half_angle_deg))
        if scan.angle_increment == 0.0:
            return []
        values = []
        # The installed LSLiDAR publishes 0..2*pi. Normalize each beam to
        # [-pi, pi] so the front window crosses the 0/2*pi boundary correctly.
        for i, raw in enumerate(scan.ranges):
            value = float(raw)
            if not _valid_range(value, scan):
                continue
            angle = float(scan.angle_min) + i * float(scan.angle_increment)
            normalized = math.atan2(math.sin(angle), math.cos(angle))
            if -half <= normalized <= half:
                values.append(value)
        return values

    def _unsafe_front(self) -> bool:
        scan = self.latest_scan
        if scan is None:
            return True
        if (time.time() - self.latest_scan_time) * 1000.0 > 500.0:
            return True
        values = list(self._front_ranges(scan))
        if not values:
            return True
        return min(values) <= float(self.args.stop_distance_m)

    def _safe_twist(self, cmd: Twist | None) -> Twist:
        out = Twist()
        if cmd is None:
            return self._format_output(0.0, 0.0)
        linear_x = max(-float(self.args.max_linear_mps), min(float(self.args.max_linear_mps), float(cmd.linear.x)))
        angular_z = max(-float(self.args.max_angular_radps), min(float(self.args.max_angular_radps), float(cmd.angular.z)))
        if self._unsafe_front() and linear_x > 0.0:
            linear_x = 0.0
        return self._format_output(linear_x, angular_z)

    def _format_output(self, linear_x_mps: float, angular_z_radps: float) -> Twist:
        out = Twist()
        if self.args.output_mode == "twist_mps":
            out.linear.x = float(linear_x_mps)
            out.angular.z = float(angular_z_radps)
            return out

        # The installed racecar_driver expects PWM semantics despite using
        # geometry_msgs/Twist: linear.x is motor PWM, angular.z is steering
        # angle in degrees. Keep that conversion isolated in the safety gate.
        neutral_speed = float(self.args.neutral_speed_pwm)
        if linear_x_mps <= 0.0:
            out.linear.x = neutral_speed
        elif linear_x_mps < float(self.args.slow_linear_mps_threshold):
            out.linear.x = float(self.args.slow_speed_pwm)
        else:
            out.linear.x = float(self.args.forward_speed_pwm)

        if float(self.args.max_angular_radps) <= 0.0:
            steer_ratio = 0.0
        else:
            steer_ratio = max(-1.0, min(1.0, angular_z_radps / float(self.args.max_angular_radps)))
        steer = float(self.args.neutral_steering_deg) + steer_ratio * float(self.args.max_steering_delta_deg)
        steer = max(float(self.args.min_steering_deg), min(float(self.args.max_steering_deg), steer))
        out.angular.z = steer
        return out

    def _tick(self) -> None:
        stale = (time.time() - self.latest_cmd_time) * 1000.0 > float(self.args.cmd_stale_ms)
        cmd = None if stale else self.latest_cmd
        out = self._safe_twist(cmd)
        if self.args.enable_output:
            self.pub.publish(out)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LaserScan safety gate for shadow/bench command validation.")
    parser.add_argument("--input-topic", default="/avoidance/cmd_vel_shadow")
    parser.add_argument("--scan-topic", default="/scan")
    parser.add_argument("--output-topic", default="/avoidance/cmd_vel_gate_shadow")
    parser.add_argument("--enable-output", action="store_true", help="Required before publishing to real vehicle command topics.")
    parser.add_argument("--stop-distance-m", type=float, default=0.60)
    parser.add_argument("--front-half-angle-deg", type=float, default=55.0)
    parser.add_argument("--cmd-stale-ms", type=float, default=300.0)
    parser.add_argument("--max-linear-mps", type=float, default=0.10)
    parser.add_argument("--max-angular-radps", type=float, default=0.35)
    parser.add_argument("--output-mode", choices=["twist_mps", "racecar_pwm"], default="twist_mps")
    parser.add_argument("--neutral-speed-pwm", type=float, default=1500.0)
    parser.add_argument("--slow-speed-pwm", type=float, default=1512.0)
    parser.add_argument("--forward-speed-pwm", type=float, default=1514.0)
    parser.add_argument("--slow-linear-mps-threshold", type=float, default=0.06)
    parser.add_argument("--neutral-steering-deg", type=float, default=90.0)
    parser.add_argument("--max-steering-delta-deg", type=float, default=30.0)
    parser.add_argument("--min-steering-deg", type=float, default=45.0)
    parser.add_argument("--max-steering-deg", type=float, default=135.0)
    args = parser.parse_args()
    if args.output_topic in {"/cmd_vel", "/car_cmd_vel", "/track_cmd_vel"} and not args.enable_output:
        raise SystemExit("Refusing real vehicle command topic without --enable-output.")
    if float(args.stop_distance_m) < 0.20:
        raise SystemExit("--stop-distance-m must be >= 0.20")
    return args


def main() -> int:
    rclpy.init()
    node = SafetyCmdGateNode(parse_args())
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
