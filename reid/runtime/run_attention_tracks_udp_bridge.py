from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    return payload if isinstance(payload, dict) else None


def valid_attention_payload(payload: dict[str, Any]) -> bool:
    if not isinstance(payload.get("tracks"), list):
        return False
    if "source_width" not in payload or "source_height" not in payload:
        return False
    if payload.get("bbox_coord_mode") == "letterbox":
        return "bbox_width" in payload and "bbox_height" in payload
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Send latest /vision/tracks_json-compatible JSON to a car-side UDP-to-ROS2 publisher.")
    parser.add_argument("--input", required=True, help="Path to latest_vision_tracks.json produced by run_live_camera_target_state_pipeline.py")
    parser.add_argument("--udp-host", required=True)
    parser.add_argument("--udp-port", type=int, required=True)
    parser.add_argument("--send-hz", type=float, default=15.0)
    parser.add_argument("--max-packets", type=int, default=0, help="0 means run until interrupted")
    parser.add_argument("--out-jsonl", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if float(args.send_hz) <= 0 or float(args.send_hz) > 30:
        parser.error("--send-hz must be > 0 and <= 30")
    latest_path = Path(args.input).resolve()
    out_handle = None
    if args.out_jsonl:
        out_path = Path(args.out_jsonl).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_handle = out_path.open("w", encoding="utf-8")

    sock = None if args.dry_run else socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    target = (str(args.udp_host), int(args.udp_port))
    sleep_sec = 1.0 / float(args.send_hz)
    sent = 0
    skipped = 0
    try:
        while True:
            payload = read_json(latest_path)
            if payload is None or not valid_attention_payload(payload):
                skipped += 1
            else:
                line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                if out_handle is not None:
                    out_handle.write(line + "\n")
                    out_handle.flush()
                if sock is not None:
                    sock.sendto(line.encode("utf-8"), target)
                sent += 1
                if args.dry_run:
                    print(line)
            if int(args.max_packets) > 0 and sent >= int(args.max_packets):
                break
            time.sleep(sleep_sec)
    finally:
        if sock is not None:
            sock.close()
        if out_handle is not None:
            out_handle.close()

    print(json.dumps({"sent": sent, "skipped": skipped, "udp_target": None if args.dry_run else f"{target[0]}:{target[1]}"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
