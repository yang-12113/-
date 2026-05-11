from __future__ import annotations

import argparse
import json
import socket
import time
from datetime import datetime
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if "frame_index" not in row:
            raise ValueError(f"target_state row {line_number} missing frame_index: {path}")
        rows.append(row)
    return rows


def _edge_clipped(box: list[float] | None, width: int | None, height: int | None, margin: float = 2.0) -> bool:
    if not box or len(box) != 4 or width is None or height is None:
        return False
    x1, y1, x2, y2 = [float(v) for v in box]
    return x1 <= margin or y1 <= margin or x2 >= float(width) - margin or y2 >= float(height) - margin


def make_bridge_state(
    row: dict[str, Any],
    *,
    fps: float,
    identity_score_warn: float,
    frame_width: int | None,
    frame_height: int | None,
    sequence_started_at: str,
    publish_latency_ms: float,
) -> dict[str, Any]:
    frame_index = int(row.get("frame_index", 0))
    visibility_state = str(row.get("visibility_state") or "UNKNOWN")
    target_bbox = row.get("target_bbox_xyxy")
    predicted_bbox = row.get("predicted_bbox_xyxy")
    identity_score = row.get("identity_score")
    lost_age = int(row.get("lost_age") or 0)
    target_locked = bool(row.get("target_locked", False))

    safety_flags: list[str] = []
    if not target_locked or visibility_state == "BOUND_LOST":
        safety_flags.append("target_lost")
    if visibility_state == "BOUND_UNCERTAIN":
        safety_flags.append("target_uncertain")
    if predicted_bbox is not None and target_bbox is None:
        safety_flags.append("prediction_only")
    if identity_score is None or float(identity_score) < float(identity_score_warn):
        safety_flags.append("identity_low_confidence")
    if lost_age > 0:
        safety_flags.append("lost_age_nonzero")
    if _edge_clipped(target_bbox, frame_width, frame_height) or _edge_clipped(predicted_bbox, frame_width, frame_height):
        safety_flags.append("bbox_edge_clipped")
    if publish_latency_ms > 150.0:
        safety_flags.append("latency_high")

    return {
        "schema": "orchard_target_state_bridge_shadow_v1",
        "bridge_mode": "shadow_no_control",
        "sequence_started_at_local": sequence_started_at,
        "frame_index": frame_index,
        "timestamp_sec": frame_index / float(fps) if fps > 0 else None,
        "target_locked": target_locked,
        "target_identity_id": row.get("target_identity_id"),
        "target_track_id": row.get("target_track_id"),
        "visibility_state": visibility_state,
        "target_bbox_xyxy": target_bbox,
        "predicted_bbox_xyxy": predicted_bbox,
        "identity_score": identity_score,
        "prediction_confidence": row.get("prediction_confidence"),
        "lost_age": lost_age,
        "prediction_source": row.get("prediction_source"),
        "safety_flags": sorted(set(safety_flags)),
        "publish_latency_ms": round(float(publish_latency_ms), 3),
        "control_action": "NO_CONTROL_SHADOW_ONLY",
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Replay formal runtime target_state as a shadow bridge stream. This never emits velocity commands."
    )
    parser.add_argument("--target-state", required=True, help="Formal runtime target_state.jsonl")
    parser.add_argument("--out-jsonl", required=True, help="Shadow bridge JSONL output")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--no-sleep", action="store_true", help="Run as fast as possible instead of replaying wall-clock timing.")
    parser.add_argument("--identity-score-warn", type=float, default=0.60)
    parser.add_argument("--frame-width", type=int, default=0)
    parser.add_argument("--frame-height", type=int, default=0)
    parser.add_argument("--udp-host", default=None, help="Optional UDP host for shadow packets. Disabled by default.")
    parser.add_argument("--udp-port", type=int, default=0, help="Optional UDP port for shadow packets. Disabled by default.")
    parser.add_argument("--summary-json", default=None)
    args = parser.parse_args()

    target_state = Path(args.target_state).resolve()
    out_jsonl = Path(args.out_jsonl).resolve()
    if not target_state.exists():
        raise FileNotFoundError(f"Missing target_state JSONL: {target_state}")
    rows = read_jsonl(target_state)
    if int(args.max_frames) > 0:
        rows = rows[: int(args.max_frames)]

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    sock = None
    udp_target = None
    if args.udp_host and int(args.udp_port) > 0:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp_target = (str(args.udp_host), int(args.udp_port))

    started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    fps = float(args.fps)
    frame_width = int(args.frame_width) or None
    frame_height = int(args.frame_height) or None
    start_wall = time.perf_counter()
    out_rows: list[dict[str, Any]] = []

    for idx, row in enumerate(rows):
        if not args.no_sleep and fps > 0:
            target_elapsed = idx / fps
            sleep_for = target_elapsed - (time.perf_counter() - start_wall)
            if sleep_for > 0:
                time.sleep(sleep_for)
        scheduled_elapsed = idx / fps if fps > 0 else 0.0
        publish_latency_ms = max(0.0, (time.perf_counter() - start_wall - scheduled_elapsed) * 1000.0)
        bridge_state = make_bridge_state(
            row,
            fps=fps,
            identity_score_warn=float(args.identity_score_warn),
            frame_width=frame_width,
            frame_height=frame_height,
            sequence_started_at=started_at,
            publish_latency_ms=publish_latency_ms,
        )
        out_rows.append(bridge_state)
        if sock and udp_target:
            sock.sendto(json.dumps(bridge_state, ensure_ascii=False).encode("utf-8"), udp_target)

    if sock:
        sock.close()

    out_jsonl.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in out_rows), encoding="utf-8")
    flag_counts: dict[str, int] = {}
    for row in out_rows:
        for flag in row.get("safety_flags", []):
            flag_counts[flag] = flag_counts.get(flag, 0) + 1
    summary = {
        "ok": True,
        "mode": "shadow_no_control",
        "target_state": str(target_state),
        "out_jsonl": str(out_jsonl),
        "started_at_local": started_at,
        "fps": fps,
        "row_count": len(out_rows),
        "udp_enabled": bool(udp_target),
        "udp_target": f"{udp_target[0]}:{udp_target[1]}" if udp_target else None,
        "safety_flag_counts": flag_counts,
        "max_publish_latency_ms": max((float(row["publish_latency_ms"]) for row in out_rows), default=0.0),
        "note": "This is a bridge precheck stream only. It never sends vehicle velocity commands.",
    }
    if args.summary_json:
        Path(args.summary_json).resolve().write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
