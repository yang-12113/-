from __future__ import annotations

import argparse
import json
import socket
import time
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from .car_shadow_packet_builder import (
        CarShadowPacketBuilder,
        verify_payload_crc32,
    )
except ImportError:  # Allows direct script execution.
    from car_shadow_packet_builder import (
        CarShadowPacketBuilder,
        verify_payload_crc32,
    )


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_latest_state(path: Path) -> tuple[dict[str, Any] | None, float | None, str | None]:
    try:
        state = _read_json(path)
        if not isinstance(state, dict):
            return None, None, "invalid_json_root"
        return state, path.stat().st_mtime, None
    except FileNotFoundError:
        return None, None, "missing_latest_target_state"
    except json.JSONDecodeError:
        return None, None, "json_parse_error"
    except OSError as exc:
        return None, None, f"read_error:{type(exc).__name__}"


def _edge_clipped(box: list[float] | None, width: int | None, height: int | None, margin: float = 2.0) -> bool:
    if not box or len(box) != 4 or width is None or height is None:
        return False
    x1, y1, x2, y2 = [float(v) for v in box]
    return x1 <= margin or y1 <= margin or x2 >= float(width) - margin or y2 >= float(height) - margin


def _bbox_observation(box: list[float] | None, width: int | None, height: int | None) -> dict[str, Any]:
    if not box or len(box) != 4 or not width or not height:
        return {
            "bbox_center_x_norm": None,
            "bbox_center_y_norm": None,
            "bbox_area_ratio": None,
            "bbox_width_ratio": None,
            "bbox_height_ratio": None,
        }
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    return {
        "bbox_center_x_norm": round(((x1 + x2) * 0.5) / float(width), 6),
        "bbox_center_y_norm": round(((y1 + y2) * 0.5) / float(height), 6),
        "bbox_area_ratio": round((bw * bh) / float(width * height), 6),
        "bbox_width_ratio": round(bw / float(width), 6),
        "bbox_height_ratio": round(bh / float(height), 6),
    }


def make_shadow_packet(
    state: dict[str, Any],
    *,
    source_path: Path,
    source_mtime: float,
    bridge_started_at: str,
    sequence: int,
    previous_frame_index: int | None,
    identity_score_warn: float,
    stale_ms: float,
    latency_warn_ms: float,
    frame_width: int | None,
    frame_height: int | None,
    safe_reason: str | None = None,
) -> dict[str, Any]:
    now = time.time()
    state_age_ms = max(0.0, (now - float(source_mtime)) * 1000.0)
    frame_index = state.get("frame_index")
    visibility_state = str(state.get("visibility_state") or "UNKNOWN")
    target_locked = bool(state.get("target_locked", False))
    target_bbox = state.get("target_bbox_xyxy")
    predicted_bbox = state.get("predicted_bbox_xyxy")
    identity_score = state.get("identity_score")
    prediction_confidence = state.get("prediction_confidence")
    lost_age = int(state.get("lost_age") or 0)
    latency = state.get("latency") if isinstance(state.get("latency"), dict) else {}
    pipeline_latency_ms = None
    if latency.get("capture_to_output_sec") is not None:
        pipeline_latency_ms = float(latency.get("capture_to_output_sec")) * 1000.0
    fps_instant = latency.get("fps_instant")

    safety_flags: list[str] = ["shadow_only", "no_vehicle_command"]
    if not target_locked or visibility_state == "BOUND_LOST":
        safety_flags.append("target_lost")
    if visibility_state == "BOUND_UNCERTAIN":
        safety_flags.append("target_uncertain")
    if visibility_state == "UNBOUND":
        safety_flags.append("target_unbound")
    if predicted_bbox is not None and target_bbox is None:
        safety_flags.append("prediction_only")
    if identity_score is None or float(identity_score) < float(identity_score_warn):
        safety_flags.append("identity_low_confidence")
    if lost_age > 0:
        safety_flags.append("lost_age_nonzero")
    if state_age_ms > float(stale_ms):
        safety_flags.append("stale_state")
    if pipeline_latency_ms is not None and pipeline_latency_ms > float(latency_warn_ms):
        safety_flags.append("latency_high")
    if _edge_clipped(target_bbox, frame_width, frame_height) or _edge_clipped(predicted_bbox, frame_width, frame_height):
        safety_flags.append("bbox_edge_clipped")
    if safe_reason:
        safety_flags.extend(["safe_packet", str(safe_reason)])

    active_box = target_bbox if target_bbox is not None else predicted_bbox
    observation = _bbox_observation(active_box, frame_width, frame_height)
    if observation["bbox_center_x_norm"] is None:
        safety_flags.append("no_bbox_for_follow")

    return {
        "schema": "orchard_target_state_bridge_shadow_v2",
        "bridge_mode": "shadow_no_control",
        "bridge_started_at_local": bridge_started_at,
        "published_at_local": datetime.now().isoformat(sep=" ", timespec="milliseconds"),
        "sequence": int(sequence),
        "source": str(source_path),
        "source_frame_changed": previous_frame_index is None or frame_index != previous_frame_index,
        "source_state_age_ms": round(float(state_age_ms), 3),
        "source_updated_at_local": state.get("updated_at_local"),
        "frame_index": frame_index,
        "target_locked": target_locked,
        "target_identity_id": state.get("target_identity_id"),
        "target_track_id": state.get("target_track_id"),
        "visibility_state": visibility_state,
        "target_bbox_xyxy": target_bbox,
        "predicted_bbox_xyxy": predicted_bbox,
        "identity_score": identity_score,
        "prediction_confidence": prediction_confidence,
        "lost_age": lost_age,
        "prediction_source": state.get("prediction_source"),
        "pipeline_latency_ms": round(float(pipeline_latency_ms), 3) if pipeline_latency_ms is not None else None,
        "fps_instant": fps_instant,
        "observation": observation,
        "safety_flags": sorted(set(safety_flags)),
        "control_action": "NO_CONTROL_SHADOW_ONLY",
        "vehicle_command": None,
        "dropped_or_safe_reason": safe_reason,
    }


def _safe_legacy_state(reason: str) -> dict[str, Any]:
    return {
        "frame_index": -1,
        "target_locked": False,
        "target_identity_id": None,
        "target_track_id": None,
        "target_bbox_xyxy": None,
        "predicted_bbox_xyxy": None,
        "identity_score": None,
        "prediction_confidence": None,
        "visibility_state": "UNBOUND",
        "lost_age": 0,
        "prediction_source": None,
        "updated_at_local": None,
        "dropped_or_safe_reason": reason,
    }


def _packet_log_view(packet: dict[str, Any], *, car_compat: bool) -> dict[str, Any]:
    if not car_compat:
        return packet
    target_state = packet.get("target_state") if isinstance(packet.get("target_state"), dict) else {}
    return {
        "schema_version": packet.get("schema_version"),
        "source": packet.get("source"),
        "session_id": packet.get("session_id"),
        "seq": packet.get("seq"),
        "frame_index": packet.get("frame_index"),
        "frame_seq": packet.get("frame_seq"),
        "visibility_state_original": packet.get("visibility_state_original"),
        "target_state_visibility_state": target_state.get("visibility_state"),
        "car_visibility": target_state.get("car_visibility"),
        "active": target_state.get("active"),
        "mode": packet.get("mode"),
        "shadow_mode": target_state.get("shadow_mode"),
        "confidence": target_state.get("tracking_confidence"),
        "state_age_ms": packet.get("state_age_ms"),
        "payload_crc32": packet.get("payload_crc32"),
        "crc_ok": verify_payload_crc32(packet),
        "safety_flags": packet.get("safety_flags"),
        "dropped_or_safe_reason": packet.get("dropped_or_safe_reason") or target_state.get("dropped_or_safe_reason"),
        "control_action": packet.get("control_action"),
        "vehicle_command": packet.get("vehicle_command"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Live shadow bridge for latest_target_state.json. Emits state packets only; never emits vehicle commands."
    )
    parser.add_argument("--latest-target-state", default=None)
    parser.add_argument("--input", dest="input_path", default=None, help="Alias for --latest-target-state.")
    parser.add_argument("--out-jsonl", default=None)
    parser.add_argument("--jsonl-out", dest="jsonl_out", default=None, help="Alias for --out-jsonl.")
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--poll-sec", type=float, default=None)
    parser.add_argument("--send-hz", type=float, default=12.0)
    parser.add_argument("--max-packets", type=int, default=0)
    parser.add_argument("--identity-score-warn", type=float, default=0.60)
    parser.add_argument("--stale-ms", type=float, default=200.0)
    parser.add_argument("--latency-warn-ms", type=float, default=180.0)
    parser.add_argument("--frame-width", type=int, default=0)
    parser.add_argument("--frame-height", type=int, default=0)
    parser.add_argument("--udp-host", default=None)
    parser.add_argument("--udp-port", type=int, default=0)
    parser.add_argument("--enable-udp", action="store_true", help="Explicitly allow UDP state packets.")
    parser.add_argument("--no-udp", action="store_true", help="Force-disable UDP even when host/port are provided.")
    parser.add_argument("--dry-run", action="store_true", help="Write/print packets only; never send UDP.")
    parser.add_argument("--car-compat", action="store_true", help="Emit packets compatible with car pc_status_bridge.py.")
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--start-seq", type=int, default=0)
    parser.add_argument("--print", action="store_true", help="Print each shadow packet as it is published.")
    args = parser.parse_args()

    latest_arg = args.input_path or args.latest_target_state
    out_arg = args.jsonl_out or args.out_jsonl
    if not latest_arg:
        parser.error("one of --latest-target-state or --input is required")
    if not out_arg:
        parser.error("one of --out-jsonl or --jsonl-out is required")
    if float(args.send_hz) <= 0.0 or float(args.send_hz) > 15.0:
        parser.error("--send-hz must be > 0 and <= 15 for shadow bridge safety")

    sleep_sec = float(args.poll_sec) if args.poll_sec is not None else 1.0 / float(args.send_hz)
    latest_path = Path(latest_arg).resolve()
    out_jsonl = Path(out_arg).resolve()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary_json).resolve() if args.summary_json else None
    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)

    udp_configured = bool(args.udp_host and int(args.udp_port) > 0)
    udp_enabled = bool(udp_configured and args.enable_udp and not args.no_udp and not args.dry_run)
    udp_target = (str(args.udp_host), int(args.udp_port)) if udp_enabled else None
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if udp_target else None

    bridge_started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    frame_width = int(args.frame_width) or None
    frame_height = int(args.frame_height) or None
    builder = CarShadowPacketBuilder(session_id=args.session_id, start_seq=int(args.start_seq))
    sequence = 0
    previous_frame_index: int | None = None
    flag_counts: dict[str, int] = {}
    safe_reason_counts: dict[str, int] = {}
    crc_failure_count = 0
    last_packet: dict[str, Any] | None = None
    start_perf = time.perf_counter()

    try:
        with out_jsonl.open("w", encoding="utf-8") as handle:
            while True:
                state, source_mtime, read_reason = _read_latest_state(latest_path)
                if read_reason is not None:
                    safe_reason_counts[read_reason] = safe_reason_counts.get(read_reason, 0) + 1
                if args.car_compat:
                    if read_reason is not None or state is None or source_mtime is None:
                        packet = builder.build_safe_packet(read_reason or "invalid_state", frame_width=frame_width, frame_height=frame_height)
                    else:
                        state_age_ms = max(0.0, (time.time() - float(source_mtime)) * 1000.0)
                        packet = builder.build_packet(
                            state,
                            state_age_ms=state_age_ms,
                            frame_width=frame_width,
                            frame_height=frame_height,
                            identity_threshold=float(args.identity_score_warn),
                            stale_ms=float(args.stale_ms),
                        )
                    if not verify_payload_crc32(packet):
                        crc_failure_count += 1
                else:
                    legacy_state = state if state is not None else _safe_legacy_state(read_reason or "invalid_state")
                    legacy_mtime = float(source_mtime) if source_mtime is not None else time.time() - (float(args.stale_ms) + 1.0) / 1000.0
                    packet = make_shadow_packet(
                        legacy_state,
                        source_path=latest_path,
                        source_mtime=legacy_mtime,
                        bridge_started_at=bridge_started_at,
                        sequence=sequence,
                        previous_frame_index=previous_frame_index,
                        identity_score_warn=float(args.identity_score_warn),
                        stale_ms=float(args.stale_ms),
                        latency_warn_ms=float(args.latency_warn_ms),
                        frame_width=frame_width,
                        frame_height=frame_height,
                        safe_reason=read_reason,
                    )

                handle.write(json.dumps(packet, ensure_ascii=False, separators=(",", ":")) + "\n")
                handle.flush()
                if sock and udp_target:
                    sock.sendto(json.dumps(packet, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), udp_target)
                if args.print or args.dry_run:
                    print(json.dumps(_packet_log_view(packet, car_compat=bool(args.car_compat)), ensure_ascii=False))
                for flag in packet.get("safety_flags", []):
                    flag_counts[str(flag)] = flag_counts.get(str(flag), 0) + 1
                last_packet = packet
                previous_frame_index = packet.get("frame_index")
                sequence += 1
                if int(args.max_packets) > 0 and sequence >= int(args.max_packets):
                    break
                time.sleep(max(0.0, sleep_sec))
    finally:
        if sock is not None:
            sock.close()

    elapsed_sec = time.perf_counter() - start_perf
    summary = {
        "ok": crc_failure_count == 0,
        "mode": "shadow_no_control",
        "car_compat": bool(args.car_compat),
        "session_id": builder.session_id if args.car_compat else None,
        "latest_target_state": str(latest_path),
        "out_jsonl": str(out_jsonl),
        "summary_json": str(summary_path) if summary_path else None,
        "udp_configured": bool(udp_configured),
        "udp_enabled": bool(udp_target),
        "udp_target": f"{udp_target[0]}:{udp_target[1]}" if udp_target else None,
        "dry_run": bool(args.dry_run),
        "no_udp": bool(args.no_udp),
        "enable_udp": bool(args.enable_udp),
        "packets": int(sequence),
        "elapsed_sec": float(elapsed_sec),
        "publish_hz": float(sequence / elapsed_sec) if elapsed_sec > 0 else None,
        "send_hz_requested": float(args.send_hz),
        "safety_flag_counts": flag_counts,
        "safe_reason_counts": safe_reason_counts,
        "crc_failure_count": int(crc_failure_count),
        "last_packet": last_packet,
        "last_packet_log_view": _packet_log_view(last_packet, car_compat=bool(args.car_compat)) if last_packet else None,
        "control_action": "NO_CONTROL_SHADOW_ONLY",
        "vehicle_command": None,
        "note": "Shadow bridge only. This script emits state packets and never emits vehicle commands.",
    }
    if summary_path is not None:
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if crc_failure_count == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

