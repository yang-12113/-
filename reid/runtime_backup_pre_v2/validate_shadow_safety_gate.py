from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

try:
    from .car_shadow_packet_builder import verify_payload_crc32
except ImportError:  # Allows direct script execution.
    from car_shadow_packet_builder import verify_payload_crc32


SHADOW_ACTION = "NO_CONTROL_SHADOW_ONLY"
SAFE_MODE = "SAFE_STOP"
VISIBLE_STATE = "VISIBLE"
TRACK_READY_MODE = "TRACK_READY_SHADOW"

UNSAFE_PC_STATES = {"UNBOUND", "BOUND_UNCERTAIN", "BOUND_LOST"}
UNSAFE_CAR_VISIBILITY = {"NO_TARGET", "UNCERTAIN", "LOST", "STALE"}
UNSAFE_FLAGS = {
    "stale_state",
    "target_lost",
    "target_uncertain",
    "prediction_only_not_followable",
    "target_unbound",
}


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not contain a JSON object")
    return data


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    packets: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"{path}:{line_no} is not a JSON object")
        packets.append(item)
    return packets


def _target_state(packet: dict[str, Any]) -> dict[str, Any]:
    target = packet.get("target_state")
    return target if isinstance(target, dict) else {}


def _flags(packet: dict[str, Any]) -> set[str]:
    target = _target_state(packet)
    values = []
    if isinstance(packet.get("safety_flags"), list):
        values.extend(packet["safety_flags"])
    if isinstance(target.get("safety_flags"), list):
        values.extend(target["safety_flags"])
    return {str(v) for v in values}


def _pc_visibility(packet: dict[str, Any]) -> str:
    if packet.get("visibility_state_original") is not None:
        return str(packet.get("visibility_state_original"))
    target = _target_state(packet)
    auxiliary = target.get("auxiliary") if isinstance(target.get("auxiliary"), dict) else {}
    return str(auxiliary.get("pc_visibility_state") or "")


def _is_prediction_only(packet: dict[str, Any]) -> bool:
    target = _target_state(packet)
    return bool(target.get("prediction_only"))


def _is_active(packet: dict[str, Any]) -> bool:
    target = _target_state(packet)
    return bool(target.get("active"))


def _is_allowed_active(packet: dict[str, Any]) -> bool:
    target = _target_state(packet)
    return (
        str(target.get("visibility_state")) == VISIBLE_STATE
        and str(target.get("car_visibility")) == VISIBLE_STATE
        and str(target.get("shadow_mode")) == TRACK_READY_MODE
    )


def _state_age_ms(packet: dict[str, Any]) -> float | None:
    target = _target_state(packet)
    value = target.get("state_age_ms")
    if value is None:
        value = packet.get("state_age_ms")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _is_unsafe_active(packet: dict[str, Any], *, stale_ms: float) -> bool:
    target = _target_state(packet)
    flags = _flags(packet)
    car_visibility = str(target.get("car_visibility") or "")
    age = _state_age_ms(packet)
    stale_by_age = age is not None and age > float(stale_ms)
    unsafe = (
        _pc_visibility(packet) in UNSAFE_PC_STATES
        or car_visibility in UNSAFE_CAR_VISIBILITY
        or _is_prediction_only(packet)
        or bool(flags & UNSAFE_FLAGS)
        or stale_by_age
    )
    return unsafe and _is_active(packet)


def _is_stale(packet: dict[str, Any], *, stale_ms: float) -> bool:
    target = _target_state(packet)
    flags = _flags(packet)
    age = _state_age_ms(packet)
    return (
        "stale_state" in flags
        or str(target.get("car_visibility") or "") == "STALE"
        or (age is not None and age > float(stale_ms))
    )


def _status_errors(status: dict[str, Any] | None) -> list[str]:
    if status is None:
        return []
    failures: list[str] = []
    for field in ("checksum_fail_count", "out_of_order_drop_count", "decode_error_count"):
        try:
            value = int(status.get(field, 0))
        except (TypeError, ValueError):
            failures.append(f"{field}_invalid")
            continue
        if value != 0:
            failures.append(f"{field}_nonzero:{value}")
    last_packet = status.get("last_packet")
    if isinstance(last_packet, dict) and not verify_payload_crc32(last_packet):
        failures.append("last_packet_crc_invalid")
    return failures


def validate_packets(
    packets: list[dict[str, Any]],
    *,
    require_packets: int = 100,
    max_stale_rate: float = 0.05,
    min_visible_active_rate: float = 0.0,
    stale_ms: float = 200.0,
    status_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    packet_count = len(packets)
    seqs = [p.get("seq") for p in packets]
    seq_monotonic = all(
        isinstance(seqs[i], int) and isinstance(seqs[i - 1], int) and seqs[i] > seqs[i - 1]
        for i in range(1, len(seqs))
    )
    if packet_count <= 1:
        seq_monotonic = packet_count == 1 and isinstance(seqs[0], int) if packet_count else False

    crc_all_ok = bool(packets) and all(verify_payload_crc32(p) for p in packets)
    vehicle_command_all_null = all(p.get("vehicle_command") is None for p in packets)
    control_action_all_shadow = all(p.get("control_action") == SHADOW_ACTION for p in packets)
    mode_all_safe_stop = all(p.get("mode") == SAFE_MODE for p in packets)

    unsafe_active_examples: list[dict[str, Any]] = []
    disallowed_active_examples: list[dict[str, Any]] = []
    stale_count = 0
    visible_active_count = 0
    for index, packet in enumerate(packets, 1):
        target = _target_state(packet)
        if _is_stale(packet, stale_ms=stale_ms):
            stale_count += 1
        if _is_active(packet):
            if _is_allowed_active(packet):
                visible_active_count += 1
            else:
                disallowed_active_examples.append(
                    {
                        "index": index,
                        "pc_visibility": _pc_visibility(packet),
                        "target_visibility": target.get("visibility_state"),
                        "car_visibility": target.get("car_visibility"),
                        "shadow_mode": target.get("shadow_mode"),
                        "flags": sorted(_flags(packet)),
                    }
                )
        if _is_unsafe_active(packet, stale_ms=stale_ms):
            unsafe_active_examples.append(
                {
                    "index": index,
                    "pc_visibility": _pc_visibility(packet),
                    "car_visibility": target.get("car_visibility"),
                    "flags": sorted(_flags(packet)),
                }
            )

    stale_rate = (stale_count / packet_count) if packet_count else 1.0
    visible_active_rate = (visible_active_count / packet_count) if packet_count else 0.0
    status_failures = _status_errors(status_payload)

    failures: list[str] = []
    if packet_count < int(require_packets):
        failures.append(f"packet_count_below_required:{packet_count}<{require_packets}")
    if not seq_monotonic:
        failures.append("seq_not_strictly_increasing")
    if not crc_all_ok:
        failures.append("crc_invalid")
    if not vehicle_command_all_null:
        failures.append("vehicle_command_not_null")
    if not control_action_all_shadow:
        failures.append("control_action_not_shadow")
    if not mode_all_safe_stop:
        failures.append("mode_not_safe_stop")
    if unsafe_active_examples:
        failures.append(f"unsafe_active_count:{len(unsafe_active_examples)}")
    if disallowed_active_examples:
        failures.append(f"disallowed_active_count:{len(disallowed_active_examples)}")
    if stale_rate > float(max_stale_rate):
        failures.append(f"stale_rate_too_high:{stale_rate:.6f}>{float(max_stale_rate):.6f}")
    if visible_active_rate < float(min_visible_active_rate):
        failures.append(
            f"visible_active_rate_too_low:{visible_active_rate:.6f}<{float(min_visible_active_rate):.6f}"
        )
    failures.extend(status_failures)

    return {
        "ok": not failures,
        "result": "PASS" if not failures else "FAIL",
        "failure_reasons": failures,
        "packet_count": packet_count,
        "require_packets": int(require_packets),
        "seq_first": seqs[0] if seqs else None,
        "seq_last": seqs[-1] if seqs else None,
        "seq_monotonic": seq_monotonic,
        "crc_all_ok": crc_all_ok,
        "vehicle_command_all_null": vehicle_command_all_null,
        "control_action_all_shadow": control_action_all_shadow,
        "mode_all_safe_stop": mode_all_safe_stop,
        "unsafe_active_count": len(unsafe_active_examples),
        "unsafe_active_examples": unsafe_active_examples[:10],
        "disallowed_active_count": len(disallowed_active_examples),
        "disallowed_active_examples": disallowed_active_examples[:10],
        "stale_count": stale_count,
        "stale_rate": stale_rate,
        "max_stale_rate": float(max_stale_rate),
        "visible_active_count": visible_active_count,
        "visible_active_rate": visible_active_rate,
        "min_visible_active_rate": float(min_visible_active_rate),
        "status_failures": status_failures,
        "interpretation": (
            "PASS only means the shadow state stream is eligible for the next bench-design review; "
            "it never authorizes motion."
        ),
    }


def validate_state_sample(state: dict[str, Any]) -> dict[str, Any]:
    target = state.get("target_state") if isinstance(state.get("target_state"), dict) else {}
    failures: list[str] = []
    if state.get("mode") != SAFE_MODE:
        failures.append("state_mode_not_safe_stop")
    if state.get("checksum_ok") is False:
        failures.append("state_checksum_not_ok")
    if bool(state.get("active")) and target.get("visibility_state") != VISIBLE_STATE:
        failures.append("state_active_without_visible_target")
    return {
        "ok": not failures,
        "result": "PASS" if not failures else "FAIL",
        "failure_reasons": failures,
        "state_active": bool(state.get("active")),
        "state_mode": state.get("mode"),
        "state_fresh": state.get("fresh"),
        "state_seq": state.get("seq"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Read-only shadow safety gate validator.")
    parser.add_argument("--jsonl", type=Path, default=None)
    parser.add_argument("--state-json", type=Path, default=None)
    parser.add_argument("--status-json", type=Path, default=None)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--require-packets", type=int, default=100)
    parser.add_argument("--max-stale-rate", type=float, default=0.05)
    parser.add_argument("--min-visible-active-rate", type=float, default=0.0)
    parser.add_argument("--stale-ms", type=float, default=200.0)
    parser.add_argument("--fail-on-vehicle-command", action="store_true", default=True)
    parser.add_argument("--fail-on-non-shadow-control-action", action="store_true", default=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.jsonl is None and args.state_json is None:
        raise SystemExit("one of --jsonl or --state-json is required")

    status_payload = _read_json(args.status_json) if args.status_json else None
    result: dict[str, Any]
    if args.jsonl is not None:
        packets = load_jsonl(args.jsonl)
        result = validate_packets(
            packets,
            require_packets=args.require_packets,
            max_stale_rate=args.max_stale_rate,
            min_visible_active_rate=args.min_visible_active_rate,
            stale_ms=args.stale_ms,
            status_payload=status_payload,
        )
    else:
        result = validate_state_sample(_read_json(args.state_json))

    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
