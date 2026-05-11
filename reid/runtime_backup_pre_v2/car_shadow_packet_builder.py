from __future__ import annotations

import json
import time
import uuid
import zlib
from typing import Any


PC_VISION_SOURCE = "pc_vision_pipeline"
SHADOW_BRIDGE_MODE = "shadow_no_control"
NO_CONTROL_ACTION = "NO_CONTROL_SHADOW_ONLY"
SAFE_TOP_LEVEL_MODE = "SAFE_STOP"
SAFE_SHADOW_MODE = "SAFE_STOP_SHADOW"
TRACK_READY_SHADOW_MODE = "TRACK_READY_SHADOW"


CAR_VISIBILITY_NO_TARGET = "NO_TARGET"
CAR_VISIBILITY_VISIBLE = "VISIBLE"
CAR_VISIBILITY_UNCERTAIN = "UNCERTAIN"
CAR_VISIBILITY_LOST = "LOST"
CAR_VISIBILITY_STALE = "STALE"


def _clamp01(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return float(default)
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return float(v)


def _as_int(value: Any, default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _as_box(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        return [float(v) for v in value]
    except (TypeError, ValueError):
        return None


def _is_edge_clipped(box: list[float] | None, width: int | None, height: int | None, margin: float = 2.0) -> bool:
    if not box or width is None or height is None or width <= 0 or height <= 0:
        return False
    x1, y1, x2, y2 = box
    return x1 <= margin or y1 <= margin or x2 >= float(width) - margin or y2 >= float(height) - margin


def _bbox_norm(box: list[float] | None, width: int | None, height: int | None) -> list[float] | None:
    if not box or width is None or height is None or width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = box
    return [
        _clamp01(x1 / float(width)),
        _clamp01(y1 / float(height)),
        _clamp01(x2 / float(width)),
        _clamp01(y2 / float(height)),
    ]


def _bbox_observation(box: list[float] | None, width: int | None, height: int | None) -> dict[str, Any]:
    if not box or width is None or height is None or width <= 0 or height <= 0:
        return {
            "bbox_xyxy_norm": None,
            "cx_norm": 0.5,
            "cy_norm": 0.5,
            "width": int(width or 0),
            "height": int(height or 0),
            "distance_proxy": 0.0,
            "bbox_area_ratio": 0.0,
        }
    x1, y1, x2, y2 = box
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    area_ratio = _clamp01((bw * bh) / float(width * height))
    return {
        "bbox_xyxy_norm": _bbox_norm(box, width, height),
        "cx_norm": _clamp01(((x1 + x2) * 0.5) / float(width), 0.5),
        "cy_norm": _clamp01(((y1 + y2) * 0.5) / float(height), 0.5),
        "width": int(width),
        "height": int(height),
        "distance_proxy": float(area_ratio),
        "bbox_area_ratio": float(area_ratio),
    }


def _without_crc(packet: dict[str, Any]) -> dict[str, Any]:
    data = dict(packet)
    data.pop("payload_crc32", None)
    return data


def canonical_payload(packet: dict[str, Any]) -> bytes:
    return json.dumps(_without_crc(packet), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def compute_payload_crc32(packet: dict[str, Any]) -> int:
    return zlib.crc32(canonical_payload(packet)) & 0xFFFFFFFF


def verify_payload_crc32(packet: dict[str, Any]) -> bool:
    try:
        expected = int(packet.get("payload_crc32"))
    except (TypeError, ValueError):
        return False
    return expected == compute_payload_crc32(packet)


def _confidence_for_uncertain(identity_score: Any, prediction_confidence: Any) -> float:
    if identity_score is None or prediction_confidence is None:
        return 0.0
    return min(_clamp01(identity_score), _clamp01(prediction_confidence))


def _target_identity_name(state: dict[str, Any], active: bool) -> str:
    if not active:
        return "none"
    identity_id = state.get("target_identity_id")
    if identity_id is None:
        return "target"
    return f"target_{identity_id}"


def map_target_state_to_car_state(
    state: dict[str, Any],
    *,
    state_age_ms: float,
    frame_width: int | None,
    frame_height: int | None,
    identity_threshold: float,
    stale_ms: float,
) -> dict[str, Any]:
    visibility = str(state.get("visibility_state") or "UNBOUND")
    target_bbox = _as_box(state.get("target_bbox_xyxy"))
    predicted_bbox = _as_box(state.get("predicted_bbox_xyxy"))
    prediction_source = state.get("prediction_source")
    prediction_source_text = str(prediction_source or "").lower()
    lost_age = _as_int(state.get("lost_age"), 0)
    identity_score = state.get("identity_score")
    prediction_confidence = state.get("prediction_confidence")
    stale = float(state_age_ms) > float(stale_ms)
    prediction_only = target_bbox is None and predicted_bbox is not None
    if prediction_source_text and "prediction" in prediction_source_text and target_bbox is None:
        prediction_only = True

    safety_flags: set[str] = {"shadow_only", "no_vehicle_command"}
    car_visibility = CAR_VISIBILITY_NO_TARGET
    receiver_visibility = "INACTIVE"
    shadow_mode = SAFE_SHADOW_MODE
    active = False
    confidence = 0.0

    if visibility == "BOUND_VISIBLE":
        car_visibility = CAR_VISIBILITY_VISIBLE
        receiver_visibility = "VISIBLE"
        shadow_mode = TRACK_READY_SHADOW_MODE
        confidence = _clamp01(identity_score)
        active = True
    elif visibility == "BOUND_UNCERTAIN":
        car_visibility = CAR_VISIBILITY_UNCERTAIN
        receiver_visibility = "LOST_PREDICT" if prediction_only else "OCCLUDED"
        confidence = _confidence_for_uncertain(identity_score, prediction_confidence)
        safety_flags.update({"target_uncertain", "no_motion_shadow_only"})
        if prediction_only:
            safety_flags.add("prediction_only_not_followable")
    elif visibility == "BOUND_LOST":
        car_visibility = CAR_VISIBILITY_LOST
        receiver_visibility = "LOST_PREDICT" if predicted_bbox is not None else "INACTIVE"
        safety_flags.update({"target_lost", "no_motion_shadow_only"})
    else:
        car_visibility = CAR_VISIBILITY_NO_TARGET
        receiver_visibility = "INACTIVE"
        safety_flags.update({"target_unbound", "no_motion_shadow_only"})

    if target_bbox is None:
        safety_flags.add("no_visible_bbox")
    if _is_edge_clipped(target_bbox, frame_width, frame_height) or bool(state.get("edge_clipped", False)):
        safety_flags.add("bbox_edge_clipped")
    if identity_score is None or _clamp01(identity_score) < float(identity_threshold):
        safety_flags.add("low_identity_confidence")
    if lost_age > 0:
        safety_flags.add("lost_age_nonzero")
    if stale:
        active = False
        car_visibility = CAR_VISIBILITY_STALE
        receiver_visibility = "INACTIVE"
        shadow_mode = SAFE_SHADOW_MODE
        safety_flags.update({"stale_state", "no_motion_shadow_only"})
    if prediction_only:
        safety_flags.add("prediction_only_not_followable")
        active = False
        if receiver_visibility == "VISIBLE":
            receiver_visibility = "LOST_PREDICT"
        shadow_mode = SAFE_SHADOW_MODE

    if active and ("low_identity_confidence" in safety_flags or "bbox_edge_clipped" in safety_flags or "no_visible_bbox" in safety_flags):
        active = False
        shadow_mode = SAFE_SHADOW_MODE
        safety_flags.add("no_motion_shadow_only")

    active_box = target_bbox if target_bbox is not None else predicted_bbox
    observation = _bbox_observation(active_box, frame_width, frame_height)
    identity_name = _target_identity_name(state, active)
    frame_index = _as_int(state.get("frame_index"), -1)
    track_id = _as_int(state.get("target_track_id"), -1)

    return {
        "active": bool(active),
        "target_id": _as_int(state.get("target_identity_id"), -1),
        "identity": identity_name,
        "visibility_state": receiver_visibility,
        "car_visibility": car_visibility,
        "shadow_mode": shadow_mode,
        "mode": shadow_mode,
        "tracking_confidence": float(confidence),
        "identity_score": _clamp01(identity_score) if identity_score is not None else 0.0,
        "prediction_confidence": _clamp01(prediction_confidence) if prediction_confidence is not None else 0.0,
        "lost_age": int(lost_age),
        "prediction_source": prediction_source,
        "prediction_only": bool(prediction_only),
        "matched_this_frame": bool(active),
        "reacquired": False,
        "frame_index": int(frame_index),
        "frame_seq": int(frame_index),
        "seq": -1,
        "source": PC_VISION_SOURCE,
        "target_bbox_xyxy": target_bbox,
        "predicted_bbox_xyxy": predicted_bbox,
        "bbox_xyxy_norm": observation["bbox_xyxy_norm"],
        "cx_norm": observation["cx_norm"],
        "cy_norm": observation["cy_norm"],
        "width": observation["width"],
        "height": observation["height"],
        "distance_proxy": observation["distance_proxy"],
        "state_age_ms": round(float(state_age_ms), 3),
        "safety_flags": sorted(safety_flags),
        "auxiliary": {
            "pc_visibility_state": visibility,
            "bbox_area_ratio": observation["bbox_area_ratio"],
            "control_action": NO_CONTROL_ACTION,
            "vehicle_command": None,
        },
        "compat": {
            "track_id": track_id,
            "identity": identity_name,
            "confidence": float(confidence),
            "face_evidence_state": "none",
            "width": observation["width"],
            "height": observation["height"],
        },
    }


def _attach_crc(packet: dict[str, Any]) -> dict[str, Any]:
    out = dict(packet)
    out["payload_crc32"] = compute_payload_crc32(out)
    return out


def build_safe_packet(
    reason: str,
    *,
    session_id: str,
    seq: int,
    timestamp_ms: int | None = None,
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> dict[str, Any]:
    ts = int(timestamp_ms if timestamp_ms is not None else time.time() * 1000)
    safe_state = {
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
    }
    mapped = map_target_state_to_car_state(
        safe_state,
        state_age_ms=0.0,
        frame_width=frame_width,
        frame_height=frame_height,
        identity_threshold=1.0,
        stale_ms=1.0,
    )
    mapped["safety_flags"] = sorted(set(mapped["safety_flags"]) | {"safe_packet", str(reason)})
    mapped["dropped_or_safe_reason"] = str(reason)
    mapped["seq"] = int(seq)
    packet = {
        "schema_version": 1,
        "source": PC_VISION_SOURCE,
        "session_id": str(session_id),
        "seq": int(seq),
        "timestamp_ms": int(ts),
        "stamp_ms": int(ts),
        "frame_index": -1,
        "frame_seq": -1,
        "mode": SAFE_TOP_LEVEL_MODE,
        "bridge_mode": SHADOW_BRIDGE_MODE,
        "control_action": NO_CONTROL_ACTION,
        "vehicle_command": None,
        "target_state": mapped,
        "dropped_or_safe_reason": str(reason),
        "safety_flags": mapped["safety_flags"],
    }
    return _attach_crc(packet)


class CarShadowPacketBuilder:
    def __init__(self, session_id: str | None = None, start_seq: int = 0) -> None:
        self.session_id = str(session_id or f"pc-shadow-{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}")
        if not self.session_id:
            raise ValueError("session_id must be non-empty")
        self._next_seq = int(start_seq)

    def _consume_seq(self) -> int:
        seq = self._next_seq
        self._next_seq += 1
        return int(seq)

    def build_packet(
        self,
        state: dict[str, Any],
        *,
        state_age_ms: float,
        frame_width: int | None = None,
        frame_height: int | None = None,
        identity_threshold: float = 0.60,
        stale_ms: float = 200.0,
        timestamp_ms: int | None = None,
        safe_reason: str | None = None,
    ) -> dict[str, Any]:
        seq = self._consume_seq()
        ts = int(timestamp_ms if timestamp_ms is not None else time.time() * 1000)
        if not isinstance(state, dict):
            return build_safe_packet(
                safe_reason or "invalid_state_type",
                session_id=self.session_id,
                seq=seq,
                timestamp_ms=ts,
                frame_width=frame_width,
                frame_height=frame_height,
            )

        mapped = map_target_state_to_car_state(
            state,
            state_age_ms=float(state_age_ms),
            frame_width=frame_width,
            frame_height=frame_height,
            identity_threshold=float(identity_threshold),
            stale_ms=float(stale_ms),
        )
        mapped["seq"] = int(seq)
        mapped["frame_seq"] = _as_int(state.get("frame_index"), -1)
        mapped["source"] = PC_VISION_SOURCE
        if safe_reason:
            mapped["dropped_or_safe_reason"] = str(safe_reason)
            mapped["safety_flags"] = sorted(set(mapped["safety_flags"]) | {"safe_packet", str(safe_reason)})

        frame_index = _as_int(state.get("frame_index"), -1)
        packet = {
            "schema_version": 1,
            "source": PC_VISION_SOURCE,
            "session_id": self.session_id,
            "seq": int(seq),
            "timestamp_ms": int(ts),
            "stamp_ms": int(ts),
            "frame_index": int(frame_index),
            "frame_seq": int(frame_index),
            "mode": SAFE_TOP_LEVEL_MODE,
            "bridge_mode": SHADOW_BRIDGE_MODE,
            "control_action": NO_CONTROL_ACTION,
            "vehicle_command": None,
            "target_state": mapped,
            "visibility_state_original": str(state.get("visibility_state") or "UNBOUND"),
            "car_visibility": mapped["car_visibility"],
            "active": bool(mapped["active"]),
            "shadow_mode": mapped["shadow_mode"],
            "confidence": float(mapped["tracking_confidence"]),
            "state_age_ms": round(float(state_age_ms), 3),
            "safety_flags": mapped["safety_flags"],
            "dropped_or_safe_reason": safe_reason,
        }
        return _attach_crc(packet)

    def build_safe_packet(
        self,
        reason: str,
        *,
        timestamp_ms: int | None = None,
        frame_width: int | None = None,
        frame_height: int | None = None,
    ) -> dict[str, Any]:
        return build_safe_packet(
            reason,
            session_id=self.session_id,
            seq=self._consume_seq(),
            timestamp_ms=timestamp_ms,
            frame_width=frame_width,
            frame_height=frame_height,
        )
