from __future__ import annotations

import json
import math

from schemas import TrackRecord


TRACKING_MODE = "motion_buffered_iou"
"""Current short-term tracker mode.

This is a lightweight motion-buffered IoU transition tracker. It is not
ByteTrack, BoT-SORT, or StrongSORT. ReID identity continuity is handled above
this layer by the runtime identity registry.
"""

TRACKING_MODE_MOTION_BUFFERED_IOU = "motion_buffered_iou"
TRACKING_MODE_BYTETRACK = "bytetrack"


def available_tracking_modes() -> dict[str, dict[str, object]]:
    return {
        TRACKING_MODE_MOTION_BUFFERED_IOU: {
            "implemented": True,
            "description": "Current lightweight motion-buffered IoU transition tracker.",
        },
        TRACKING_MODE_BYTETRACK: {
            "implemented": False,
            "description": "Reserved adapter slot for Ultralytics ByteTrack -> TrackRecord conversion.",
        },
    }


def build_tracks(frames, *, tracker_mode: str = TRACKING_MODE):
    """Build short-term tracks for runtime association.

    The runtime consumes TrackRecord objects. Keeping this dispatcher stable lets
    ByteTrack replace only the short-term tracking layer without changing ReID,
    target_state, or vehicle handoff semantics.
    """
    if tracker_mode == TRACKING_MODE_MOTION_BUFFERED_IOU:
        return build_tracks_naive_iou(frames)
    if tracker_mode == TRACKING_MODE_BYTETRACK:
        raise NotImplementedError(
            "ByteTrack adapter is not wired yet. Implement Ultralytics ByteTrack -> "
            "schemas.TrackRecord conversion behind track_adapter.build_tracks(...), "
            "then keep ReID/runtime unchanged."
        )
    raise ValueError(f"Unsupported tracker_mode={tracker_mode!r}. Available: {sorted(available_tracking_modes())}")


def load_detection_json(path: str):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def bbox_area(box) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def intersection_area(a, b) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(a, b):
    inter = intersection_area(a, b)
    area_a = bbox_area(a)
    area_b = bbox_area(b)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def overlap_over_smaller(a, b) -> float:
    inter = intersection_area(a, b)
    smaller = min(bbox_area(a), bbox_area(b))
    return inter / smaller if smaller > 0.0 else 0.0


def _is_person_detection(det: dict[str, object]) -> bool:
    return det.get("class_name") == "person" or det.get("class_id") == 0


def audit_detection_frame_quality(
    frame: dict[str, object],
    *,
    containment_overlap_thresh: float = 0.90,
    score_gap_thresh: float = 0.18,
    iou_risk_thresh: float = 0.25,
    overlap_risk_thresh: float = 0.55,
) -> dict[str, object]:
    detections = list(frame.get("detections", []) or [])
    person_items = [
        (det_index, det)
        for det_index, det in enumerate(detections)
        if isinstance(det, dict) and _is_person_detection(det) and "bbox_xyxy" in det
    ]
    frame_index = int(frame.get("frame_index", -1))
    pair_events = []
    suppress_indexes: set[int] = set()

    for left_pos, (left_index, left_det) in enumerate(person_items):
        for right_index, right_det in person_items[left_pos + 1 :]:
            left_box = left_det["bbox_xyxy"]
            right_box = right_det["bbox_xyxy"]
            pair_iou = float(iou(left_box, right_box))
            pair_overlap = float(overlap_over_smaller(left_box, right_box))
            left_score = float(left_det.get("score", 0.0))
            right_score = float(right_det.get("score", 0.0))
            score_gap = abs(left_score - right_score)
            event = {
                "frame_index": frame_index,
                "left_det_index": int(left_index),
                "right_det_index": int(right_index),
                "left_score": left_score,
                "right_score": right_score,
                "pair_iou": pair_iou,
                "overlap_over_smaller": pair_overlap,
                "score_gap": float(score_gap),
            }

            if pair_overlap >= containment_overlap_thresh and score_gap >= score_gap_thresh:
                if left_score < right_score:
                    suppressed_index = left_index
                    kept_index = right_index
                    suppressed_score = left_score
                    kept_score = right_score
                else:
                    suppressed_index = right_index
                    kept_index = left_index
                    suppressed_score = right_score
                    kept_score = left_score
                suppress_indexes.add(int(suppressed_index))
                event.update(
                    {
                        "event_type": "DETECTION_CONTAINMENT_DUPLICATE_SUPPRESSED",
                        "suppressed_det_index": int(suppressed_index),
                        "kept_det_index": int(kept_index),
                        "suppressed_score": float(suppressed_score),
                        "kept_score": float(kept_score),
                        "reason": "containment-like duplicate with lower score",
                    }
                )
                pair_events.append(event)
            elif pair_iou >= iou_risk_thresh or pair_overlap >= overlap_risk_thresh:
                event.update(
                    {
                        "event_type": "DETECTION_OVERLAP_RISK",
                        "reason": "high same-frame person overlap; not suppressed by conservative policy",
                    }
                )
                pair_events.append(event)

    return {
        "frame_index": frame_index,
        "raw_detection_count": len(detections),
        "raw_person_detection_count": len(person_items),
        "suppressed_det_indexes": sorted(suppress_indexes),
        "pair_events": pair_events,
        "risky_pair_count": sum(1 for item in pair_events if item.get("event_type") == "DETECTION_OVERLAP_RISK"),
        "suppressed_pair_count": sum(
            1 for item in pair_events if item.get("event_type") == "DETECTION_CONTAINMENT_DUPLICATE_SUPPRESSED"
        ),
    }


def sanitize_detection_frames(
    frames: list[dict[str, object]],
    *,
    enabled: bool = True,
    containment_overlap_thresh: float = 0.90,
    score_gap_thresh: float = 0.18,
    iou_risk_thresh: float = 0.25,
    overlap_risk_thresh: float = 0.55,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    sanitized_frames: list[dict[str, object]] = []
    events: list[dict[str, object]] = []
    raw_detection_count = 0
    raw_person_detection_count = 0
    sanitized_detection_count = 0
    sanitized_person_detection_count = 0
    suppressed_detection_count = 0
    risky_pair_count = 0
    suppressed_pair_count = 0

    for frame in frames:
        detections = list(frame.get("detections", []) or [])
        raw_detection_count += len(detections)
        raw_person_detection_count += sum(1 for det in detections if isinstance(det, dict) and _is_person_detection(det))

        audit = audit_detection_frame_quality(
            frame,
            containment_overlap_thresh=containment_overlap_thresh,
            score_gap_thresh=score_gap_thresh,
            iou_risk_thresh=iou_risk_thresh,
            overlap_risk_thresh=overlap_risk_thresh,
        )
        frame_events = list(audit["pair_events"])
        risky_pair_count += int(audit["risky_pair_count"])
        suppressed_pair_count += int(audit["suppressed_pair_count"])
        events.extend(frame_events)

        suppress_indexes = set(audit["suppressed_det_indexes"]) if enabled else set()
        new_frame = dict(frame)
        new_frame["detections"] = [
            dict(det) if isinstance(det, dict) else det
            for det_index, det in enumerate(detections)
            if det_index not in suppress_indexes
        ]
        sanitized_frames.append(new_frame)

        sanitized_detection_count += len(new_frame["detections"])
        sanitized_person_detection_count += sum(
            1 for det in new_frame["detections"] if isinstance(det, dict) and _is_person_detection(det)
        )
        suppressed_detection_count += len(suppress_indexes)

    summary = {
        "enabled": bool(enabled),
        "raw_detection_count": int(raw_detection_count),
        "raw_person_detection_count": int(raw_person_detection_count),
        "sanitized_detection_count": int(sanitized_detection_count),
        "sanitized_person_detection_count": int(sanitized_person_detection_count),
        "suppressed_detection_count": int(suppressed_detection_count),
        "risky_pair_count": int(risky_pair_count),
        "suppressed_pair_count": int(suppressed_pair_count),
        "containment_overlap_thresh": float(containment_overlap_thresh),
        "score_gap_thresh": float(score_gap_thresh),
        "iou_risk_thresh": float(iou_risk_thresh),
        "overlap_risk_thresh": float(overlap_risk_thresh),
    }
    return sanitized_frames, events, summary


def bbox_center(box):
    return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)


def bbox_size(box):
    return (max(0.0, box[2] - box[0]), max(0.0, box[3] - box[1]))


def predict_bbox(state: dict[str, object], frame_index: int):
    prev_box = state["bbox_xyxy"]
    dt = max(1, int(frame_index - state["last_frame_index"]))
    cx, cy = bbox_center(prev_box)
    w, h = bbox_size(prev_box)
    pred_cx = cx + float(state["velocity_x"]) * dt
    pred_cy = cy + float(state["velocity_y"]) * dt
    return [pred_cx - w * 0.5, pred_cy - h * 0.5, pred_cx + w * 0.5, pred_cy + h * 0.5]


def association_score(det_box, track_state: dict[str, object], frame_index: int):
    pred_box = predict_bbox(track_state, frame_index)
    det_center = bbox_center(det_box)
    pred_center = bbox_center(pred_box)
    dist = math.hypot(det_center[0] - pred_center[0], det_center[1] - pred_center[1])

    pred_w, pred_h = bbox_size(pred_box)
    det_w, det_h = bbox_size(det_box)
    scale = max(1.0, max(pred_w, pred_h, det_w, det_h))
    center_score = max(0.0, 1.0 - dist / (scale * 1.8))
    iou_score = iou(det_box, pred_box)

    width_ratio = min(pred_w, det_w) / max(pred_w, det_w) if pred_w > 0 and det_w > 0 else 0.0
    height_ratio = min(pred_h, det_h) / max(pred_h, det_h) if pred_h > 0 and det_h > 0 else 0.0
    shape_score = width_ratio * height_ratio

    age = max(0, int(track_state["missed_frames"]))
    age_penalty = max(0.55, 1.0 - age * 0.08)
    return age_penalty * (0.55 * iou_score + 0.30 * center_score + 0.15 * shape_score)


def build_tracks_naive_iou(frames, iou_thresh=0.5):
    del iou_thresh

    tracks = []
    next_id = 1
    active_tracks: dict[int, dict[str, object]] = {}
    max_track_age = 12
    min_match_score = 0.22

    for fr in frames:
        frame_index = fr["frame_index"]
        detections = [d for d in fr.get("detections", []) if d.get("class_name") == "person"]
        detection_boxes = [d["bbox_xyxy"] for d in detections]

        candidate_pairs = []
        for det_index, det_box in enumerate(detection_boxes):
            for track_id, state in active_tracks.items():
                score = association_score(det_box, state, frame_index)
                if score >= min_match_score:
                    candidate_pairs.append((score, det_index, track_id))

        candidate_pairs.sort(reverse=True)
        matched_detection_ids = set()
        matched_track_ids = set()
        assignments: dict[int, int] = {}

        for score, det_index, track_id in candidate_pairs:
            if det_index in matched_detection_ids or track_id in matched_track_ids:
                continue
            assignments[det_index] = track_id
            matched_detection_ids.add(det_index)
            matched_track_ids.add(track_id)

        still_active: dict[int, dict[str, object]] = {}
        for track_id, state in active_tracks.items():
            if track_id in matched_track_ids:
                continue
            state["missed_frames"] = int(state["missed_frames"]) + 1
            if state["missed_frames"] <= max_track_age:
                still_active[track_id] = state

        for det_index, det in enumerate(detections):
            det_box = det["bbox_xyxy"]
            track_id = assignments.get(det_index)
            if track_id is None:
                track_id = next_id
                next_id += 1
                prev_center = bbox_center(det_box)
                velocity_x = 0.0
                velocity_y = 0.0
            else:
                previous = active_tracks[track_id]
                prev_center = bbox_center(previous["bbox_xyxy"])
                new_center = bbox_center(det_box)
                dt = max(1, int(frame_index - previous["last_frame_index"]))
                velocity_x = (new_center[0] - prev_center[0]) / dt
                velocity_y = (new_center[1] - prev_center[1]) / dt

            state = {
                "track_id": track_id,
                "bbox_xyxy": det_box,
                "score": det["score"],
                "last_frame_index": frame_index,
                "missed_frames": 0,
                "velocity_x": velocity_x,
                "velocity_y": velocity_y,
            }
            still_active[track_id] = state

            tracks.append(
                TrackRecord(
                    frame_index=frame_index,
                    track_id=track_id,
                    bbox_xyxy=det_box,
                    score=det["score"],
                    source_det_index=det_index,
                )
            )

        active_tracks = still_active

    return tracks
