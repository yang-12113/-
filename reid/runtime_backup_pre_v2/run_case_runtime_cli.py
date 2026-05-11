from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from calibration import load_calibration_payload, recommended_values, validate_calibration_for_case
from identity_manager import IdentityManager
from identity_registry import IdentityRegistry
from reid_backend import OSNetCheckpointBackend, cosine_scores
from schemas import IdentityTrackRecord, TargetState, TrackRecord
from track_adapter import TRACKING_MODE, available_tracking_modes, build_tracks, iou as detection_iou
from track_adapter import load_detection_json, overlap_over_smaller, sanitize_detection_frames
from trigger_policy import TriggerPolicy
from utils import crop_xyxy, read_frame

RUNTIME_DIR = Path(__file__).resolve().parent
DEFAULT_RUNTIME_CONFIG = RUNTIME_DIR / "runtime_checkpoint_config.json"


def script_versions() -> dict:
    project_root = RUNTIME_DIR.parent.parent
    git_commit = None
    git_error = None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0:
            git_commit = proc.stdout.strip()
        else:
            git_error = proc.stderr.strip() or proc.stdout.strip() or f"git exited {proc.returncode}"
    except Exception as exc:
        git_error = repr(exc)

    files = [
        RUNTIME_DIR / "run_case_runtime_cli.py",
        RUNTIME_DIR / "run_case_offline.py",
        RUNTIME_DIR / "reid_backend.py",
        RUNTIME_DIR / "track_adapter.py",
        RUNTIME_DIR / "identity_manager.py",
        RUNTIME_DIR / "identity_registry.py",
    ]
    return {
        "git_commit": git_commit,
        "git_unavailable_reason": git_error,
        "files": {
            path.name: {
                "path": str(path),
                "mtime_local": datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S") if path.exists() else None,
                "size_bytes": path.stat().st_size if path.exists() else None,
            }
            for path in files
        },
    }


def read_json(path: Path):
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except Exception:
            pass
    raise RuntimeError(f"Failed to parse JSON with supported encodings: {path}")


def box_center(bbox_xyxy):
    return ((float(bbox_xyxy[0]) + float(bbox_xyxy[2])) * 0.5, (float(bbox_xyxy[1]) + float(bbox_xyxy[3])) * 0.5)


def box_size(bbox_xyxy):
    return (max(0.0, float(bbox_xyxy[2]) - float(bbox_xyxy[0])), max(0.0, float(bbox_xyxy[3]) - float(bbox_xyxy[1])))


def box_area(bbox_xyxy):
    width, height = box_size(bbox_xyxy)
    return width * height


def intersection_area(a, b) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def horizontally_edge_clipped(bbox_xyxy, frame_width: int | None, *, edge_margin_ratio: float = 0.025) -> bool:
    if bbox_xyxy is None or frame_width is None or frame_width <= 0:
        return False
    x1, _y1, x2, _y2 = [float(v) for v in bbox_xyxy]
    margin = max(4.0, float(frame_width) * float(edge_margin_ratio))
    return x1 <= margin or x2 >= float(frame_width) - margin


def median_target_size(target_history, frame_width: int | None = None):
    widths = []
    heights = []
    window = target_history[-60:] if frame_width is not None else target_history[-20:]
    for bbox in window:
        if horizontally_edge_clipped(bbox, frame_width):
            continue
        width, height = box_size(bbox)
        if width > 1.0 and height > 1.0:
            widths.append(width)
            heights.append(height)
    if not widths and frame_width is not None:
        # Last resort only: keep old behavior if the target has never had a
        # clean in-frame body box. Do not let edge-clipped boxes dominate when
        # a clean historical size exists.
        for bbox in target_history[-20:]:
            width, height = box_size(bbox)
            if width > 1.0 and height > 1.0:
                widths.append(width)
                heights.append(height)
    if not widths:
        return None
    return float(np.median(widths)), float(np.median(heights))


def color_histogram(crop_bgr):
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist.astype(np.float32)


def histogram_similarity(a, b) -> float:
    return float(cv2.compareHist(a, b, cv2.HISTCMP_CORREL))


def bbox_iou(a, b) -> float:
    inter = intersection_area(a, b)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def max_overlap_ratio(track, tracks) -> float:
    box = track.bbox_xyxy
    area = box_area(box)
    best = 0.0
    for other in tracks:
        if int(other.track_id) == int(track.track_id):
            continue
        other_area = box_area(other.bbox_xyxy)
        denom = max(1.0, min(area, other_area))
        best = max(best, intersection_area(box, other.bbox_xyxy) / denom)
    return float(best)


def spatial_score_against_reference(bbox_xyxy, reference_bbox_xyxy):
    if reference_bbox_xyxy is None:
        return 0.5
    cx, cy = box_center(bbox_xyxy)
    rcx, rcy = box_center(reference_bbox_xyxy)
    width, height = box_size(bbox_xyxy)
    ref_width, ref_height = box_size(reference_bbox_xyxy)
    scale = max(1.0, width, height, ref_width, ref_height)
    center_score = clamp01(1.0 - (((cx - rcx) ** 2 + (cy - rcy) ** 2) ** 0.5) / (scale * 1.25))
    width_ratio = min(width, ref_width) / max(width, ref_width) if width > 0.0 and ref_width > 0.0 else 0.0
    height_ratio = min(height, ref_height) / max(height, ref_height) if height > 0.0 and ref_height > 0.0 else 0.0
    size_score = clamp01(min(width_ratio, height_ratio))
    return clamp01(0.52 * center_score + 0.28 * size_score + 0.20 * bbox_iou(bbox_xyxy, reference_bbox_xyxy))


def target_bbox_quality(track, tracks, target_history, reference_bbox_xyxy, frame_width: int | None = None):
    bbox = list(track.bbox_xyxy)
    width, height = box_size(bbox)
    max_overlap = max_overlap_ratio(track, tracks)
    median_size = median_target_size(target_history, frame_width=frame_width)
    reference_edge_clipped = horizontally_edge_clipped(reference_bbox_xyxy, frame_width)
    reasons = []

    if median_size is None:
        if reference_bbox_xyxy is None:
            width_ratio = 1.0
            height_ratio = 1.0
        else:
            ref_width, ref_height = box_size(reference_bbox_xyxy)
            width_ratio = width / max(1.0, ref_width)
            height_ratio = height / max(1.0, ref_height)
            if reference_edge_clipped and width_ratio > 1.0:
                # A horizontally clipped target history underestimates normal
                # body width. Do not treat a later full-body crop as merged
                # solely because it is wider than the edge-clipped reference.
                width_ratio = 1.0
    else:
        median_width, median_height = median_size
        width_ratio = width / max(1.0, median_width)
        height_ratio = height / max(1.0, median_height)

    width_spike = max(0.0, (width_ratio - 1.08) / 0.60)
    height_spike = max(0.0, (height_ratio - 1.06) / 0.60)
    overlap_penalty = max(0.0, (max_overlap - 0.22) / 0.70)
    det_penalty = max(0.0, (0.70 - float(track.score)) / 0.70)

    quality = clamp01(1.0 - 0.34 * width_spike - 0.18 * height_spike - 0.26 * overlap_penalty - 0.10 * det_penalty)
    if width_ratio > 1.32:
        reasons.append("width_spike")
    if height_ratio > 1.22:
        reasons.append("height_spike")
    if max_overlap > 0.34:
        reasons.append("track_overlap")
    if quality < 0.64:
        reasons.append("low_quality_score")

    return {
        "quality_score": float(quality),
        "width_ratio_to_target": float(width_ratio),
        "height_ratio_to_target": float(height_ratio),
        "max_overlap_ratio": float(max_overlap),
        "merged_suspicious": bool(reasons),
        "quality_reasons": reasons,
        "reference_edge_clipped": bool(reference_edge_clipped),
    }


def make_bbox_from_center(cx: float, cy: float, width: float, height: float) -> list[float]:
    half_w = max(1.0, float(width) * 0.5)
    half_h = max(1.0, float(height) * 0.5)
    return [float(cx) - half_w, float(cy) - half_h, float(cx) + half_w, float(cy) + half_h]


def fit_bbox_to_frame(bbox_xyxy, frame_width: int, frame_height: int) -> list[float]:
    x1, y1, x2, y2 = [float(value) for value in bbox_xyxy]
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    width = max(2.0, min(float(frame_width - 1), x2 - x1))
    height = max(2.0, min(float(frame_height - 1), y2 - y1))
    cx, cy = box_center([x1, y1, x2, y2])
    min_cx = width * 0.5
    max_cx = max(min_cx, float(frame_width - 1) - width * 0.5)
    min_cy = height * 0.5
    max_cy = max(min_cy, float(frame_height - 1) - height * 0.5)
    cx = max(min_cx, min(max_cx, cx))
    cy = max(min_cy, min(max_cy, cy))
    return make_bbox_from_center(cx, cy, width, height)


class TargetMotionPredictor:
    """Runtime-level target motion predictor for temporary occlusion / disappearance.

    It adds a predicted bbox while the real target bbox is unavailable. Runtime
    association may use only trusted predictions as a spatial reference.
    Render-only hints are kept separate so a wrong occlusion hint cannot drag
    the next frame's target candidate scoring toward the wrong person.
    """

    def __init__(self, *, history_size: int = 12, velocity_decay: float = 0.96):
        self.history_size = int(history_size)
        self.velocity_decay = float(velocity_decay)
        self.visible_history: list[dict[str, object]] = []
        self.predicted_bbox_xyxy: list[float] | None = None
        self.association_reference_bbox_xyxy: list[float] | None = None
        self.prediction_start_frame: int | None = None
        self.stable_size: tuple[float, float] | None = None
        self.candidate_hypotheses: dict[int, dict[str, object]] = {}
        self._events: list[dict[str, object]] = []

    def association_reference_bbox(self, fallback_bbox_xyxy: list[float] | None) -> list[float] | None:
        return self.association_reference_bbox_xyxy if self.association_reference_bbox_xyxy is not None else fallback_bbox_xyxy

    def pop_events(self) -> list[dict[str, object]]:
        events = list(self._events)
        self._events = []
        return events

    def _median_size(self) -> tuple[float, float] | None:
        stable_items = [
            item
            for item in self.visible_history[-self.history_size :]
            if item.get("bbox") and item.get("reliable", True) and not item.get("edge_clipped", False)
        ]
        if stable_items:
            items = stable_items
        elif self.stable_size is not None:
            return self.stable_size
        else:
            items = [item for item in self.visible_history[-self.history_size :] if item.get("bbox")]
        sizes = [box_size(item["bbox"]) for item in items]
        sizes = [(w, h) for w, h in sizes if w > 2.0 and h > 2.0]
        if not sizes:
            return self.stable_size
        return float(np.median([w for w, _ in sizes])), float(np.median([h for _, h in sizes]))

    def _robust_center_velocity(self) -> tuple[float, float]:
        reliable = [item for item in self.visible_history[-self.history_size :] if item.get("reliable", True)]
        samples = reliable if len(reliable) >= 3 else self.visible_history[-self.history_size :]
        if len(samples) < 2:
            return 0.0, 0.0
        velocities = []
        for prev, cur in zip(samples, samples[1:]):
            dt = max(1, int(cur["frame_index"]) - int(prev["frame_index"]))
            prev_center = box_center(prev["bbox"])
            cur_center = box_center(cur["bbox"])
            velocities.append(((cur_center[0] - prev_center[0]) / dt, (cur_center[1] - prev_center[1]) / dt))
        if not velocities:
            return 0.0, 0.0
        return float(np.median([vx for vx, _ in velocities])), float(np.median([vy for _, vy in velocities]))

    def _motion_prediction(self, frame_index: int, frame_width: int, frame_height: int) -> list[float] | None:
        if not self.visible_history:
            return None
        last = self.visible_history[-1]
        last_bbox = list(last["bbox"])
        width, height = self._median_size() or box_size(last_bbox)
        vx, vy = self._robust_center_velocity()
        dt = max(1, int(frame_index) - int(last["frame_index"]))
        decay_sum = sum(self.velocity_decay ** i for i in range(dt))
        cx, cy = box_center(last_bbox)
        return fit_bbox_to_frame(make_bbox_from_center(cx + vx * decay_sum, cy + vy * decay_sum, width, height), frame_width, frame_height)

    @staticmethod
    def _candidate_appearance_margin(track_id: int, appearance: float, candidate_context: dict[int, dict[str, object]]) -> float | None:
        alternatives = []
        for other_track_id, ctx in candidate_context.items():
            if int(other_track_id) == int(track_id):
                continue
            quality = float(ctx.get("quality_score", 1.0) or 0.0)
            reasons = set(ctx.get("quality_reasons", []) or [])
            if quality < 0.50 or "invalid_bbox_size" in reasons or "low_quality_score" in reasons:
                continue
            alternatives.append(float(ctx.get("appearance_score", 0.0) or 0.0))
        if not alternatives:
            return None
        return float(appearance) - max(alternatives)

    def _occlusion_hint_prediction(
        self,
        frame_index: int,
        motion_bbox: list[float],
        candidate_context: dict[int, dict[str, object]],
        frame_width: int,
        frame_height: int,
    ) -> dict[str, object] | None:
        if not candidate_context or not self.visible_history:
            return None
        width, height = self._median_size() or box_size(self.visible_history[-1]["bbox"])
        mvx, _ = self._robust_center_velocity()
        last_visible_cx, _ = box_center(self.visible_history[-1]["bbox"])
        m_cx, m_cy = box_center(motion_bbox)
        prediction_age = 0
        if self.prediction_start_frame is not None:
            prediction_age = max(0, int(frame_index) - int(self.prediction_start_frame) + 1)
        seen_track_ids: set[int] = set()
        ranked = []
        for ctx in candidate_context.values():
            bbox = ctx.get("bbox_xyxy")
            if not isinstance(bbox, list) or len(bbox) != 4:
                continue
            track_id = int(ctx.get("track_id", -1))
            seen_track_ids.add(track_id)
            spatial = float(ctx.get("spatial_score", 0.0) or 0.0)
            appearance = float(ctx.get("appearance_score", 0.0) or 0.0)
            effective = float(ctx.get("effective_score", 0.0) or 0.0)
            quality = float(ctx.get("quality_score", 1.0) or 1.0)
            reasons = set(ctx.get("quality_reasons", []) or [])
            merged = bool(ctx.get("merged_suspicious", False))
            reference_edge_clipped = bool(ctx.get("reference_edge_clipped", False))
            c_cx, c_cy = box_center(bbox)
            c_w, _ = box_size(bbox)
            previous = self.candidate_hypotheses.get(track_id)
            if previous is not None:
                prev_center = previous.get("center")
                prev_frame = int(previous.get("last_frame", frame_index - 1))
                if isinstance(prev_center, tuple) and frame_index > prev_frame:
                    dt = max(1, int(frame_index) - prev_frame)
                    hyp_vx = (c_cx - float(prev_center[0])) / dt
                    hyp_vy = (c_cy - float(prev_center[1])) / dt
                else:
                    hyp_vx, hyp_vy = 0.0, 0.0
                streak = int(previous.get("streak", 0)) + 1
            else:
                hyp_vx, hyp_vy = 0.0, 0.0
                streak = 1
            clean_for_appearance = (
                "width_spike" not in reasons
                and "height_spike" not in reasons
                and "low_quality_score" not in reasons
                and quality >= 0.78
            )
            long_prediction = prediction_age >= 20
            appearance_margin = self._candidate_appearance_margin(track_id, appearance, candidate_context)
            margin_ok = appearance_margin is None or appearance_margin >= 0.08
            appearance_led = (
                long_prediction
                and clean_for_appearance
                and appearance >= 0.76
                and margin_ok
                and effective >= 0.68
                and spatial >= 0.25
                and streak >= 2
                and not merged
            )
            if long_prediction and not appearance_led:
                reject_reason = []
                if appearance < 0.76:
                    reject_reason.append("appearance_below_long_occlusion_hint_thresh")
                if not margin_ok:
                    reject_reason.append("appearance_margin_too_small")
                if not clean_for_appearance:
                    reject_reason.append("quality_not_clean")
                if merged:
                    reject_reason.append("merged_suspicious")
                if streak < 2:
                    reject_reason.append("candidate_not_consecutive")
                if effective < 0.68:
                    reject_reason.append("effective_score_low")
                if reject_reason:
                    self._events.append(
                        {
                            "frame_index": int(frame_index),
                            "event_type": "TARGET_PREDICTION_HINT_REJECTED_LOW_APPEARANCE",
                            "track_id": int(track_id),
                            "appearance_score": float(appearance),
                            "appearance_margin": None if appearance_margin is None else float(appearance_margin),
                            "spatial_score": float(spatial),
                            "effective_score": float(effective),
                            "quality_score": float(quality),
                            "reason": ",".join(reject_reason),
                        }
                    )
                continue
            if reference_edge_clipped:
                if spatial < 0.22 or appearance < 0.58 or effective < 0.52:
                    continue
            elif not appearance_led and (spatial < 0.58 or appearance < 0.54 or effective < 0.56):
                continue
            velocity_consistency = clamp01(1.0 - abs(hyp_vx - mvx) / max(8.0, width * 0.12))
            # During overlap, use the side of the suspicious/merged candidate
            # indicated by the last confirmed target-to-candidate geometry.
            # This is more stable than raw velocity when the last few target
            # boxes were already partially merged.
            relative_dx = c_cx - last_visible_cx
            side_deadband = max(8.0, 0.12 * c_w)
            if relative_dx < -side_deadband:
                hint_cx = c_cx - 0.22 * c_w
            elif relative_dx > side_deadband:
                hint_cx = c_cx + 0.22 * c_w
            elif mvx < -0.5:
                hint_cx = c_cx - 0.22 * c_w
            elif mvx > 0.5:
                hint_cx = c_cx + 0.22 * c_w
            else:
                hint_cx = c_cx
            hint_cy = c_cy
            distance = ((hint_cx - m_cx) ** 2 + (hint_cy - m_cy) ** 2) ** 0.5
            scale = max(1.0, width, height, c_w)
            distance_score = clamp01(1.0 - distance / (scale * 1.35))
            continuity_score = clamp01(streak / 4.0)
            if appearance_led:
                score = (
                    0.46 * appearance
                    + 0.22 * effective
                    + 0.14 * quality
                    + 0.08 * continuity_score
                    + 0.06 * distance_score
                    + 0.04 * velocity_consistency
                )
            else:
                score = 0.38 * spatial + 0.25 * appearance + 0.16 * effective + 0.11 * distance_score + 0.06 * velocity_consistency + 0.04 * continuity_score
            ranked.append((score, ctx, hint_cx, hint_cy, bool(appearance_led), appearance_margin, streak))
            self.candidate_hypotheses[track_id] = {
                "last_frame": int(frame_index),
                "center": (float(c_cx), float(c_cy)),
                "velocity": (float(hyp_vx), float(hyp_vy)),
                "streak": int(streak),
                "score": float(score),
                "appearance_led": bool(appearance_led),
            }
        self.candidate_hypotheses = {
            track_id: item
            for track_id, item in self.candidate_hypotheses.items()
            if track_id in seen_track_ids or int(frame_index) - int(item.get("last_frame", frame_index)) <= 6
        }
        if not ranked:
            return None
        score, ctx, hint_cx, hint_cy, appearance_led, appearance_margin, streak = max(ranked, key=lambda item: item[0])
        if appearance_led:
            blended_cx = 0.65 * hint_cx + 0.35 * m_cx
            blended_cy = 0.65 * hint_cy + 0.35 * m_cy
        else:
            blended_cx = 0.45 * hint_cx + 0.55 * m_cx
            blended_cy = 0.45 * hint_cy + 0.55 * m_cy
        bbox = fit_bbox_to_frame(make_bbox_from_center(blended_cx, blended_cy, width, height), frame_width, frame_height)
        source = "motion+appearance_hypothesis" if appearance_led else "motion+occlusion_hint"
        return {
            "bbox_xyxy": bbox,
            "source": f"{source}(track={int(ctx.get('track_id', -1))})",
            "score": float(score),
            "track_id": int(ctx.get("track_id", -1)),
            "appearance_score": float(ctx.get("appearance_score", 0.0) or 0.0),
            "appearance_margin": None if appearance_margin is None else float(appearance_margin),
            "quality_score": float(ctx.get("quality_score", 0.0) or 0.0),
            "trust_level": "association_reference" if appearance_led else "render_only",
            "allow_reference_update": bool(appearance_led),
            "streak": int(streak),
        }

    def update(
        self,
        *,
        frame_index: int,
        state: TargetState,
        candidate_context: dict[int, dict[str, object]],
        frame_width: int,
        frame_height: int,
    ) -> TargetState:
        if state.visibility_state == "BOUND_VISIBLE" and state.target_bbox_xyxy is not None:
            ctx = candidate_context.get(int(state.target_track_id), {}) if state.target_track_id is not None else {}
            reasons = set(ctx.get("quality_reasons", []) or [])
            edge_clipped = horizontally_edge_clipped(state.target_bbox_xyxy, frame_width)
            reliable = (
                not bool(ctx.get("merged_suspicious", False))
                and float(ctx.get("quality_score", 1.0) or 1.0) >= 0.64
                and "track_overlap" not in reasons
                and "width_spike" not in reasons
                and "height_spike" not in reasons
                and not edge_clipped
            )
            width, height = box_size(state.target_bbox_xyxy)
            if reliable and width > 2.0 and height > 2.0:
                if self.stable_size is None:
                    self.stable_size = (float(width), float(height))
                else:
                    prev_w, prev_h = self.stable_size
                    self.stable_size = (
                        0.86 * float(prev_w) + 0.14 * float(width),
                        0.86 * float(prev_h) + 0.14 * float(height),
                    )
            self.visible_history.append(
                {
                    "frame_index": int(frame_index),
                    "bbox": list(state.target_bbox_xyxy),
                    "reliable": bool(reliable),
                    "edge_clipped": bool(edge_clipped),
                }
            )
            self.visible_history = self.visible_history[-self.history_size :]
            self.predicted_bbox_xyxy = None
            self.association_reference_bbox_xyxy = None
            self.prediction_start_frame = None
            self.candidate_hypotheses = {}
            state.predicted_bbox_xyxy = None
            state.prediction_source = None
            state.prediction_age = 0
            state.prediction_confidence = None
            return state

        motion_bbox = self._motion_prediction(frame_index, frame_width, frame_height)
        if motion_bbox is None:
            return state
        hint = self._occlusion_hint_prediction(
            frame_index,
            motion_bbox,
            candidate_context,
            frame_width,
            frame_height,
        )
        if self.prediction_start_frame is None:
            self.prediction_start_frame = int(frame_index)
        hint_bbox = list(hint["bbox_xyxy"]) if hint is not None else None
        hint_source = str(hint["source"]) if hint is not None else None
        hint_score = float(hint["score"]) if hint is not None else None
        allow_reference_update = bool(hint.get("allow_reference_update", False)) if hint is not None else False
        self.predicted_bbox_xyxy = hint_bbox if hint_bbox is not None else motion_bbox
        self.association_reference_bbox_xyxy = self.predicted_bbox_xyxy if allow_reference_update else motion_bbox
        if hint is not None and not allow_reference_update:
            self._events.append(
                {
                    "frame_index": int(frame_index),
                    "event_type": "TARGET_ASSOC_REFERENCE_NOT_UPDATED_UNTRUSTED_HINT",
                    "track_id": int(hint.get("track_id", -1)),
                    "prediction_source": hint_source,
                    "appearance_score": float(hint.get("appearance_score", 0.0) or 0.0),
                    "appearance_margin": hint.get("appearance_margin"),
                    "quality_score": float(hint.get("quality_score", 0.0) or 0.0),
                    "trust_level": str(hint.get("trust_level", "render_only")),
                    "reason": "render-only occlusion hint cannot become next-frame association reference",
                }
            )
        state.predicted_bbox_xyxy = [float(v) for v in self.predicted_bbox_xyxy]
        state.prediction_source = hint_source or "motion_history"
        state.prediction_age = int(frame_index) - int(self.prediction_start_frame) + 1
        age_decay = max(0.15, 1.0 - 0.025 * max(0, int(state.prediction_age) - 1))
        base_conf = min(float(state.identity_score or 0.0), 0.70)
        if allow_reference_update:
            raw_conf = max(base_conf, hint_score or 0.0)
        elif hint_score is not None:
            raw_conf = min(float(hint_score), 0.72)
        else:
            raw_conf = base_conf * 0.80
        state.prediction_confidence = float(clamp01(raw_conf * age_decay))
        return state


def build_generic_track_quality_map(
    cur_tracks,
    frame_bgr=None,
    *,
    containment_overlap_thresh: float = 0.90,
    score_gap_thresh: float = 0.18,
    iou_risk_thresh: float = 0.25,
    overlap_risk_thresh: float = 0.55,
):
    frame_height = int(frame_bgr.shape[0]) if frame_bgr is not None else None
    frame_width = int(frame_bgr.shape[1]) if frame_bgr is not None else None
    quality_map: dict[int, dict[str, object]] = {}
    log_rows: list[dict[str, object]] = []

    for track in cur_tracks:
        track_id = int(track.track_id)
        bbox = list(track.bbox_xyxy)
        width, height = box_size(bbox)
        reasons: list[str] = []
        max_pair_iou = 0.0
        max_overlap_small = 0.0
        contained_lower_score_duplicate_like = False

        if width <= 1.0 or height <= 1.0:
            reasons.append("invalid_bbox_size")
        if frame_width is not None and frame_height is not None:
            if bbox[0] < -1.0 or bbox[1] < -1.0 or bbox[2] > frame_width + 1.0 or bbox[3] > frame_height + 1.0:
                reasons.append("bbox_out_of_frame_bounds")

        for other in cur_tracks:
            if int(other.track_id) == track_id:
                continue
            pair_iou = detection_iou(bbox, other.bbox_xyxy)
            pair_overlap = overlap_over_smaller(bbox, other.bbox_xyxy)
            max_pair_iou = max(max_pair_iou, float(pair_iou))
            max_overlap_small = max(max_overlap_small, float(pair_overlap))
            if (
                pair_overlap >= containment_overlap_thresh
                and float(other.score) >= float(track.score) + score_gap_thresh
            ):
                contained_lower_score_duplicate_like = True

        high_overlap_risk = max_pair_iou >= iou_risk_thresh or max_overlap_small >= overlap_risk_thresh
        low_det_score = float(track.score) < 0.25
        if contained_lower_score_duplicate_like:
            reasons.append("contained_lower_score_duplicate_like")
        if high_overlap_risk:
            reasons.append("same_frame_overlap_risk")
        if low_det_score:
            reasons.append("low_detection_score")

        quality_score = 1.0
        if "invalid_bbox_size" in reasons or "bbox_out_of_frame_bounds" in reasons:
            quality_score -= 0.50
        if contained_lower_score_duplicate_like:
            quality_score -= 0.60
        elif high_overlap_risk:
            quality_score -= 0.24
        if low_det_score:
            quality_score -= 0.12
        quality_score = clamp01(quality_score)
        merged_suspicious = bool(
            "invalid_bbox_size" in reasons
            or "bbox_out_of_frame_bounds" in reasons
            or contained_lower_score_duplicate_like
            or (high_overlap_risk and float(track.score) < 0.45)
        )

        payload = {
            "quality_scope": "generic_track",
            "track_id": track_id,
            "bbox_xyxy": bbox,
            "det_score": float(track.score),
            "quality_score": float(quality_score),
            "merged_suspicious": bool(merged_suspicious),
            "quality_reasons": reasons,
            "max_pair_iou": float(max_pair_iou),
            "max_overlap_over_smaller": float(max_overlap_small),
            "contained_lower_score_duplicate_like": bool(contained_lower_score_duplicate_like),
        }
        quality_map[track_id] = payload
        log_rows.append(payload)

    return quality_map, log_rows


def build_target_candidate_context(
    cur_tracks,
    feature_map,
    anchor_feature,
    target_history,
    reference_bbox_xyxy,
    frame_width: int | None = None,
):
    context = {}
    for track in cur_tracks:
        track_id = int(track.track_id)
        if track_id not in feature_map:
            continue
        appearance = float(np.dot(anchor_feature, feature_map[track_id]))
        spatial = spatial_score_against_reference(track.bbox_xyxy, reference_bbox_xyxy)
        quality = target_bbox_quality(track, cur_tracks, target_history, reference_bbox_xyxy, frame_width=frame_width)
        if reference_bbox_xyxy is None:
            effective = appearance
        else:
            effective = 0.68 * appearance + 0.24 * spatial + 0.08 * float(quality["quality_score"])
        context[track_id] = {
            "quality_scope": "target_candidate",
            "track_id": track_id,
            "appearance_score": float(appearance),
            "spatial_score": float(spatial),
            "quality_score": float(quality["quality_score"]),
            "effective_score": float(effective),
            "merged_suspicious": bool(quality["merged_suspicious"]),
            "quality_reasons": list(quality["quality_reasons"]),
            "width_ratio_to_target": float(quality["width_ratio_to_target"]),
            "height_ratio_to_target": float(quality["height_ratio_to_target"]),
            "max_overlap_ratio": float(quality["max_overlap_ratio"]),
            "bbox_xyxy": list(track.bbox_xyxy),
            "det_score": float(track.score),
            "reference_edge_clipped": bool(quality.get("reference_edge_clipped", False)),
        }
    for track_id, ctx in context.items():
        alternatives = []
        for other_track_id, other_ctx in context.items():
            if int(other_track_id) == int(track_id):
                continue
            other_quality = float(other_ctx.get("quality_score", 1.0) or 0.0)
            other_reasons = set(other_ctx.get("quality_reasons", []) or [])
            if other_quality < 0.50 or "invalid_bbox_size" in other_reasons or "low_quality_score" in other_reasons:
                continue
            alternatives.append(float(other_ctx.get("appearance_score", 0.0) or 0.0))
        appearance = float(ctx.get("appearance_score", 0.0) or 0.0)
        effective = float(ctx.get("effective_score", appearance) or appearance)
        appearance_margin = None if not alternatives else float(appearance - max(alternatives))
        margin_bonus = 0.0 if appearance_margin is None else min(0.06, max(0.0, appearance_margin) * 0.5)
        ctx["appearance_margin"] = appearance_margin
        ctx["reentry_score"] = float(min(effective, appearance + margin_bonus))
    return context


TARGET_FEATURE_SUPPRESSION_REASONS = {
    "width_spike",
    "height_spike",
    "track_overlap",
    "low_quality_score",
}

GENERIC_FEATURE_SUPPRESSION_REASONS = {
    "same_frame_overlap_risk",
    "contained_lower_score_duplicate_like",
    "invalid_bbox_size",
    "bbox_out_of_frame_bounds",
}


def _reason_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [part for part in value.split(",") if part]
    return [str(part) for part in value]


def build_target_feature_update_suppression_map(
    *,
    target_identity_id: int,
    target_candidate_context: dict[int, dict[str, object]],
    generic_track_quality_map: dict[int, dict[str, object]],
    max_pair_iou_thresh: float = 0.25,
    max_overlap_over_smaller_thresh: float = 0.55,
    max_target_overlap_ratio_thresh: float = 0.55,
) -> dict[tuple[int, int], dict[str, object]]:
    suppression_map: dict[tuple[int, int], dict[str, object]] = {}

    for track_id, target_ctx in target_candidate_context.items():
        generic_ctx = generic_track_quality_map.get(int(track_id), {})
        target_reasons = _reason_list(target_ctx.get("quality_reasons"))
        generic_reasons = _reason_list(generic_ctx.get("quality_reasons"))
        reasons: list[str] = []

        if bool(target_ctx.get("merged_suspicious", False)):
            reasons.append("target_candidate_merged_suspicious")
        for reason in target_reasons:
            if reason in TARGET_FEATURE_SUPPRESSION_REASONS:
                reasons.append(f"target_{reason}")

        target_overlap = float(target_ctx.get("max_overlap_ratio", 0.0) or 0.0)
        if target_overlap >= max_target_overlap_ratio_thresh:
            reasons.append("target_overlap_ratio_high")

        if bool(generic_ctx.get("merged_suspicious", False)):
            reasons.append("generic_track_merged_suspicious")
        if bool(generic_ctx.get("contained_lower_score_duplicate_like", False)):
            reasons.append("generic_containment_risk")
        for reason in generic_reasons:
            if reason in GENERIC_FEATURE_SUPPRESSION_REASONS:
                reasons.append(f"generic_{reason}")

        max_pair_iou = float(generic_ctx.get("max_pair_iou", 0.0) or 0.0)
        max_overlap_over_smaller = float(generic_ctx.get("max_overlap_over_smaller", 0.0) or 0.0)
        if max_pair_iou >= max_pair_iou_thresh:
            reasons.append("generic_pair_iou_high")
        if max_overlap_over_smaller >= max_overlap_over_smaller_thresh:
            reasons.append("generic_overlap_over_smaller_high")

        generic_quality_score = generic_ctx.get("quality_score")
        if generic_quality_score is not None and float(generic_quality_score) < 0.65:
            reasons.append("generic_low_quality_score")

        if not reasons:
            continue

        suppression_map[(int(target_identity_id), int(track_id))] = {
            "quality_scope": "target_identity_feature_update",
            "identity_id": int(target_identity_id),
            "track_id": int(track_id),
            "reason": ",".join(sorted(set(reasons))),
            "target_quality_score": float(target_ctx.get("quality_score", 1.0) or 0.0),
            "target_quality_reasons": target_reasons,
            "target_merged_suspicious": bool(target_ctx.get("merged_suspicious", False)),
            "target_max_overlap_ratio": float(target_overlap),
            "generic_quality_score": float(generic_ctx.get("quality_score", 1.0) or 0.0),
            "generic_quality_reasons": generic_reasons,
            "generic_merged_suspicious": bool(generic_ctx.get("merged_suspicious", False)),
            "generic_max_pair_iou": float(max_pair_iou),
            "generic_max_overlap_over_smaller": float(max_overlap_over_smaller),
            "generic_contained_lower_score_duplicate_like": bool(generic_ctx.get("contained_lower_score_duplicate_like", False)),
        }

    return suppression_map


def refine_target_merged_bbox(
    *,
    state: TargetState,
    registry: IdentityRegistry,
    target_history: list[list[float]],
    frame_index: int,
    target_track_streak: int,
    frame_bgr,
    backend: OSNetCheckpointBackend,
    anchor_feature,
    anchor_histogram,
) -> tuple[bool, dict[str, object] | None]:
    if state.visibility_state != "BOUND_VISIBLE" or state.target_bbox_xyxy is None or state.target_track_id is None:
        return False, None
    if len(target_history) < 4 or target_track_streak < 5 or frame_bgr is None:
        return False, None

    target_bbox = list(state.target_bbox_xyxy)
    target_width, target_height = box_size(target_bbox)
    median_size = median_target_size(target_history)
    if median_size is None:
        return False, None
    median_width, median_height = median_size
    score = float(state.identity_score or 1.0)

    suspicious = target_width > median_width * 1.08 or target_height > median_height * 1.06 or score < 0.84
    if not suspicious:
        return False, None

    best_refined_bbox = None
    best_reason = None
    best_quality = -1.0

    for identity_id, entry in registry.identities.items():
        age = int(frame_index - entry.last_seen_frame)
        if age < 0 or age > 20:
            continue
        if entry.current_track_id == state.target_track_id:
            continue

        occluder_bbox = list(entry.last_bbox_xyxy)
        inter = intersection_area(target_bbox, occluder_bbox)
        if inter <= 0.0:
            continue

        overlap_ratio = inter / max(1.0, min(box_area(target_bbox), box_area(occluder_bbox)))
        if overlap_ratio < 0.30:
            continue

        occluder_center_x, _occluder_center_y = box_center(occluder_bbox)
        occluder_width, _occluder_height = box_size(occluder_bbox)
        min_refined_width = median_width * 0.42
        split_candidates = [
            float(occluder_center_x) - occluder_width * 0.25,
            float(occluder_center_x),
            float(occluder_center_x) + occluder_width * 0.30,
        ]
        side_candidates = []
        for split_candidate in split_candidates:
            split_x = max(float(target_bbox[0]) + min_refined_width, min(float(target_bbox[2]) - min_refined_width, split_candidate))
            side_candidates.append(("left_of_occluder", [float(target_bbox[0]), float(target_bbox[1]), split_x, float(target_bbox[3])]))
            side_candidates.append(("right_of_occluder", [split_x, float(target_bbox[1]), float(target_bbox[2]), float(target_bbox[3])]))

        valid_candidates = []
        crops = []
        for side, refined_bbox in side_candidates:
            refined_width, refined_height = box_size(refined_bbox)
            if target_width - refined_width < max(4.0, target_width * 0.05):
                continue
            if refined_width < median_width * 0.42 or refined_height < median_height * 0.70:
                continue
            crop = crop_xyxy(frame_bgr, refined_bbox, pad=0.0)
            if crop is None:
                continue
            valid_candidates.append((side, refined_bbox, crop))
            crops.append(crop)

        if not valid_candidates:
            continue

        feats = backend.infer(crops)
        for (side, refined_bbox, crop), feat in zip(valid_candidates, feats):
            emb_score = float(np.dot(anchor_feature, feat))
            hist_score = histogram_similarity(anchor_histogram, color_histogram(crop))
            quality = emb_score * 0.55 + hist_score * 0.35 + overlap_ratio * 0.10
            if quality <= best_quality:
                continue

            best_quality = quality
            best_refined_bbox = refined_bbox
            best_reason = {
                "frame_index": int(frame_index),
                "event_type": "TARGET_BBOX_REFINED",
                "identity_id": int(state.target_identity_id) if state.target_identity_id is not None else None,
                "track_id": int(state.target_track_id),
                "occluder_identity_id": int(identity_id),
                "occluder_age": int(age),
                "old_bbox_xyxy": target_bbox,
                "new_bbox_xyxy": refined_bbox,
                "overlap_ratio": float(overlap_ratio),
                "appearance_score": float(emb_score),
                "histogram_score": float(hist_score),
                "reason": f"detector merged target with recent occluder; split={side}",
            }

    if best_refined_bbox is None:
        return False, None

    state.target_bbox_xyxy = best_refined_bbox
    return True, best_reason


def override_target_identity(
    *,
    cur_tracks,
    identity_rows,
    score_rows,
    state: TargetState,
    target_identity_id: int,
) -> None:
    if state.visibility_state != "BOUND_VISIBLE" or state.target_track_id is None:
        return

    target_track_id = int(state.target_track_id)
    for track in cur_tracks:
        if int(track.track_id) == target_track_id:
            track.identity_id = int(target_identity_id)
            break

    matched_identity_row = None
    for row in identity_rows:
        if int(row["track_id"]) == target_track_id:
            row["identity_id"] = int(target_identity_id)
            row["identity_score"] = float(state.identity_score) if state.identity_score is not None else row.get("identity_score")
            if state.target_bbox_xyxy is not None:
                row["bbox_xyxy"] = list(state.target_bbox_xyxy)
            matched_identity_row = row
            break

    if matched_identity_row is None and state.target_bbox_xyxy is not None:
        identity_rows.append(
            IdentityTrackRecord(
                frame_index=int(state.frame_index),
                identity_id=int(target_identity_id),
                track_id=target_track_id,
                bbox_xyxy=list(state.target_bbox_xyxy),
                identity_score=float(state.identity_score or 0.0),
                visibility_state="VISIBLE",
            ).__dict__
        )

    for row in score_rows:
        if int(row["track_id"]) == target_track_id:
            row["identity_id"] = int(target_identity_id)
            row["score"] = float(state.identity_score) if state.identity_score is not None else row.get("score")
            if state.target_bbox_xyxy is not None:
                row["bbox_xyxy"] = list(state.target_bbox_xyxy)
            break


def build_target_runtime_state(target_logic_state, target_identity_id: int) -> TargetState:
    return TargetState(
        frame_index=int(target_logic_state.frame_index),
        target_locked=bool(target_logic_state.target_locked),
        target_identity_id=int(target_identity_id),
        target_track_id=target_logic_state.target_track_id,
        target_bbox_xyxy=target_logic_state.target_bbox_xyxy,
        identity_score=target_logic_state.identity_score,
        visibility_state=target_logic_state.visibility_state,
        lost_age=int(target_logic_state.lost_age),
    )


def require_file(path: Path, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not a file: {path}")
    return path


def require_case_key(payload: dict, key: str, source: Path):
    if key not in payload:
        raise KeyError(f"Missing key '{key}' in {source}")
    return payload[key]


def load_track_records_jsonl(path: Path) -> list[TrackRecord]:
    tracks: list[TrackRecord] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = [key for key in ["frame_index", "track_id", "bbox_xyxy", "score"] if key not in row]
        if missing:
            raise ValueError(f"Track JSONL row {line_number} missing keys {missing}: {path}")
        bbox = row["bbox_xyxy"]
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"Track JSONL row {line_number} must contain bbox_xyxy[4]: {path}")
        tracks.append(
            TrackRecord(
                frame_index=int(row["frame_index"]),
                track_id=int(row["track_id"]),
                bbox_xyxy=[float(v) for v in bbox],
                score=float(row["score"]),
                identity_id=None,
                source_det_index=(
                    int(row["source_det_index"])
                    if row.get("source_det_index") is not None
                    else None
                ),
            )
        )
    return tracks


def _load_case_config(
    case_dir: Path,
    result_dir: Path,
    runtime_cfg_path: Path | None,
    video_path_override: Path | None,
    detection_json_path_override: Path | None,
    calibration_config_path_override: Path | None,
    allow_cross_case_calibration: bool,
    disable_detection_sanitizer: bool,
    sanitizer_containment_overlap_thresh: float,
    sanitizer_score_gap_thresh: float,
    tracker_mode: str,
    tracks_jsonl_path_override: Path | None,
):
    started_at_local = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    case_dir = case_dir.resolve()
    result_dir = result_dir.resolve()
    result_dir.mkdir(parents=True, exist_ok=True)
    runtime_cfg_path = Path(runtime_cfg_path).resolve() if runtime_cfg_path else DEFAULT_RUNTIME_CONFIG.resolve()

    case_meta_path = case_dir / "case_meta.json"
    binding_init_path = case_dir / "target_binding_init.json"

    require_file(case_meta_path, "case_meta.json")
    require_file(binding_init_path, "target_binding_init.json")
    require_file(runtime_cfg_path, "runtime checkpoint config")

    case_meta = read_json(case_meta_path)
    binding = read_json(binding_init_path)

    video_path = (
        Path(video_path_override).resolve()
        if video_path_override
        else Path(require_case_key(case_meta, "video_path", case_meta_path)).resolve()
    )
    detection_json_path = (
        Path(detection_json_path_override).resolve()
        if detection_json_path_override
        else Path(require_case_key(case_meta, "detection_json_path", case_meta_path)).resolve()
    )
    case_id = require_case_key(case_meta, "case_id", case_meta_path)
    require_case_key(binding, "init_frame_index", binding_init_path)
    require_case_key(binding, "selected_bbox_xyxy", binding_init_path)

    require_file(video_path, "case video")
    require_file(detection_json_path, "case detection json")
    tracks_jsonl_path = Path(tracks_jsonl_path_override).resolve() if tracks_jsonl_path_override else None
    if tracks_jsonl_path is not None:
        require_file(tracks_jsonl_path, "external TrackRecord JSONL")
    runtime_cfg = read_json(runtime_cfg_path)
    require_file(Path(require_case_key(runtime_cfg, "reid_checkpoint_path", runtime_cfg_path)).resolve(), "ReID checkpoint")
    calibration_path, calibration_payload = load_calibration_payload(calibration_config_path_override)
    calibration_values = recommended_values(calibration_payload)
    calibration_metadata = validate_calibration_for_case(
        case_id=str(case_id),
        path=calibration_path,
        payload=calibration_payload,
        allow_cross_case=allow_cross_case_calibration,
    )
    raw_frames = load_detection_json(str(detection_json_path))
    frames, detection_sanitizer_events, detection_sanitizer_summary = sanitize_detection_frames(
        raw_frames,
        enabled=not disable_detection_sanitizer,
        containment_overlap_thresh=float(sanitizer_containment_overlap_thresh),
        score_gap_thresh=float(sanitizer_score_gap_thresh),
    )
    if tracks_jsonl_path is not None:
        tracks = load_track_records_jsonl(tracks_jsonl_path)
        effective_tracker_mode = "external_jsonl"
    else:
        tracks = build_tracks(frames, tracker_mode=tracker_mode)
        effective_tracker_mode = tracker_mode

    tracks_by_frame = {}
    for track in tracks:
        tracks_by_frame.setdefault(track.frame_index, []).append(track)

    return {
        "started_at_local": started_at_local,
        "case_dir": case_dir,
        "result_dir": result_dir,
        "runtime_cfg_path": runtime_cfg_path,
        "case_id": case_id,
        "case_meta": case_meta,
        "binding": binding,
        "video_path": video_path,
        "detection_json_path": detection_json_path,
        "tracks_jsonl_path": tracks_jsonl_path,
        "runtime_cfg": runtime_cfg,
        "calibration_path": calibration_path,
        "calibration_payload": calibration_payload,
        "calibration_values": calibration_values,
        "calibration_metadata": calibration_metadata,
        "raw_frames": raw_frames,
        "frames": frames,
        "detection_sanitizer_events": detection_sanitizer_events,
        "detection_sanitizer_summary": detection_sanitizer_summary,
        "tracks": tracks,
        "effective_tracker_mode": effective_tracker_mode,
        "tracks_by_frame": tracks_by_frame,
        "init_frame_index": int(binding["init_frame_index"]),
        "selected_bbox_xyxy": list(binding["selected_bbox_xyxy"]),
        "allow_cross_case_calibration": allow_cross_case_calibration,
        "tracker_mode": tracker_mode,
    }

def _init_pipeline_components(config):
    # Unpack config
    runtime_cfg_path = config["runtime_cfg_path"]
    calibration_values = config["calibration_values"]
    binding = config["binding"]
    video_path = config["video_path"]

    backend = OSNetCheckpointBackend(runtime_cfg_path=str(runtime_cfg_path))
    registry = IdentityRegistry()
    registry.next_identity_id = 2
    trigger = TriggerPolicy(calibration_values=calibration_values)
    idm = IdentityManager(calibration_values=calibration_values)

    init_frame_index = int(binding["init_frame_index"])
    selected_bbox_xyxy = list(binding["selected_bbox_xyxy"])
    anchor_frame = read_frame(str(video_path), init_frame_index)
    anchor_crop = crop_xyxy(anchor_frame, selected_bbox_xyxy, pad=0.10)
    anchor_feat = backend.infer([anchor_crop])[0]
    anchor_hist = color_histogram(anchor_crop)
    idm.set_anchor(anchor_feat)

    target_identity_id = 1
    target_logic_state = idm.init_from_binding(init_frame_index, selected_bbox_xyxy)

    track_out = []
    identity_track_out = []
    event_out = []
    state_out = []
    score_out = []
    target_candidate_out = []
    track_quality_out = []
    target_bbox_history: list[list[float]] = []
    motion_predictor = TargetMotionPredictor()
    last_target_track_id = None
    target_track_streak = 0
    target_reentry_probation_track_id = None
    target_reentry_probation_remaining = 0
    target_reentry_probation_min_frames = 3
    frame_errors = []
    _frame_count = 0

    return {
        "backend": backend,
        "registry": registry,
        "trigger": trigger,
        "idm": idm,
        "motion_predictor": motion_predictor,
        "anchor_feat": anchor_feat,
        "anchor_hist": anchor_hist,
        "anchor_frame": anchor_frame,
        "target_identity_id": target_identity_id,
        "target_logic_state": target_logic_state,
        "track_out": track_out,
        "identity_track_out": identity_track_out,
        "event_out": event_out,
        "state_out": state_out,
        "score_out": score_out,
        "target_candidate_out": target_candidate_out,
        "track_quality_out": track_quality_out,
        "target_bbox_history": target_bbox_history,
        "last_target_track_id": last_target_track_id,
        "target_track_streak": target_track_streak,
        "target_reentry_probation_track_id": target_reentry_probation_track_id,
        "target_reentry_probation_remaining": target_reentry_probation_remaining,
        "target_reentry_probation_min_frames": target_reentry_probation_min_frames,
        "frame_errors": frame_errors,
    }

def _write_results(result_dir, outputs, config, components):
    # Unpack outputs
    track_out = outputs["track_out"]
    identity_track_out = outputs["identity_track_out"]
    event_out = outputs["event_out"]
    state_out = outputs["state_out"]
    score_out = outputs["score_out"]
    target_candidate_out = outputs["target_candidate_out"]
    track_quality_out = outputs["track_quality_out"]
    frame_errors = outputs["frame_errors"]

    # Unpack config
    case_id = config["case_id"]
    case_dir = config["case_dir"]
    runtime_cfg_path = config["runtime_cfg_path"]
    video_path = config["video_path"]
    detection_json_path = config["detection_json_path"]
    calibration_metadata = config["calibration_metadata"]
    allow_cross_case_calibration = config["allow_cross_case_calibration"]
    detection_sanitizer_events = config["detection_sanitizer_events"]
    detection_sanitizer_summary = config["detection_sanitizer_summary"]
    effective_tracker_mode = config["effective_tracker_mode"]
    tracker_mode = config["tracker_mode"]
    tracks_jsonl_path = config["tracks_jsonl_path"]
    started_at_local = config["started_at_local"]
    raw_frames = config["raw_frames"]
    frames = config["frames"]

    # Unpack components
    target_identity_id = components["target_identity_id"]

    if frame_errors:
        (result_dir / "error.json").write_text(
            json.dumps({"num_errors": len(frame_errors), "errors": frame_errors[:50]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    (result_dir / "tracks.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in track_out),
        encoding="utf-8",
    )
    (result_dir / "identity_tracks.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in identity_track_out),
        encoding="utf-8",
    )
    (result_dir / "reid_events.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in event_out),
        encoding="utf-8",
    )
    (result_dir / "target_state.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in state_out),
        encoding="utf-8",
    )
    (result_dir / "score_log.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in score_out),
        encoding="utf-8",
    )
    (result_dir / "target_candidate_log.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in target_candidate_out),
        encoding="utf-8",
    )
    (result_dir / "track_quality_log.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in track_quality_out),
        encoding="utf-8",
    )
    detection_sanitizer_out = detection_sanitizer_events or [
        {
            "frame_index": None,
            "event_type": "DETECTION_SANITIZER_NO_EVENTS",
            "reason": "no overlap-risk or suppression events were emitted for this run",
        }
    ]
    (result_dir / "detection_sanitizer_events.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in detection_sanitizer_out),
        encoding="utf-8",
    )

    visible_cnt = sum(1 for row in state_out if row["visibility_state"] == "BOUND_VISIBLE")
    uncertain_cnt = sum(1 for row in state_out if row["visibility_state"] == "BOUND_UNCERTAIN")
    lost_cnt = sum(1 for row in state_out if row["visibility_state"] == "BOUND_LOST")
    max_score = max([row["identity_score"] for row in state_out if row["identity_score"] is not None], default=None)

    event_top1_scores = []
    if score_out:
        by_frame = {}
        for row in score_out:
            by_frame.setdefault(row["frame_index"], []).append(row["score"])
        for vals in by_frame.values():
            event_top1_scores.append(max(vals))

    generic_quality_suspicious = sum(1 for row in track_quality_out if bool(row.get("merged_suspicious", False)))
    target_candidate_suspicious = sum(1 for row in target_candidate_out if bool(row.get("merged_suspicious", False)))
    prediction_cnt = sum(1 for row in state_out if row.get("predicted_bbox_xyxy") is not None)

    summary = {
        "case_id": case_id,
        "case_dir": str(case_dir),
        "result_dir": str(result_dir),
        "runtime_config_path": str(runtime_cfg_path),
        "detector_json_path": str(detection_json_path),
        "video_path": str(video_path),
        "calibration_config_path": calibration_metadata.get("calibration_config_path"),
        "calibration_config_exists": calibration_metadata.get("calibration_config_exists"),
        "calibration_profile_name": calibration_metadata.get("calibration_profile_name"),
        "calibration_scope": calibration_metadata.get("calibration_scope"),
        "calibration_source_case": calibration_metadata.get("calibration_source_case"),
        "calibration_allowed_case_ids": calibration_metadata.get("calibration_allowed_case_ids"),
        "manual_override": calibration_metadata.get("manual_override"),
        "not_global_default": calibration_metadata.get("not_global_default"),
        "calibration_warning": calibration_metadata.get("calibration_warning"),
        "allow_cross_case_calibration": bool(allow_cross_case_calibration),
        "detection_sanitizer": detection_sanitizer_summary,
        "tracker_mode": effective_tracker_mode,
        "requested_tracker_mode": tracker_mode,
        "tracks_jsonl_path": str(tracks_jsonl_path) if tracks_jsonl_path is not None else None,
        "tracker_modes": available_tracking_modes(),
        "started_at_local": started_at_local,
        "script_versions": script_versions(),
        "num_raw_frames": len(raw_frames),
        "num_frames": len(frames),
        "num_tracks_records": len(track_out),
        "num_identity_records": len(identity_track_out),
        "num_unique_identity_ids": len({row["identity_id"] for row in identity_track_out}),
        "num_events": len(event_out),
        "num_detection_sanitizer_events": len(detection_sanitizer_events),
        "num_track_quality_records": len(track_quality_out),
        "num_generic_quality_suspicious": int(generic_quality_suspicious),
        "num_target_candidate_suspicious": int(target_candidate_suspicious),
        "num_prediction_frames": int(prediction_cnt),
        "num_visible_frames": visible_cnt,
        "num_uncertain_frames": uncertain_cnt,
        "num_lost_frames": lost_cnt,
        "max_identity_score_seen": max_score,
        "mean_event_top1_score": mean(event_top1_scores) if event_top1_scores else None,
        "target_identity_id": target_identity_id,
        "final_state": state_out[-1] if state_out else None,
    }
    (result_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("case_dir =", case_dir)
    print("result_dir =", result_dir)
    print("runtime_cfg_path =", runtime_cfg_path)
    print("video_path =", video_path)
    print("detection_json_path =", detection_json_path)
    print("done =", result_dir)
    print("summary =", result_dir / "run_summary.json")


def run_case(
    case_dir: Path,
    result_dir: Path,
    runtime_cfg_path: Path | None = None,
    video_path_override: Path | None = None,
    detection_json_path_override: Path | None = None,
    calibration_config_path_override: Path | None = None,
    allow_cross_case_calibration: bool = False,
    disable_detection_sanitizer: bool = False,
    sanitizer_containment_overlap_thresh: float = 0.90,
    sanitizer_score_gap_thresh: float = 0.18,
    tracker_mode: str = TRACKING_MODE,
    tracks_jsonl_path_override: Path | None = None,
):
    config = _load_case_config(
        case_dir=case_dir,
        result_dir=result_dir,
        runtime_cfg_path=runtime_cfg_path,
        video_path_override=video_path_override,
        detection_json_path_override=detection_json_path_override,
        calibration_config_path_override=calibration_config_path_override,
        allow_cross_case_calibration=allow_cross_case_calibration,
        disable_detection_sanitizer=disable_detection_sanitizer,
        sanitizer_containment_overlap_thresh=sanitizer_containment_overlap_thresh,
        sanitizer_score_gap_thresh=sanitizer_score_gap_thresh,
        tracker_mode=tracker_mode,
        tracks_jsonl_path_override=tracks_jsonl_path_override,
    )

    components = _init_pipeline_components(config)

    # Unpack components for main loop
    backend = components["backend"]
    registry = components["registry"]
    trigger = components["trigger"]
    idm = components["idm"]
    motion_predictor = components["motion_predictor"]
    anchor_feat = components["anchor_feat"]
    anchor_hist = components["anchor_hist"]
    anchor_frame = components["anchor_frame"]
    target_identity_id = components["target_identity_id"]
    target_logic_state = components["target_logic_state"]
    track_out = components["track_out"]
    identity_track_out = components["identity_track_out"]
    event_out = components["event_out"]
    state_out = components["state_out"]
    score_out = components["score_out"]
    target_candidate_out = components["target_candidate_out"]
    track_quality_out = components["track_quality_out"]
    target_bbox_history = components["target_bbox_history"]
    last_target_track_id = components["last_target_track_id"]
    target_track_streak = components["target_track_streak"]
    target_reentry_probation_track_id = components["target_reentry_probation_track_id"]
    target_reentry_probation_remaining = components["target_reentry_probation_remaining"]
    target_reentry_probation_min_frames = components["target_reentry_probation_min_frames"]
    frame_errors = components["frame_errors"]

    # Unpack config for main loop usage
    video_path = config["video_path"]
    frames = config["frames"]
    tracks_by_frame = config["tracks_by_frame"]
    selected_bbox_xyxy = config["selected_bbox_xyxy"]
    result_dir = config["result_dir"]

    for fr in frames:
        try:
            frame_index = int(fr["frame_index"])
            cur_tracks = tracks_by_frame.get(frame_index, [])
            track_lookup = {int(track.track_id): track for track in cur_tracks}

            frame_bgr = None
            feature_map = {}
            if cur_tracks:
                frame_bgr = read_frame(str(video_path), frame_index)
                crops = []
                valid_track_ids = []
                for track in cur_tracks:
                    crop = crop_xyxy(frame_bgr, track.bbox_xyxy, pad=0.10)
                    if crop is None:
                        continue
                    crops.append(crop)
                    valid_track_ids.append(int(track.track_id))
                if crops:
                    feats = backend.infer(crops)
                    feature_map = {track_id: feat for track_id, feat in zip(valid_track_ids, feats)}

            generic_track_quality_map, generic_track_quality_rows = build_generic_track_quality_map(
                cur_tracks,
                frame_bgr,
                containment_overlap_thresh=float(sanitizer_containment_overlap_thresh),
                score_gap_thresh=float(sanitizer_score_gap_thresh),
            )
            track_quality_out.extend({"frame_index": int(frame_index), **row} for row in generic_track_quality_rows)

            if frame_bgr is not None:
                frame_height, frame_width = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
            else:
                frame_height, frame_width = int(anchor_frame.shape[0]), int(anchor_frame.shape[1])

            fallback_reference_bbox = target_bbox_history[-1] if target_bbox_history else selected_bbox_xyxy
            if target_logic_state.visibility_state != "BOUND_VISIBLE":
                reference_bbox = motion_predictor.association_reference_bbox(fallback_reference_bbox)
            else:
                reference_bbox = fallback_reference_bbox
            target_candidate_context = build_target_candidate_context(
                cur_tracks,
                feature_map,
                anchor_feat,
                target_bbox_history,
                reference_bbox,
                frame_width=frame_width,
            )
            target_candidate_out.extend(
                {
                    "frame_index": int(frame_index),
                    **item,
                }
                for item in target_candidate_context.values()
            )

            target_feature_update_suppression_map = build_target_feature_update_suppression_map(
                target_identity_id=target_identity_id,
                target_candidate_context=target_candidate_context,
                generic_track_quality_map=generic_track_quality_map,
            )

            for item in generic_track_quality_map.values():
                if item["merged_suspicious"]:
                    event_out.append(
                        {
                            "frame_index": int(frame_index),
                            "event_type": "TRACK_CROP_QUALITY_SUSPICIOUS",
                            "quality_scope": "generic_track",
                            "track_id": int(item["track_id"]),
                            "bbox_xyxy": list(item["bbox_xyxy"]),
                            "quality_score": float(item["quality_score"]),
                            "det_score": float(item["det_score"]),
                            "reason": ",".join(item["quality_reasons"]),
                        }
                    )
            for item in target_candidate_context.values():
                if item["merged_suspicious"]:
                    event_out.append(
                        {
                            "frame_index": int(frame_index),
                            "event_type": "TARGET_CANDIDATE_QUALITY_SUSPICIOUS",
                            "quality_scope": "target_candidate",
                            "track_id": int(item["track_id"]),
                            "bbox_xyxy": list(item["bbox_xyxy"]),
                            "quality_score": float(item["quality_score"]),
                            "appearance_score": float(item["appearance_score"]),
                            "spatial_score": float(item["spatial_score"]),
                            "reason": ",".join(item["quality_reasons"]),
                        }
                    )

            target_events = trigger.make_events(frame_index, cur_tracks, target_logic_state)
            gallery_refresh_requested = any(event.event_type == "GALLERY_REFRESH" for event in target_events)
            for event in target_events:
                event_out.append(
                    {
                        "frame_index": int(event.frame_index),
                        "event_type": event.event_type,
                        "candidate_track_ids": list(event.candidate_track_ids),
                        "reason": event.reason,
                        "source": "target_anchor",
                    }
                )

            candidate_track_ids = [track_id for track_id in sorted(feature_map) if track_id in track_lookup]
            if candidate_track_ids:
                use_reentry_scores = target_logic_state.visibility_state != "BOUND_VISIBLE" or int(target_logic_state.lost_age) > 0
                scores = [
                    (
                        track_id,
                        float(
                            target_candidate_context.get(track_id, {}).get(
                                "reentry_score" if use_reentry_scores else "effective_score",
                                0.0,
                            )
                        ),
                    )
                    for track_id in candidate_track_ids
                ]
                previous_target_track_id = target_logic_state.target_track_id
                previous_target_locked = bool(target_logic_state.target_locked)
                previous_visibility_state = target_logic_state.visibility_state
                previous_lost_age = int(target_logic_state.lost_age)
                target_logic_state = idm.update_from_scores(
                    frame_index,
                    scores,
                    track_lookup,
                    candidate_context=target_candidate_context,
                )
                if use_reentry_scores and not target_logic_state.target_locked:
                    ranked_context = sorted(
                        target_candidate_context.values(),
                        key=lambda item: float(item.get("reentry_score", 0.0) or 0.0),
                        reverse=True,
                    )
                    for reject_ctx in ranked_context[:3]:
                        appearance = float(reject_ctx.get("appearance_score", 0.0) or 0.0)
                        appearance_margin = reject_ctx.get("appearance_margin")
                        quality = float(reject_ctx.get("quality_score", 0.0) or 0.0)
                        effective = float(reject_ctx.get("effective_score", 0.0) or 0.0)
                        reentry_score = float(reject_ctx.get("reentry_score", 0.0) or 0.0)
                        reasons = []
                        if appearance < idm.appearance_reentry_appearance_thresh:
                            reasons.append("appearance_below_reentry_thresh")
                        if appearance_margin is not None and float(appearance_margin) < idm.appearance_reentry_appearance_margin_thresh:
                            reasons.append("appearance_margin_too_small")
                        if quality < idm.appearance_reentry_quality_thresh:
                            reasons.append("quality_below_reentry_thresh")
                        if bool(reject_ctx.get("merged_suspicious", False)):
                            reasons.append("merged_suspicious")
                        if reasons and (effective >= 0.70 or reentry_score >= 0.60):
                            event_out.append(
                                {
                                    "frame_index": int(frame_index),
                                    "event_type": "TARGET_REENTRY_REJECTED_APPEARANCE_MARGIN",
                                    "identity_id": int(target_identity_id),
                                    "track_id": int(reject_ctx.get("track_id", -1)),
                                    "appearance_score": float(appearance),
                                    "appearance_margin": None if appearance_margin is None else float(appearance_margin),
                                    "spatial_score": float(reject_ctx.get("spatial_score", 0.0) or 0.0),
                                    "effective_score": float(effective),
                                    "reentry_score": float(reentry_score),
                                    "quality_score": float(quality),
                                    "reason": ",".join(reasons),
                                }
                            )
                if (
                    previous_target_track_id is not None
                    and target_logic_state.target_locked
                    and target_logic_state.target_track_id is not None
                    and int(previous_target_track_id) != int(target_logic_state.target_track_id)
                ):
                    best_ctx = target_candidate_context.get(int(target_logic_state.target_track_id), {})
                    previous_ctx = target_candidate_context.get(int(previous_target_track_id), {})
                    event_out.append(
                        {
                            "frame_index": int(frame_index),
                            "event_type": "TARGET_TRACK_SWITCHED_COMPETITIVE",
                            "old_track_id": int(previous_target_track_id),
                            "new_track_id": int(target_logic_state.target_track_id),
                            "new_score": float(target_logic_state.identity_score or 0.0),
                            "old_candidate": previous_ctx,
                            "new_candidate": best_ctx,
                            "reason": "all visible candidates competed against target anchor, spatial continuity, and crop quality",
                        }
                    )
                if (
                    not previous_target_locked
                    and target_logic_state.target_locked
                    and target_logic_state.target_track_id is not None
                ):
                    relock_ctx = target_candidate_context.get(int(target_logic_state.target_track_id), {})
                    target_reentry_probation_track_id = int(target_logic_state.target_track_id)
                    target_reentry_probation_remaining = int(target_reentry_probation_min_frames)
                    event_out.append(
                        {
                            "frame_index": int(frame_index),
                            "event_type": "TARGET_REENTERED_REID",
                            "track_id": int(target_logic_state.target_track_id),
                            "identity_id": int(target_identity_id),
                            "identity_score": float(target_logic_state.identity_score or 0.0),
                            "previous_visibility_state": previous_visibility_state,
                            "previous_lost_age": previous_lost_age,
                            "candidate": relock_ctx,
                            "reason": "target relocked after lost/uncertain using appearance, spatial continuity, and crop quality",
                        }
                    )
                    event_out.append(
                        {
                            "frame_index": int(frame_index),
                            "event_type": "TARGET_REENTRY_PROBATION_STARTED",
                            "identity_id": int(target_identity_id),
                            "track_id": int(target_logic_state.target_track_id),
                            "probation_frames": int(target_reentry_probation_min_frames),
                            "candidate": relock_ctx,
                            "reason": "reentry must remain clean before target anchor or feature bank can refresh",
                        }
                    )
                if (
                    previous_target_track_id is not None
                    and previous_target_track_id in target_candidate_context
                    and target_candidate_context[int(previous_target_track_id)]["merged_suspicious"]
                    and (
                        target_logic_state.target_track_id is None
                        or int(target_logic_state.target_track_id) != int(previous_target_track_id)
                    )
                ):
                    event_out.append(
                        {
                            "frame_index": int(frame_index),
                            "event_type": "TARGET_CURRENT_TRACK_REJECTED_MERGED",
                            "track_id": int(previous_target_track_id),
                            "candidate": target_candidate_context[int(previous_target_track_id)],
                            "reason": "current short-term track looked merged/low-quality and was not allowed to blind-hold target",
                        }
                    )
            else:
                target_logic_state = idm.passive_update(frame_index, track_lookup)

            probation_active_for_frame = False
            if target_reentry_probation_track_id is not None:
                if (
                    target_logic_state.target_locked
                    and target_logic_state.target_track_id is not None
                    and int(target_logic_state.target_track_id) == int(target_reentry_probation_track_id)
                ):
                    probation_active_for_frame = int(target_reentry_probation_remaining) > 0
                    probation_ctx = target_candidate_context.get(int(target_reentry_probation_track_id), {})
                    probation_reasons = set(probation_ctx.get("quality_reasons", []) or [])
                    probation_clean = (
                        not bool(probation_ctx.get("merged_suspicious", False))
                        and float(probation_ctx.get("quality_score", 1.0) or 0.0) >= 0.78
                        and not ({"width_spike", "height_spike", "low_quality_score"} & probation_reasons)
                    )
                    if probation_clean and target_reentry_probation_remaining > 0:
                        target_reentry_probation_remaining -= 1
                        if target_reentry_probation_remaining <= 0:
                            event_out.append(
                                {
                                    "frame_index": int(frame_index),
                                    "event_type": "TARGET_REENTRY_PROBATION_CONFIRMED",
                                    "identity_id": int(target_identity_id),
                                    "track_id": int(target_reentry_probation_track_id),
                                    "candidate": probation_ctx,
                                    "reason": "reentry stayed clean for the probation window",
                                }
                            )
                            target_reentry_probation_track_id = None
                    elif not probation_clean:
                        event_out.append(
                            {
                                "frame_index": int(frame_index),
                                "event_type": "TARGET_REENTRY_PROBATION_REJECTED",
                                "identity_id": int(target_identity_id),
                                "track_id": int(target_reentry_probation_track_id),
                                "candidate": probation_ctx,
                                "reason": "reentry candidate became suspicious before probation confirmation",
                            }
                        )
                        target_reentry_probation_track_id = None
                        target_reentry_probation_remaining = 0
                else:
                    event_out.append(
                        {
                            "frame_index": int(frame_index),
                            "event_type": "TARGET_REENTRY_PROBATION_REJECTED",
                            "identity_id": int(target_identity_id),
                            "track_id": int(target_reentry_probation_track_id),
                            "reason": "target track changed or became unavailable during probation",
                        }
                    )
                    target_reentry_probation_track_id = None
                    target_reentry_probation_remaining = 0

            selected_feature_update_suppression_map: dict[tuple[int, int], dict[str, object]] = {}
            if target_logic_state.target_locked and target_logic_state.target_track_id is not None:
                selected_target_track_id = int(target_logic_state.target_track_id)
                selected_suppression = target_feature_update_suppression_map.get((int(target_identity_id), selected_target_track_id))
                if selected_suppression is None and probation_active_for_frame:
                    probation_ctx = target_candidate_context.get(selected_target_track_id, {})
                    selected_suppression = {
                        "quality_scope": "target_identity_feature_update",
                        "identity_id": int(target_identity_id),
                        "track_id": int(selected_target_track_id),
                        "reason": "target_reentry_probation",
                        "target_quality_score": float(probation_ctx.get("quality_score", 1.0) or 0.0),
                        "target_quality_reasons": list(probation_ctx.get("quality_reasons", []) or []),
                        "target_merged_suspicious": bool(probation_ctx.get("merged_suspicious", False)),
                        "target_max_overlap_ratio": float(probation_ctx.get("max_overlap_ratio", 0.0) or 0.0),
                        "generic_quality_score": float(generic_track_quality_map.get(selected_target_track_id, {}).get("quality_score", 1.0) or 0.0),
                        "generic_quality_reasons": list(generic_track_quality_map.get(selected_target_track_id, {}).get("quality_reasons", []) or []),
                        "generic_merged_suspicious": bool(generic_track_quality_map.get(selected_target_track_id, {}).get("merged_suspicious", False)),
                        "generic_max_pair_iou": float(generic_track_quality_map.get(selected_target_track_id, {}).get("max_pair_iou", 0.0) or 0.0),
                        "generic_max_overlap_over_smaller": float(generic_track_quality_map.get(selected_target_track_id, {}).get("max_overlap_over_smaller", 0.0) or 0.0),
                        "generic_contained_lower_score_duplicate_like": bool(generic_track_quality_map.get(selected_target_track_id, {}).get("contained_lower_score_duplicate_like", False)),
                    }
                if selected_suppression is not None:
                    # The registry has its own all-person identity ids. Use a track-level
                    # suppression key so the selected target crop cannot update any bank.
                    selected_feature_update_suppression_map[(0, selected_target_track_id)] = selected_suppression
                    selected_feature_update_suppression_map[(int(target_identity_id), selected_target_track_id)] = selected_suppression

            registry_result = registry.update(
                frame_index,
                cur_tracks,
                feature_map,
                track_quality_map=generic_track_quality_map,
                feature_update_suppression_map=selected_feature_update_suppression_map,
            )
            event_out.extend(registry_result["events"])
            for row in registry_result["score_rows"]:
                track_id = int(row["track_id"])
                suppression = selected_feature_update_suppression_map.get((0, track_id))
                if not suppression:
                    continue
                event_out.append(
                    {
                        "frame_index": int(frame_index),
                        "event_type": "TARGET_FEATURE_UPDATE_SUPPRESSED_PROBATION"
                        if "target_reentry_probation" in str(suppression.get("reason", ""))
                        else "TARGET_FEATURE_UPDATE_SUPPRESSED_SUSPICIOUS",
                        "identity_id": int(target_identity_id),
                        "registry_identity_id": int(row["identity_id"]),
                        "track_id": track_id,
                        "identity_score": float(row["score"]),
                        **suppression,
                    }
                )

            if (
                target_logic_state.target_locked
                and target_logic_state.target_track_id in feature_map
                and target_logic_state.identity_score is not None
            ):
                target_track_id = int(target_logic_state.target_track_id)
                ctx = target_candidate_context.get(target_track_id, {})
                suppression = selected_feature_update_suppression_map.get((0, target_track_id))
                if suppression is None and not bool(ctx.get("merged_suspicious", False)) and float(ctx.get("quality_score", 1.0)) >= 0.65:
                    idm.maybe_refresh_anchor(feature_map[int(target_logic_state.target_track_id)], float(target_logic_state.identity_score))
                if suppression is not None and (gallery_refresh_requested or float(target_logic_state.identity_score or 0.0) >= idm.refresh_thresh):
                    event_out.append(
                        {
                            "frame_index": int(frame_index),
                            "event_type": "TARGET_GALLERY_REFRESH_SUPPRESSED_SUSPICIOUS",
                            "identity_id": int(target_identity_id),
                            "track_id": target_track_id,
                            "identity_score": float(target_logic_state.identity_score or 0.0),
                            "candidate": ctx,
                            **suppression,
                        }
                    )

            state = build_target_runtime_state(target_logic_state, target_identity_id)
            if state.visibility_state == "BOUND_VISIBLE" and state.target_track_id is not None:
                if last_target_track_id == state.target_track_id:
                    target_track_streak += 1
                else:
                    target_track_streak = 1
                last_target_track_id = state.target_track_id
            else:
                target_track_streak = 0

            refined, refine_event = refine_target_merged_bbox(
                state=state,
                registry=registry,
                target_history=target_bbox_history,
                frame_index=frame_index,
                target_track_streak=target_track_streak,
                frame_bgr=frame_bgr,
                backend=backend,
                anchor_feature=anchor_feat,
                anchor_histogram=anchor_hist,
            )
            if refined and refine_event is not None:
                event_out.append(refine_event)

            override_target_identity(
                cur_tracks=cur_tracks,
                identity_rows=registry_result["identity_rows"],
                score_rows=registry_result["score_rows"],
                state=state,
                target_identity_id=target_identity_id,
            )

            state = motion_predictor.update(
                frame_index=frame_index,
                state=state,
                candidate_context=target_candidate_context,
                frame_width=frame_width,
                frame_height=frame_height,
            )
            event_out.extend(motion_predictor.pop_events())
            if state.predicted_bbox_xyxy is not None:
                event_out.append(
                    {
                        "frame_index": int(frame_index),
                        "event_type": "TARGET_MOTION_PREDICTED",
                        "identity_id": int(target_identity_id),
                        "track_id": int(state.target_track_id) if state.target_track_id is not None else None,
                        "prediction_age": int(state.prediction_age),
                        "prediction_source": state.prediction_source,
                        "prediction_confidence": float(state.prediction_confidence or 0.0),
                        "predicted_bbox_xyxy": list(state.predicted_bbox_xyxy),
                        "visibility_state": state.visibility_state,
                        "reason": "target bbox unavailable; prediction uses target motion history and optional occlusion candidate hint",
                    }
                )

            identity_track_out.extend(registry_result["identity_rows"])
            score_out.extend(registry_result["score_rows"])

            for track in cur_tracks:
                track_out.append(track.__dict__)
            state_out.append(state.__dict__)
            if state.visibility_state == "BOUND_VISIBLE" and state.target_bbox_xyxy is not None:
                target_bbox_history.append(list(state.target_bbox_xyxy))
                if len(target_bbox_history) > 30:
                    target_bbox_history = target_bbox_history[-30:]

            _frame_count += 1
            if _frame_count % 100 == 0:
                _partial = result_dir / "partial_results.jsonl"
                _partial.write_text(
                    chr(10).join(json.dumps(r, ensure_ascii=False) for r in state_out[-100:]),
                    encoding="utf-8",
                )
        except Exception as _frame_err:
            frame_errors.append({"frame_index": frame_index if "frame_index" in dir() else None, "error": str(_frame_err)})
            continue

    _write_results(result_dir, {
        "track_out": track_out,
        "identity_track_out": identity_track_out,
        "event_out": event_out,
        "state_out": state_out,
        "score_out": score_out,
        "target_candidate_out": target_candidate_out,
        "track_quality_out": track_quality_out,
        "frame_errors": frame_errors,
    }, config, components)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-dir", required=True, help="Case directory containing case_meta.json and target_binding_init.json.")
    parser.add_argument("--result-dir", required=True, help="Output result directory.")
    parser.add_argument("--runtime-config", default=None, help="Optional runtime_checkpoint_config*.json path.")
    parser.add_argument("--detector-json", default=None, help="Optional detection JSON override; does not modify case_meta.json.")
    parser.add_argument("--video-path", default=None, help="Optional video path override; does not modify case_meta.json.")
    parser.add_argument("--calibration-config", default=None, help="Optional ReID runtime calibration JSON path.")
    parser.add_argument(
        "--allow-cross-case-calibration",
        action="store_true",
        help="Allow case-specific manual calibration outside its default_allowed_case_ids for smoke/probe runs.",
    )
    parser.add_argument("--disable-detection-sanitizer", action="store_true", help="Disable runtime containment duplicate suppression.")
    parser.add_argument("--sanitizer-containment-overlap-thresh", type=float, default=0.90)
    parser.add_argument("--sanitizer-score-gap-thresh", type=float, default=0.18)
    parser.add_argument(
        "--tracker-mode",
        default=TRACKING_MODE,
        choices=sorted(available_tracking_modes().keys()),
        help="Short-term tracker adapter. ByteTrack is reserved for the next integration pass and currently fails fast.",
    )
    parser.add_argument(
        "--tracks-jsonl",
        default=None,
        help="Optional precomputed TrackRecord JSONL. This is the intended bridge for a two-process ByteTrack adapter.",
    )
    args = parser.parse_args()

    try:
        run_case(
            case_dir=Path(args.case_dir),
            result_dir=Path(args.result_dir),
            runtime_cfg_path=Path(args.runtime_config) if args.runtime_config else None,
            video_path_override=Path(args.video_path) if args.video_path else None,
            detection_json_path_override=Path(args.detector_json) if args.detector_json else None,
            calibration_config_path_override=Path(args.calibration_config) if args.calibration_config else None,
            allow_cross_case_calibration=bool(args.allow_cross_case_calibration),
            disable_detection_sanitizer=bool(args.disable_detection_sanitizer),
            sanitizer_containment_overlap_thresh=float(args.sanitizer_containment_overlap_thresh),
            sanitizer_score_gap_thresh=float(args.sanitizer_score_gap_thresh),
            tracker_mode=str(args.tracker_mode),
            tracks_jsonl_path_override=Path(args.tracks_jsonl) if args.tracks_jsonl else None,
        )
    except Exception as e:
        result_dir = Path(args.result_dir)
        result_dir.mkdir(parents=True, exist_ok=True)
        (result_dir / "error.json").write_text(
            json.dumps({"fatal_error": str(e)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        raise


if __name__ == "__main__":
    main()
