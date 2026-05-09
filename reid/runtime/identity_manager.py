from __future__ import annotations

import numpy as np

from schemas import TargetState

try:
    from calibration import pick_calibration_value
except ImportError:
    from .calibration import pick_calibration_value


class IdentityManager:
    def __init__(
        self,
        calibration_values=None,
        confirm_thresh=None,
        reject_thresh=None,
        hold_thresh=None,
        margin_thresh=None,
        rebind_confirm_thresh=None,
        rebind_margin_thresh=None,
        rebind_single_candidate_thresh=None,
        strong_rebind_thresh=None,
        recent_rebind_window=None,
        recent_rebind_confirm_thresh=None,
        recent_rebind_margin_thresh=None,
        recent_rebind_single_candidate_thresh=None,
        rebind_streak=None,
        refresh_thresh=0.92,
        ema_keep=0.92,
        max_lost_age=None,
    ):
        cfg = calibration_values or {}
        init_confirm_fallback = cfg.get("confirm_thresh", 0.72)
        init_margin_fallback = cfg.get("margin_thresh", 0.10)
        self.confirm_thresh = float(pick_calibration_value(confirm_thresh, cfg, "init_confirm_thresh", init_confirm_fallback))
        self.reject_thresh = float(pick_calibration_value(reject_thresh, cfg, "reject_thresh", 0.44))
        self.hold_thresh = float(pick_calibration_value(hold_thresh, cfg, "hold_thresh", 0.52))
        self.margin_thresh = float(pick_calibration_value(margin_thresh, cfg, "init_margin_thresh", init_margin_fallback))
        self.rebind_confirm_thresh = float(pick_calibration_value(rebind_confirm_thresh, cfg, "rebind_confirm_thresh", 0.78))
        self.rebind_margin_thresh = float(pick_calibration_value(rebind_margin_thresh, cfg, "rebind_margin_thresh", 0.15))
        self.rebind_single_candidate_thresh = float(
            pick_calibration_value(rebind_single_candidate_thresh, cfg, "rebind_single_candidate_thresh", 0.86)
        )
        self.strong_rebind_thresh = float(pick_calibration_value(strong_rebind_thresh, cfg, "strong_rebind_thresh", 0.86))
        self.recent_rebind_window = int(pick_calibration_value(recent_rebind_window, cfg, "recent_rebind_window", 12))
        self.recent_rebind_confirm_thresh = float(
            pick_calibration_value(recent_rebind_confirm_thresh, cfg, "recent_rebind_confirm_thresh", 0.75)
        )
        self.recent_rebind_margin_thresh = float(
            pick_calibration_value(recent_rebind_margin_thresh, cfg, "recent_rebind_margin_thresh", 0.05)
        )
        self.recent_rebind_single_candidate_thresh = float(
            pick_calibration_value(recent_rebind_single_candidate_thresh, cfg, "recent_rebind_single_candidate_thresh", 0.78)
        )
        self.rebind_streak = max(1, int(pick_calibration_value(rebind_streak, cfg, "rebind_streak", 5)))
        self.spatial_reentry_confirm_thresh = float(
            pick_calibration_value(None, cfg, "spatial_reentry_confirm_thresh", 0.70)
        )
        self.spatial_reentry_appearance_thresh = float(
            pick_calibration_value(None, cfg, "spatial_reentry_appearance_thresh", 0.80)
        )
        self.spatial_reentry_appearance_margin_thresh = float(
            pick_calibration_value(None, cfg, "spatial_reentry_appearance_margin_thresh", 0.08)
        )
        self.spatial_reentry_spatial_thresh = float(
            pick_calibration_value(None, cfg, "spatial_reentry_spatial_thresh", 0.80)
        )
        self.spatial_reentry_quality_thresh = float(
            pick_calibration_value(None, cfg, "spatial_reentry_quality_thresh", 0.70)
        )
        self.spatial_reentry_streak = max(
            1,
            int(pick_calibration_value(None, cfg, "spatial_reentry_streak", self.rebind_streak)),
        )
        self.appearance_reentry_min_lost_age = int(
            pick_calibration_value(None, cfg, "appearance_reentry_min_lost_age", 20)
        )
        self.appearance_reentry_confirm_thresh = float(
            pick_calibration_value(None, cfg, "appearance_reentry_confirm_thresh", 0.70)
        )
        self.appearance_reentry_appearance_thresh = float(
            pick_calibration_value(None, cfg, "appearance_reentry_appearance_thresh", 0.80)
        )
        self.appearance_reentry_strong_appearance_thresh = float(
            pick_calibration_value(None, cfg, "appearance_reentry_strong_appearance_thresh", 0.82)
        )
        self.appearance_reentry_appearance_margin_thresh = float(
            pick_calibration_value(None, cfg, "appearance_reentry_appearance_margin_thresh", 0.08)
        )
        self.appearance_reentry_spatial_floor = float(
            pick_calibration_value(None, cfg, "appearance_reentry_spatial_floor", 0.30)
        )
        self.appearance_reentry_quality_thresh = float(
            pick_calibration_value(None, cfg, "appearance_reentry_quality_thresh", 0.78)
        )
        self.refresh_thresh = refresh_thresh
        self.ema_keep = ema_keep
        self.max_lost_age = int(pick_calibration_value(max_lost_age, cfg, "max_lost_age", 60))

        self.current_track_id = None
        self.current_score = None
        self.lost_age = 0
        self.anchor_feature = None
        self.pending_track_id = None
        self.pending_score = None
        self.pending_streak = 0
        self.ever_locked = False
        self.reentry_probation_frames = 5
        self.reentry_probation_counter = 0
        self._ema_frozen = False

    def _clear_pending(self) -> None:
        self.pending_track_id = None
        self.pending_score = None
        self.pending_streak = 0

    def _make_state(
        self,
        *,
        frame_index: int,
        target_locked: bool,
        target_track_id,
        target_bbox_xyxy,
        identity_score,
        visibility_state: str,
    ):
        return TargetState(
            frame_index=frame_index,
            target_locked=target_locked,
            target_identity_id=None,
            target_track_id=target_track_id,
            target_bbox_xyxy=target_bbox_xyxy,
            identity_score=identity_score,
            visibility_state=visibility_state,
            lost_age=self.lost_age,
        )

    def _track_state(self, frame_index: int, track_id: int, score: float, track_lookup):
        tr = track_lookup[track_id]
        was_lost = self.current_track_id is not None and self.lost_age > 0
        self.current_track_id = track_id
        self.current_score = float(score)
        self.lost_age = 0
        self.ever_locked = True
        self._clear_pending()
        if was_lost:
            self.reentry_probation_counter = self.reentry_probation_frames
        self._ema_frozen = False
        return self._make_state(
            frame_index=frame_index,
            target_locked=True,
            target_track_id=track_id,
            target_bbox_xyxy=tr.bbox_xyxy,
            identity_score=float(score),
            visibility_state="BOUND_VISIBLE",
        )

    def _increment_lost(self, *, clear_pending_on_expire: bool = True) -> None:
        if self.lost_age == 0:
            self._ema_frozen = True
        self.lost_age += 1
        if self.lost_age > self.max_lost_age:
            self.current_track_id = None
            if clear_pending_on_expire:
                self._clear_pending()

    def _best_margin(self, candidate_scores):
        second_score = candidate_scores[1][1] if len(candidate_scores) >= 2 else None
        margin = float(candidate_scores[0][1] - second_score) if second_score is not None else None
        return second_score, margin

    def _meets_initial_confirm(self, best_score: float, second_score: float | None, margin: float | None) -> bool:
        if second_score is None:
            return best_score >= self.confirm_thresh
        return best_score >= self.confirm_thresh and (margin or 0.0) >= self.margin_thresh

    def _meets_rebind_confirm(self, best_score: float, second_score: float | None, margin: float | None, *, recent_lost: bool) -> bool:
        if recent_lost:
            if second_score is None:
                return best_score >= self.recent_rebind_single_candidate_thresh
            return best_score >= self.recent_rebind_confirm_thresh and (margin or 0.0) >= self.recent_rebind_margin_thresh
        if second_score is None:
            return best_score >= self.rebind_single_candidate_thresh
        return best_score >= self.rebind_confirm_thresh and (margin or 0.0) >= self.rebind_margin_thresh

    def _should_immediately_rebind(self, best_score: float, second_score: float | None, margin: float | None, *, recent_lost: bool) -> bool:
        if recent_lost and self.current_track_id is not None:
            if second_score is None:
                return best_score >= self.recent_rebind_single_candidate_thresh
            return best_score >= self.recent_rebind_confirm_thresh and (margin or 0.0) >= self.recent_rebind_margin_thresh
        if best_score < self.strong_rebind_thresh:
            return False
        if second_score is None:
            return True
        return (margin or 0.0) >= self.rebind_margin_thresh

    def _meets_spatial_reentry_confirm(
        self,
        *,
        best_track_id: int,
        best_score: float,
        candidate_context: dict[int, dict[str, object]] | None,
        recent_lost: bool,
    ) -> bool:
        """Allow long-lost reentry when one clean candidate is repeatedly consistent.

        This is deliberately not a plain threshold drop. It only applies after the
        target has been lost beyond the recent rebind window, and it requires the
        candidate to be spatially plausible, appearance-compatible, and high quality.
        """
        if recent_lost or not self.ever_locked:
            return False
        if candidate_context is None:
            return False
        ctx = candidate_context.get(int(best_track_id), {})
        if not ctx:
            return False
        reasons = set(ctx.get("quality_reasons", []) or [])
        if "height_spike" in reasons:
            return False

        appearance = float(ctx.get("appearance_score", best_score) or 0.0)
        spatial = float(ctx.get("spatial_score", 0.0) or 0.0)
        quality = float(ctx.get("quality_score", 0.0) or 0.0)
        effective = float(ctx.get("effective_score", best_score) or best_score)
        appearance_margin = self._candidate_appearance_margin(
            int(best_track_id),
            appearance,
            candidate_context,
        )

        spatial_reentry_clean = not bool(ctx.get("merged_suspicious", False)) and "track_overlap" not in reasons
        if (
            spatial_reentry_clean
            and effective >= self.spatial_reentry_confirm_thresh
            and appearance >= self.spatial_reentry_appearance_thresh
            and self._appearance_margin_supported(
                appearance_margin,
                self.spatial_reentry_appearance_margin_thresh,
            )
            and spatial >= self.spatial_reentry_spatial_thresh
            and quality >= self.spatial_reentry_quality_thresh
        ):
            return True

        appearance_led_reentry = (
            self.lost_age >= self.appearance_reentry_min_lost_age
            and effective >= self.spatial_reentry_confirm_thresh
            and effective >= self.appearance_reentry_confirm_thresh
            and appearance >= self.appearance_reentry_appearance_thresh
            and self._appearance_margin_supported(
                appearance_margin,
                self.appearance_reentry_appearance_margin_thresh,
            )
            and spatial >= self.appearance_reentry_spatial_floor
            and quality >= self.appearance_reentry_quality_thresh
            and (not bool(ctx.get("merged_suspicious", False)) or reasons <= {"track_overlap"})
        )
        if appearance_led_reentry:
            return True

        # Edge/partial-body crops can be marked low-quality in orchard footage
        # even when ReID appearance is unambiguous. Allow those to relock the
        # target, but the runtime probation layer suppresses anchor/feature-bank
        # updates until subsequent clean frames confirm the reentry.
        strong_appearance_partial_reentry = (
            self.lost_age >= self.recent_rebind_window
            and effective >= self.appearance_reentry_confirm_thresh
            and appearance >= self.appearance_reentry_strong_appearance_thresh
            and self._appearance_margin_supported(
                appearance_margin,
                self.appearance_reentry_appearance_margin_thresh,
            )
            and spatial >= self.appearance_reentry_spatial_floor
            and quality >= 0.08
            and not ({"height_spike"} & reasons)
        )
        return bool(strong_appearance_partial_reentry)

    def _candidate_appearance_margin(
        self,
        best_track_id: int,
        best_appearance: float,
        candidate_context: dict[int, dict[str, object]] | None,
    ) -> float | None:
        if not candidate_context:
            return None
        alternatives: list[float] = []
        for track_id, ctx in candidate_context.items():
            if int(track_id) == int(best_track_id):
                continue
            quality = float(ctx.get("quality_score", 1.0) or 0.0)
            reasons = set(ctx.get("quality_reasons", []) or [])
            if quality < 0.50 or "invalid_bbox_size" in reasons or "low_quality_score" in reasons:
                continue
            alternatives.append(float(ctx.get("appearance_score", 0.0) or 0.0))
        if not alternatives:
            return None
        return float(best_appearance) - max(alternatives)

    @staticmethod
    def _appearance_margin_supported(margin: float | None, threshold: float) -> bool:
        # If there is only one usable candidate, absolute appearance still gates reentry.
        # If multiple plausible people are present, spatial proximity must not override
        # an ambiguous ReID appearance comparison.
        return margin is None or float(margin) >= float(threshold)

    def _advance_pending(self, track_id: int, best_score: float) -> None:
        if self.pending_track_id == track_id:
            self.pending_streak += 1
            self.pending_score = max(float(self.pending_score or 0.0), float(best_score))
            return
        self.pending_track_id = track_id
        self.pending_score = float(best_score)
        self.pending_streak = 1

    def set_anchor(self, feat):
        self.anchor_feature = np.asarray(feat, dtype=np.float32)

    def maybe_refresh_anchor(self, feat, score):
        if self.anchor_feature is None:
            self.set_anchor(feat)
            return
        if self.reentry_probation_counter > 0:
            self.reentry_probation_counter -= 1
            return
        if score >= self.refresh_thresh:
            feat = np.asarray(feat, dtype=np.float32)
            self.anchor_feature = self.ema_keep * self.anchor_feature + (1.0 - self.ema_keep) * feat

    def init_from_binding(self, frame_index, bbox_xyxy):
        self._clear_pending()
        return TargetState(
            frame_index=frame_index,
            target_locked=False,
            target_identity_id=None,
            target_track_id=None,
            target_bbox_xyxy=bbox_xyxy,
            identity_score=None,
            visibility_state="UNBOUND",
            lost_age=0,
        )

    def passive_update(self, frame_index, track_lookup):
        if self.current_track_id is not None and self.current_track_id in track_lookup:
            tr = track_lookup[self.current_track_id]
            self.lost_age = 0
            self._clear_pending()
            return self._make_state(
                frame_index=frame_index,
                target_locked=True,
                target_track_id=self.current_track_id,
                target_bbox_xyxy=tr.bbox_xyxy,
                identity_score=self.current_score,
                visibility_state="BOUND_VISIBLE",
            )

        self._increment_lost()
        return self._make_state(
            frame_index=frame_index,
            target_locked=False,
            target_track_id=self.current_track_id,
            target_bbox_xyxy=None,
            identity_score=self.current_score,
            visibility_state="BOUND_LOST",
        )

    def _is_competitive_challenger(
        self,
        *,
        best_track_id: int,
        best_score: float,
        current_track_id: int,
        current_score: float,
        candidate_context: dict[int, dict[str, object]] | None,
    ) -> bool:
        if best_track_id == current_track_id:
            return False
        if not candidate_context:
            return False

        best_ctx = candidate_context.get(int(best_track_id), {})
        current_ctx = candidate_context.get(int(current_track_id), {})
        best_reliable = not bool(best_ctx.get("merged_suspicious", False))
        current_suspicious = bool(current_ctx.get("merged_suspicious", False))
        best_spatial = float(best_ctx.get("spatial_score", 0.0) or 0.0)
        current_spatial = float(current_ctx.get("spatial_score", 0.0) or 0.0)
        best_quality = float(best_ctx.get("quality_score", 0.0) or 0.0)
        current_quality = float(current_ctx.get("quality_score", 0.0) or 0.0)
        best_appearance = float(best_ctx.get("appearance_score", best_score) or best_score)
        current_appearance = float(current_ctx.get("appearance_score", current_score) or current_score)

        if best_appearance < self.reject_thresh:
            return False

        score_edge = float(best_score) - float(current_score)
        spatial_edge = best_spatial - current_spatial
        quality_edge = best_quality - current_quality
        appearance_edge = best_appearance - current_appearance

        if not best_reliable and not (spatial_edge >= 0.10 or quality_edge >= 0.16):
            return False
        if appearance_edge >= 0.11 and score_edge >= 0.02 and quality_edge >= -0.05:
            return True
        if current_suspicious and (
            spatial_edge >= 0.12
            or (quality_edge >= 0.12 and spatial_edge >= -0.02)
            or (score_edge >= -0.03 and spatial_edge >= 0.04)
        ):
            return True
        if spatial_edge >= 0.28 and quality_edge >= -0.05 and score_edge >= -0.04:
            return True
        if quality_edge >= 0.28 and spatial_edge >= -0.05 and score_edge >= -0.04:
            return True
        return score_edge >= 0.08 and (spatial_edge >= 0.05 or quality_edge >= 0.05)

    def force_switch(self, frame_index: int, track_id: int, score: float, track_lookup):
        return self._track_state(frame_index, int(track_id), float(score), track_lookup)

    def update_from_scores(self, frame_index, candidate_scores, track_lookup, candidate_context=None):
        if not candidate_scores:
            self._increment_lost()
            return self._make_state(
                frame_index=frame_index,
                target_locked=False,
                target_track_id=self.current_track_id,
                target_bbox_xyxy=None,
                identity_score=self.current_score,
                visibility_state="BOUND_LOST",
            )

        candidate_scores = sorted(candidate_scores, key=lambda x: x[1], reverse=True)
        best_track_id, best_score = candidate_scores[0]
        second_score, margin = self._best_margin(candidate_scores)

        if self.current_track_id is not None:
            current_score = None
            for tid, score in candidate_scores:
                if tid == self.current_track_id:
                    current_score = float(score)
                    break

            # Holding a currently visible short-term track is deliberately easier
            # than re-entering after uncertainty. Once lost_age is non-zero, a
            # stale current_track_id must satisfy the stricter rebind/reentry
            # checks below; otherwise low-confidence wrong tracks can become
            # false BOUND_VISIBLE after occlusion.
            if current_score is not None and self.lost_age == 0 and current_score >= self.hold_thresh:
                competitive_challenger = self._is_competitive_challenger(
                    best_track_id=int(best_track_id),
                    best_score=float(best_score),
                    current_track_id=int(self.current_track_id),
                    current_score=float(current_score),
                    candidate_context=candidate_context,
                )
                if not competitive_challenger:
                    return self._track_state(frame_index, int(self.current_track_id), float(current_score), track_lookup)
                return self._track_state(frame_index, int(best_track_id), float(best_score), track_lookup)

        self.current_score = float(best_score)

        if self.current_track_id is None and not self.ever_locked:
            if self._meets_initial_confirm(float(best_score), second_score, margin):
                return self._track_state(frame_index, best_track_id, float(best_score), track_lookup)

            self._increment_lost()
            visibility = "BOUND_UNCERTAIN" if float(best_score) > self.reject_thresh else "BOUND_LOST"
            return self._make_state(
                frame_index=frame_index,
                target_locked=False,
                target_track_id=None,
                target_bbox_xyxy=None,
                identity_score=float(best_score),
                visibility_state=visibility,
            )

        recent_lost = self.lost_age <= self.recent_rebind_window
        if best_track_id == self.current_track_id and self.current_track_id is not None:
            if self._meets_rebind_confirm(float(best_score), second_score, margin, recent_lost=recent_lost):
                if self._should_immediately_rebind(float(best_score), second_score, margin, recent_lost=recent_lost):
                    return self._track_state(frame_index, best_track_id, float(best_score), track_lookup)

                self._advance_pending(best_track_id, float(best_score))
                if self.pending_streak >= self.rebind_streak:
                    return self._track_state(frame_index, best_track_id, float(self.pending_score or best_score), track_lookup)

                self._increment_lost(clear_pending_on_expire=False)
                return self._make_state(
                    frame_index=frame_index,
                    target_locked=False,
                    target_track_id=self.current_track_id,
                    target_bbox_xyxy=None,
                    identity_score=float(best_score),
                    visibility_state="BOUND_UNCERTAIN",
                )

        if best_track_id != self.current_track_id and self._meets_rebind_confirm(float(best_score), second_score, margin, recent_lost=recent_lost):
            if self._should_immediately_rebind(float(best_score), second_score, margin, recent_lost=recent_lost):
                return self._track_state(frame_index, best_track_id, float(best_score), track_lookup)

            self._advance_pending(best_track_id, float(best_score))
            if self.pending_streak >= self.rebind_streak:
                return self._track_state(frame_index, best_track_id, float(self.pending_score or best_score), track_lookup)

            self._increment_lost(clear_pending_on_expire=False)
            return self._make_state(
                frame_index=frame_index,
                target_locked=False,
                target_track_id=self.current_track_id,
                target_bbox_xyxy=None,
                identity_score=float(best_score),
                visibility_state="BOUND_UNCERTAIN",
            )

        if best_track_id != self.current_track_id and self._meets_spatial_reentry_confirm(
            best_track_id=int(best_track_id),
            best_score=float(best_score),
            candidate_context=candidate_context,
            recent_lost=recent_lost,
        ):
            self._advance_pending(best_track_id, float(best_score))
            if self.pending_streak >= self.spatial_reentry_streak:
                return self._track_state(frame_index, best_track_id, float(self.pending_score or best_score), track_lookup)

            self._increment_lost(clear_pending_on_expire=False)
            return self._make_state(
                frame_index=frame_index,
                target_locked=False,
                target_track_id=self.current_track_id,
                target_bbox_xyxy=None,
                identity_score=float(best_score),
                visibility_state="BOUND_UNCERTAIN",
            )

        self._clear_pending()
        self._increment_lost()
        visibility = "BOUND_UNCERTAIN" if float(best_score) > self.reject_thresh else "BOUND_LOST"
        return self._make_state(
            frame_index=frame_index,
            target_locked=False,
            target_track_id=self.current_track_id,
            target_bbox_xyxy=None,
            identity_score=float(best_score),
            visibility_state=visibility,
        )
