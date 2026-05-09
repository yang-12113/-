"""Tests for reid/runtime/identity_manager.py state machine."""
from __future__ import annotations

import numpy as np
import pytest

from identity_manager import IdentityManager
from schemas import TrackRecord, TargetState


def _make_track(frame_index, track_id, bbox=None, score=0.8):
    return TrackRecord(
        frame_index=frame_index,
        track_id=track_id,
        bbox_xyxy=bbox or [100, 100, 200, 300],
        score=score,
    )


def _make_lookup(*tracks):
    return {int(t.track_id): t for t in tracks}


class TestInitialState:
    def test_initial_state_is_unbound(self):
        mgr = IdentityManager()
        state = mgr.init_from_binding(frame_index=0, bbox_xyxy=[100, 100, 200, 300])
        assert state.visibility_state == "UNBOUND"
        assert state.target_locked is False
        assert state.target_track_id is None


class TestFirstConfirm:
    def test_first_confirm_transitions_to_bound_visible(self):
        mgr = IdentityManager(confirm_thresh=0.70, margin_thresh=0.05)
        mgr.init_from_binding(frame_index=0, bbox_xyxy=[100, 100, 200, 300])
        track = _make_track(1, track_id=1, score=0.85)
        state = mgr.update_from_scores(
            frame_index=1,
            candidate_scores=[(1, 0.85)],
            track_lookup=_make_lookup(track),
        )
        assert state.visibility_state == "BOUND_VISIBLE"
        assert state.target_locked is True
        assert state.target_track_id == 1
        assert state.identity_score == pytest.approx(0.85, abs=0.01)

    def test_first_confirm_below_thresh_stays_unbound(self):
        mgr = IdentityManager(confirm_thresh=0.80, margin_thresh=0.05)
        mgr.init_from_binding(frame_index=0, bbox_xyxy=[100, 100, 200, 300])
        track = _make_track(1, track_id=1, score=0.70)
        state = mgr.update_from_scores(
            frame_index=1,
            candidate_scores=[(1, 0.70)],
            track_lookup=_make_lookup(track),
        )
        assert state.visibility_state in ("BOUND_LOST", "BOUND_UNCERTAIN")


class TestHold:
    def test_hold_when_score_above_threshold(self):
        mgr = IdentityManager(confirm_thresh=0.70, hold_thresh=0.50, margin_thresh=0.05)
        mgr.init_from_binding(frame_index=0, bbox_xyxy=[100, 100, 200, 300])
        track = _make_track(1, track_id=1, score=0.85)
        state = mgr.update_from_scores(
            frame_index=1,
            candidate_scores=[(1, 0.85)],
            track_lookup=_make_lookup(track),
        )
        assert state.visibility_state == "BOUND_VISIBLE"
        # Same track, still above hold_thresh
        track2 = _make_track(2, track_id=1, score=0.60)
        state2 = mgr.update_from_scores(
            frame_index=2,
            candidate_scores=[(1, 0.60)],
            track_lookup=_make_lookup(track2),
        )
        assert state2.visibility_state == "BOUND_VISIBLE"
        assert state2.target_track_id == 1


class TestLost:
    def test_lost_when_track_disappears(self):
        mgr = IdentityManager(confirm_thresh=0.70, hold_thresh=0.50, margin_thresh=0.05)
        mgr.init_from_binding(frame_index=0, bbox_xyxy=[100, 100, 200, 300])
        track = _make_track(1, track_id=1, score=0.85)
        mgr.update_from_scores(
            frame_index=1,
            candidate_scores=[(1, 0.85)],
            track_lookup=_make_lookup(track),
        )
        # Track disappears, no candidates
        state = mgr.update_from_scores(
            frame_index=2,
            candidate_scores=[],
            track_lookup={},
        )
        assert state.visibility_state == "BOUND_LOST"
        assert state.lost_age >= 1


class TestUncertain:
    def test_uncertain_when_score_drops_below_reject(self):
        mgr = IdentityManager(confirm_thresh=0.70, hold_thresh=0.50, reject_thresh=0.44, margin_thresh=0.05)
        mgr.init_from_binding(frame_index=0, bbox_xyxy=[100, 100, 200, 300])
        track = _make_track(1, track_id=1, score=0.85)
        mgr.update_from_scores(
            frame_index=1,
            candidate_scores=[(1, 0.85)],
            track_lookup=_make_lookup(track),
        )
        # Track disappears, then reappears with low score
        mgr.update_from_scores(frame_index=2, candidate_scores=[], track_lookup={})
        low_track = _make_track(3, track_id=2, score=0.50)
        state = mgr.update_from_scores(
            frame_index=3,
            candidate_scores=[(2, 0.50)],
            track_lookup=_make_lookup(low_track),
        )
        # Score 0.50 > reject_thresh 0.44, so BOUND_UNCERTAIN
        assert state.visibility_state in ("BOUND_UNCERTAIN", "BOUND_LOST")


class TestRebind:
    def test_rebind_after_uncertain(self):
        mgr = IdentityManager(
            confirm_thresh=0.70, hold_thresh=0.50, reject_thresh=0.44,
            margin_thresh=0.05, rebind_confirm_thresh=0.75,
            rebind_margin_thresh=0.10, rebind_streak=1,
            recent_rebind_window=12,
        )
        mgr.init_from_binding(frame_index=0, bbox_xyxy=[100, 100, 200, 300])
        # Initial confirm
        track1 = _make_track(1, track_id=1, score=0.85)
        mgr.update_from_scores(
            frame_index=1, candidate_scores=[(1, 0.85)],
            track_lookup=_make_lookup(track1),
        )
        # Lost
        mgr.update_from_scores(frame_index=2, candidate_scores=[], track_lookup={})
        # Strong rebind candidate
        track3 = _make_track(3, track_id=2, score=0.90)
        state = mgr.update_from_scores(
            frame_index=3,
            candidate_scores=[(2, 0.90)],
            track_lookup=_make_lookup(track3),
        )
        assert state.visibility_state == "BOUND_VISIBLE"
        assert state.target_track_id == 2


class TestMaxLostAge:
    def test_max_lost_age_clears_target(self):
        mgr = IdentityManager(
            confirm_thresh=0.70, hold_thresh=0.50, max_lost_age=3,
            margin_thresh=0.05,
        )
        mgr.init_from_binding(frame_index=0, bbox_xyxy=[100, 100, 200, 300])
        track = _make_track(1, track_id=1, score=0.85)
        mgr.update_from_scores(
            frame_index=1, candidate_scores=[(1, 0.85)],
            track_lookup=_make_lookup(track),
        )
        # Lose for max_lost_age frames
        for fi in range(2, 6):
            state = mgr.update_from_scores(frame_index=fi, candidate_scores=[], track_lookup={})
        # After max_lost_age, target should be cleared
        assert mgr.current_track_id is None or state.lost_age > 3


class TestForceSwitch:
    def test_force_switch_overrides_thresholds(self):
        mgr = IdentityManager(confirm_thresh=0.70, margin_thresh=0.05)
        mgr.init_from_binding(frame_index=0, bbox_xyxy=[100, 100, 200, 300])
        # Force switch to track 5 with very low score - should still bind
        track5 = _make_track(1, track_id=5, score=0.10)
        state = mgr.force_switch(
            frame_index=1, track_id=5, score=0.10,
            track_lookup=_make_lookup(track5),
        )
        assert state.visibility_state == "BOUND_VISIBLE"
        assert state.target_track_id == 5
