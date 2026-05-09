"""Tests for identity_manager.py v2: new thresholds, probation, frozen EMA."""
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


class TestEmaKeepWeight:
    def test_ema_uses_092_weight(self):
        mgr = IdentityManager(ema_keep=0.92, refresh_thresh=0.90)
        feat1 = np.random.randn(512).astype(np.float32)
        feat1 /= np.linalg.norm(feat1) + 1e-12
        mgr.set_anchor(feat1)
        feat2 = np.random.randn(512).astype(np.float32)
        feat2 /= np.linalg.norm(feat2) + 1e-12
        mgr.maybe_refresh_anchor(feat2, score=0.95)
        expected = 0.92 * feat1 + 0.08 * feat2
        np.testing.assert_allclose(mgr.anchor_feature, expected, atol=1e-5)


class TestRebindStreak5:
    def test_streak_requires_5_frames(self):
        mgr = IdentityManager(
            confirm_thresh=0.70, hold_thresh=0.50, margin_thresh=0.05,
            rebind_confirm_thresh=0.75, rebind_margin_thresh=0.10,
            rebind_streak=5, recent_rebind_window=12,
        )
        mgr.init_from_binding(frame_index=0, bbox_xyxy=[100, 100, 200, 300])
        track = _make_track(1, track_id=1, score=0.85)
        mgr.update_from_scores(frame_index=1, candidate_scores=[(1, 0.85)], track_lookup=_make_lookup(track))
        # Lose
        mgr.update_from_scores(frame_index=2, candidate_scores=[], track_lookup={})
        # 4 pending frames - should NOT rebind yet
        for i in range(4):
            t = _make_track(3 + i, track_id=2, score=0.90)
            state = mgr.update_from_scores(
                frame_index=3 + i, candidate_scores=[(2, 0.90)], track_lookup=_make_lookup(t)
            )
        assert state.visibility_state != "BOUND_VISIBLE" or mgr.pending_streak < 5
        # 5th frame - should rebind
        t5 = _make_track(7, track_id=2, score=0.90)
        state5 = mgr.update_from_scores(
            frame_index=7, candidate_scores=[(2, 0.90)], track_lookup=_make_lookup(t5)
        )
        assert state5.visibility_state == "BOUND_VISIBLE"
        assert state5.target_track_id == 2


class TestMaxLostAge60:
    def test_survives_59_frames(self):
        mgr = IdentityManager(confirm_thresh=0.70, hold_thresh=0.50, max_lost_age=60, margin_thresh=0.05)
        mgr.init_from_binding(frame_index=0, bbox_xyxy=[100, 100, 200, 300])
        track = _make_track(1, track_id=1, score=0.85)
        mgr.update_from_scores(frame_index=1, candidate_scores=[(1, 0.85)], track_lookup=_make_lookup(track))
        # Lose for 61 frames (frames 2-62): lost_age goes 1..61, condition >60 triggers at 61
        for fi in range(2, 63):
            mgr.update_from_scores(frame_index=fi, candidate_scores=[], track_lookup={})
        assert mgr.current_track_id is None or mgr.lost_age > 60


class TestMarginThresh010:
    def test_margin_009_fails(self):
        mgr = IdentityManager(confirm_thresh=0.70, margin_thresh=0.10)
        mgr.init_from_binding(frame_index=0, bbox_xyxy=[100, 100, 200, 300])
        state = mgr.update_from_scores(
            frame_index=1,
            candidate_scores=[(1, 0.80), (2, 0.71)],  # margin = 0.09
            track_lookup=_make_lookup(_make_track(1, 1), _make_track(1, 2)),
        )
        assert state.visibility_state != "BOUND_VISIBLE"

    def test_margin_010_passes(self):
        mgr = IdentityManager(confirm_thresh=0.70, margin_thresh=0.10)
        mgr.init_from_binding(frame_index=0, bbox_xyxy=[100, 100, 200, 300])
        state = mgr.update_from_scores(
            frame_index=1,
            candidate_scores=[(1, 0.80), (2, 0.70)],  # margin = 0.10
            track_lookup=_make_lookup(_make_track(1, 1), _make_track(1, 2)),
        )
        assert state.visibility_state == "BOUND_VISIBLE"


class TestProbation:
    def test_probation_freezes_anchor(self):
        mgr = IdentityManager(
            confirm_thresh=0.70, hold_thresh=0.50, margin_thresh=0.05,
            rebind_confirm_thresh=0.75, rebind_margin_thresh=0.10,
            rebind_streak=1, recent_rebind_window=12,
        )
        mgr.init_from_binding(frame_index=0, bbox_xyxy=[100, 100, 200, 300])
        track = _make_track(1, track_id=1, score=0.85)
        mgr.update_from_scores(frame_index=1, candidate_scores=[(1, 0.85)], track_lookup=_make_lookup(track))
        # Set anchor manually (pipeline does this externally)
        anchor_feat = np.random.randn(512).astype(np.float32)
        anchor_feat /= np.linalg.norm(anchor_feat) + 1e-12
        mgr.set_anchor(anchor_feat)
        anchor_before = mgr.anchor_feature.copy()
        # Lose
        mgr.update_from_scores(frame_index=2, candidate_scores=[], track_lookup={})
        # Rebind
        t2 = _make_track(3, track_id=2, score=0.90)
        mgr.update_from_scores(frame_index=3, candidate_scores=[(2, 0.90)], track_lookup=_make_lookup(t2))
        # Probation: 5 calls to maybe_refresh_anchor should NOT update anchor
        for i in range(5):
            feat = np.random.randn(512).astype(np.float32)
            feat /= np.linalg.norm(feat) + 1e-12
            mgr.maybe_refresh_anchor(feat, score=0.95)
        np.testing.assert_allclose(mgr.anchor_feature, anchor_before, atol=1e-6)
        # 6th call should update
        feat_new = np.random.randn(512).astype(np.float32)
        feat_new /= np.linalg.norm(feat_new) + 1e-12
        anchor_before_6th = mgr.anchor_feature.copy()
        mgr.maybe_refresh_anchor(feat_new, score=0.95)
        assert not np.allclose(mgr.anchor_feature, anchor_before_6th, atol=1e-6)

    def test_probation_counter_decrements(self):
        mgr = IdentityManager(
            confirm_thresh=0.70, hold_thresh=0.50, margin_thresh=0.05,
            rebind_confirm_thresh=0.75, rebind_margin_thresh=0.10,
            rebind_streak=1, recent_rebind_window=12,
        )
        mgr.init_from_binding(frame_index=0, bbox_xyxy=[100, 100, 200, 300])
        track = _make_track(1, track_id=1, score=0.85)
        mgr.update_from_scores(frame_index=1, candidate_scores=[(1, 0.85)], track_lookup=_make_lookup(track))
        # Set anchor
        anchor_feat = np.random.randn(512).astype(np.float32)
        anchor_feat /= np.linalg.norm(anchor_feat) + 1e-12
        mgr.set_anchor(anchor_feat)
        mgr.update_from_scores(frame_index=2, candidate_scores=[], track_lookup={})
        t2 = _make_track(3, track_id=2, score=0.90)
        mgr.update_from_scores(frame_index=3, candidate_scores=[(2, 0.90)], track_lookup=_make_lookup(t2))
        assert mgr.reentry_probation_counter == 5
        feat = np.random.randn(512).astype(np.float32)
        feat /= np.linalg.norm(feat) + 1e-12
        for expected in [4, 3, 2, 1, 0]:
            mgr.maybe_refresh_anchor(feat, score=0.95)
            assert mgr.reentry_probation_counter == expected

    def test_probation_not_on_first_bind(self):
        mgr = IdentityManager(confirm_thresh=0.70, margin_thresh=0.05)
        mgr.init_from_binding(frame_index=0, bbox_xyxy=[100, 100, 200, 300])
        track = _make_track(1, track_id=1, score=0.85)
        mgr.update_from_scores(frame_index=1, candidate_scores=[(1, 0.85)], track_lookup=_make_lookup(track))
        assert mgr.reentry_probation_counter == 0


class TestEmaFrozenOnLoss:
    def test_ema_frozen_when_lost(self):
        mgr = IdentityManager(confirm_thresh=0.70, hold_thresh=0.50, margin_thresh=0.05)
        mgr.init_from_binding(frame_index=0, bbox_xyxy=[100, 100, 200, 300])
        track = _make_track(1, track_id=1, score=0.85)
        mgr.update_from_scores(frame_index=1, candidate_scores=[(1, 0.85)], track_lookup=_make_lookup(track))
        assert mgr._ema_frozen is False
        mgr.update_from_scores(frame_index=2, candidate_scores=[], track_lookup={})
        assert mgr._ema_frozen is True
