"""Tests for reid/runtime/identity_registry.py identity management."""
from __future__ import annotations

import numpy as np
import pytest

from identity_registry import IdentityRegistry
from schemas import TrackRecord


def _feat(seed=42, dim=512):
    """Create a random normalized feature vector."""
    rng = np.random.RandomState(seed)
    x = rng.randn(dim).astype(np.float32)
    return x / (np.linalg.norm(x) + 1e-12)


def _make_track(frame_index, track_id, bbox=None, score=0.8, identity_id=None):
    return TrackRecord(
        frame_index=frame_index,
        track_id=track_id,
        bbox_xyxy=bbox or [100, 100, 200, 300],
        score=score,
        identity_id=identity_id,
    )


class TestCreateIdentity:
    def test_new_track_creates_identity(self):
        reg = IdentityRegistry()
        track = _make_track(1, track_id=1)
        feat = _feat(42)
        result = reg.update(
            frame_index=1,
            tracks=[track],
            feature_map={1: feat},
        )
        assert track.identity_id is not None
        assert track.identity_id == 1
        assert 1 in reg.identities
        assert reg.identities[1].current_track_id == 1

    def test_sequential_identity_ids(self):
        reg = IdentityRegistry()
        t1 = _make_track(1, track_id=1)
        t2 = _make_track(1, track_id=2)
        reg.update(frame_index=1, tracks=[t1, t2], feature_map={1: _feat(1), 2: _feat(2)})
        assert t1.identity_id == 1
        assert t2.identity_id == 2


class TestKeepIdentity:
    def test_keep_identity_above_threshold(self):
        reg = IdentityRegistry(keep_track_thresh=0.50)
        track = _make_track(1, track_id=1)
        feat = _feat(42)
        reg.update(frame_index=1, tracks=[track], feature_map={1: feat})
        identity_id = track.identity_id
        # Same track in next frame with same feature (high similarity)
        track2 = _make_track(2, track_id=1)
        reg.update(frame_index=2, tracks=[track2], feature_map={1: feat})
        assert track2.identity_id == identity_id
        assert reg.identities[identity_id].visibility_state == "VISIBLE"


class TestHungarianMatch:
    def test_hungarian_match_reactivates_lost_identity(self):
        reg = IdentityRegistry(
            keep_track_thresh=0.50,
            recent_reactivate_window=12,
            recent_reactivate_thresh=0.60,
            recent_margin_thresh=0.01,
        )
        # Create identity
        t1 = _make_track(1, track_id=1)
        feat = _feat(42)
        reg.update(frame_index=1, tracks=[t1], feature_map={1: feat})
        identity_id = t1.identity_id
        # Track disappears for 2 frames
        reg.update(frame_index=2, tracks=[], feature_map={})
        reg.update(frame_index=3, tracks=[], feature_map={})
        # New track with same feature appears
        t2 = _make_track(4, track_id=2)
        reg.update(frame_index=4, tracks=[t2], feature_map={2: feat})
        # Should match via Hungarian (same feature = high similarity)
        assert t2.identity_id == identity_id


class TestRetireIdentity:
    def test_retire_after_max_age(self):
        reg = IdentityRegistry(keep_track_thresh=0.50, identity_max_age=5)
        t1 = _make_track(1, track_id=1)
        feat = _feat(42)
        reg.update(frame_index=1, tracks=[t1], feature_map={1: feat})
        identity_id = t1.identity_id
        # Lose for more than identity_max_age frames
        for fi in range(2, 10):
            reg.update(frame_index=fi, tracks=[], feature_map={})
        assert reg.identities[identity_id].visibility_state == "RETIRED"


class TestEmaUpdate:
    def test_ema_update_correctness(self):
        reg = IdentityRegistry(keep_track_thresh=0.50, ema_keep=0.90, feature_update_thresh=0.50)
        t1 = _make_track(1, track_id=1)
        feat1 = _feat(42)
        reg.update(frame_index=1, tracks=[t1], feature_map={1: feat1})
        identity_id = t1.identity_id
        ema_before = reg.identities[identity_id].ema_feature.copy()
        # Update with same feature - high similarity triggers keep_track
        t2 = _make_track(2, track_id=1)
        reg.update(frame_index=2, tracks=[t2], feature_map={1: feat1})
        ema_after = reg.identities[identity_id].ema_feature
        # EMA should be close to the original since feature is the same
        expected = 0.90 * ema_before + 0.10 * feat1
        expected = expected / (np.linalg.norm(expected) + 1e-12)
        np.testing.assert_allclose(ema_after, expected, atol=1e-5)


class TestFeatureSuppression:
    def test_suppression_map_blocks_feature_update(self):
        reg = IdentityRegistry(keep_track_thresh=0.50, feature_update_thresh=0.50)
        t1 = _make_track(1, track_id=1)
        feat1 = _feat(42)
        reg.update(frame_index=1, tracks=[t1], feature_map={1: feat1})
        identity_id = t1.identity_id
        ema_before = reg.identities[identity_id].ema_feature.copy()
        # Provide a different feature but suppress update
        feat2 = _feat(99)
        t2 = _make_track(2, track_id=1, score=0.90)
        reg.update(
            frame_index=2, tracks=[t2], feature_map={1: feat2},
            feature_update_suppression_map={(identity_id, 1): {}},
        )
        ema_after = reg.identities[identity_id].ema_feature
        # Feature should NOT have been updated due to suppression
        np.testing.assert_allclose(ema_after, ema_before, atol=1e-6)

    def test_low_quality_blocks_feature_update(self):
        reg = IdentityRegistry(keep_track_thresh=0.50, feature_update_thresh=0.50)
        t1 = _make_track(1, track_id=1)
        feat1 = _feat(42)
        reg.update(frame_index=1, tracks=[t1], feature_map={1: feat1})
        identity_id = t1.identity_id
        ema_before = reg.identities[identity_id].ema_feature.copy()
        # Provide different feature with low quality score
        feat2 = _feat(99)
        t2 = _make_track(2, track_id=1, score=0.90)
        reg.update(
            frame_index=2, tracks=[t2], feature_map={1: feat2},
            track_quality_map={1: {"quality_score": 0.30, "merged_suspicious": False}},
        )
        ema_after = reg.identities[identity_id].ema_feature
        # Feature should NOT have been updated due to low quality
        np.testing.assert_allclose(ema_after, ema_before, atol=1e-6)
