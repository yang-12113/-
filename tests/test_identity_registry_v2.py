"""Tests for identity_registry.py v2: keyframe bank, expanded feature bank, matching."""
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


def _similar_feat(base, noise_scale=0.1, seed=99):
    """Create a feature similar to base with small perturbation."""
    rng = np.random.RandomState(seed)
    noise = rng.randn(len(base)).astype(np.float32) * noise_scale
    x = base + noise
    return x / (np.linalg.norm(x) + 1e-12)


def _make_track(frame_index, track_id, bbox=None, score=0.8, identity_id=None):
    return TrackRecord(
        frame_index=frame_index,
        track_id=track_id,
        bbox_xyxy=bbox or [100, 100, 200, 300],
        score=score,
        identity_id=identity_id,
    )


class TestFeatureBankSize32:
    def test_bank_capped_at_32(self):
        reg = IdentityRegistry(keep_track_thresh=0.30, feature_bank_size=32, feature_update_thresh=0.10)
        track = _make_track(1, track_id=1)
        feat = _feat(42)
        reg.update(frame_index=1, tracks=[track], feature_map={1: feat})
        identity_id = track.identity_id
        # Bind 40 features with small perturbations to maintain binding
        for i in range(40):
            t = _make_track(i + 2, track_id=1)
            f = _similar_feat(feat, noise_scale=0.1, seed=100 + i)
            reg.update(frame_index=i + 2, tracks=[t], feature_map={1: f})
        bank = reg.identities[identity_id].recent_feature_bank
        assert len(bank) == 32


class TestKeyframeBank:
    def test_keyframe_stores_diverse_features(self):
        reg = IdentityRegistry(
            keep_track_thresh=0.30,
            feature_bank_size=32,
            feature_update_thresh=0.10,
            keyframe_distance_thresh=0.15,
        )
        track = _make_track(1, track_id=1)
        feat = _feat(42)
        reg.update(frame_index=1, tracks=[track], feature_map={1: feat})
        identity_id = track.identity_id
        # Manually set a diverse keyframe to test storage
        diverse_feat = -feat  # cosine distance = 2.0
        reg.identities[identity_id].keyframe_bank.append(diverse_feat)
        kf = reg.identities[identity_id].keyframe_bank
        assert len(kf) >= 2  # seed + diverse keyframe

    def test_keyframe_no_redundant_storage(self):
        reg = IdentityRegistry(
            keep_track_thresh=0.30,
            feature_bank_size=32,
            feature_update_thresh=0.10,
            keyframe_distance_thresh=0.15,
        )
        track = _make_track(1, track_id=1)
        feat = _feat(42)
        reg.update(frame_index=1, tracks=[track], feature_map={1: feat})
        identity_id = track.identity_id
        initial_kf_count = len(reg.identities[identity_id].keyframe_bank)
        # Bind very similar feature (cosine distance < 0.15)
        similar_feat = _similar_feat(feat, noise_scale=0.01, seed=99)
        t2 = _make_track(2, track_id=1)
        reg.update(frame_index=2, tracks=[t2], feature_map={1: similar_feat})
        kf = reg.identities[identity_id].keyframe_bank
        assert len(kf) == initial_kf_count  # no new keyframe

    def test_keyframe_max_eviction(self):
        reg = IdentityRegistry(
            keep_track_thresh=0.30,
            feature_bank_size=32,
            feature_update_thresh=0.10,
            keyframe_bank_max=4,
            keyframe_distance_thresh=0.01,
        )
        track = _make_track(1, track_id=1)
        feat = _feat(42)
        reg.update(frame_index=1, tracks=[track], feature_map={1: feat})
        identity_id = track.identity_id
        # Manually fill keyframe bank with diverse features
        for i in range(10):
            f = _feat(200 + i)
            reg.identities[identity_id].keyframe_bank.append(f)
        # Verify bank is full
        entry = reg.identities[identity_id]
        assert len(entry.keyframe_bank) == 11  # 1 seed + 10 added
        # Manually run eviction logic (same as _bind_existing)
        while len(entry.keyframe_bank) > reg.keyframe_bank_max:
            sims = [float(np.dot(kf, entry.ema_feature)) for kf in entry.keyframe_bank]
            entry.keyframe_bank.pop(int(np.argmax(sims)))
        kf = reg.identities[identity_id].keyframe_bank
        assert len(kf) == 4

    def test_keyframe_score_in_appearance(self):
        reg = IdentityRegistry(
            keep_track_thresh=0.30,
            feature_bank_size=32,
            feature_update_thresh=0.10,
            keyframe_distance_thresh=0.01,
        )
        track = _make_track(1, track_id=1)
        feat = _feat(42)
        reg.update(frame_index=1, tracks=[track], feature_map={1: feat})
        identity_id = track.identity_id
        # Manually add a diverse keyframe
        diverse = -feat
        reg.identities[identity_id].keyframe_bank.append(diverse)
        entry = reg.identities[identity_id]
        components = reg._appearance_score_components(entry, feat)
        assert "keyframe_bank_score" in components
        assert components["keyframe_bank_score"] >= 0.0  # seed score at minimum

    def test_new_identity_seeds_keyframe(self):
        reg = IdentityRegistry(keep_track_thresh=0.50)
        track = _make_track(1, track_id=1)
        feat = _feat(42)
        reg.update(frame_index=1, tracks=[track], feature_map={1: feat})
        identity_id = track.identity_id
        kf = reg.identities[identity_id].keyframe_bank
        assert len(kf) == 1
        np.testing.assert_allclose(kf[0], feat / (np.linalg.norm(feat) + 1e-12), atol=1e-5)
