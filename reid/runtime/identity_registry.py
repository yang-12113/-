from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    from .schemas import IdentityTrackRecord, TrackRecord
    from .utils import l2_normalize
except ImportError:
    from schemas import IdentityTrackRecord, TrackRecord
    from utils import l2_normalize


@dataclass
class IdentityEntry:
    identity_id: int
    current_track_id: Optional[int]
    last_seen_frame: int
    last_bbox_xyxy: list[float]
    ema_feature: np.ndarray
    seed_feature: np.ndarray
    recent_feature_bank: list[np.ndarray] = field(default_factory=list)
    keyframe_bank: list[np.ndarray] = field(default_factory=list)
    visibility_state: str = "VISIBLE"


class IdentityRegistry:
    def __init__(
        self,
        *,
        keep_track_thresh: float = 0.55,
        recent_reactivate_window: int = 12,
        recent_reactivate_thresh: float = 0.74,
        recent_margin_thresh: float = 0.04,
        long_lost_reactivate_thresh: float = 0.78,
        single_candidate_reactivate_thresh: float = 0.86,
        identity_max_age: int = 300,
        ema_keep: float = 0.90,
        feature_update_thresh: float = 0.70,
        feature_bank_size: int = 32,
        keyframe_bank_max: int = 16,
        keyframe_distance_thresh: float = 0.15,
    ) -> None:
        self.keep_track_thresh = float(keep_track_thresh)
        self.recent_reactivate_window = int(recent_reactivate_window)
        self.recent_reactivate_thresh = float(recent_reactivate_thresh)
        self.recent_margin_thresh = float(recent_margin_thresh)
        self.long_lost_reactivate_thresh = float(long_lost_reactivate_thresh)
        self.single_candidate_reactivate_thresh = float(single_candidate_reactivate_thresh)
        self.identity_max_age = int(identity_max_age)
        self.ema_keep = float(ema_keep)
        self.feature_update_thresh = float(feature_update_thresh)
        self.feature_bank_size = int(feature_bank_size)
        self.keyframe_bank_max = int(keyframe_bank_max)
        self.keyframe_distance_thresh = float(keyframe_distance_thresh)

        self.identities: dict[int, IdentityEntry] = {}
        self.next_identity_id = 1

    def get_identity(self, identity_id: Optional[int]) -> Optional[IdentityEntry]:
        if identity_id is None:
            return None
        return self.identities.get(int(identity_id))

    def set_seed_feature(self, identity_id: int, feature: np.ndarray) -> None:
        entry = self.identities.get(int(identity_id))
        if entry is None:
            return
        normed = l2_normalize(np.asarray(feature, dtype=np.float32).reshape(1, -1))[0]
        entry.seed_feature = normed
        if not entry.recent_feature_bank:
            entry.recent_feature_bank.append(normed)

    def score_tracks_for_identity(
        self,
        identity_id: Optional[int],
        feature_map: dict[int, np.ndarray],
    ) -> dict[int, float]:
        entry = self.get_identity(identity_id)
        if entry is None:
            return {}
        out: dict[int, float] = {}
        for track_id, feat in feature_map.items():
            out[int(track_id)] = self._appearance_score(entry, feat)
        return out

    def _hold_existing_bindings(
        self,
        frame_index: int,
        track_lookup: dict[int, TrackRecord],
        feature_map: dict[int, np.ndarray],
        track_quality_map: dict[int, dict[str, object]],
        feature_update_suppression_map: dict[tuple[int, int], dict[str, object]],
        assigned_track_ids: set[int],
        assigned_identity_ids: set[int],
        assignment_map: dict[int, dict[str, object]],
        identity_assignments: dict[int, dict[str, object]],
        identity_rows: list[dict[str, object]],
        score_rows: list[dict[str, object]],
        events: list[dict[str, object]],
    ) -> None:
        for identity_id in sorted(self.identities):
            entry = self.identities[identity_id]
            prev_track_id = entry.current_track_id
            if prev_track_id is None or prev_track_id not in track_lookup or prev_track_id not in feature_map:
                entry.current_track_id = None
                continue

            score_components = self._appearance_score_components(entry, feature_map[prev_track_id])
            score = float(score_components["max_score"])
            if score < self.keep_track_thresh or prev_track_id in assigned_track_ids:
                entry.current_track_id = None
                continue

            self._bind_existing(
                entry=entry,
                frame_index=frame_index,
                track=track_lookup[prev_track_id],
                feature=feature_map[prev_track_id],
                score=score,
                allow_feature_update=self._allow_feature_update(
                    entry.identity_id,
                    prev_track_id,
                    track_quality_map,
                    feature_update_suppression_map,
                ),
            )
            payload = {
                "frame_index": frame_index,
                "identity_id": entry.identity_id,
                "track_id": prev_track_id,
                "score": float(score),
                "match_type": "keep",
                "score_components": score_components,
            }
            self._record_assignment(payload, track_lookup[prev_track_id], assignment_map, identity_assignments, identity_rows, score_rows)
            assigned_track_ids.add(prev_track_id)
            assigned_identity_ids.add(entry.identity_id)
            events.append(
                {
                    "frame_index": frame_index,
                    "event_type": "KEEP_TRACK_BIND",
                    "identity_id": entry.identity_id,
                    "track_id": prev_track_id,
                    "score": float(score),
                    "reason": "same short-term track kept active",
                }
            )

    def _reactivate_lost_identities(
        self,
        frame_index: int,
        track_lookup: dict[int, TrackRecord],
        feature_map: dict[int, np.ndarray],
        track_quality_map: dict[int, dict[str, object]],
        feature_update_suppression_map: dict[tuple[int, int], dict[str, object]],
        assigned_track_ids: set[int],
        assigned_identity_ids: set[int],
        assignment_map: dict[int, dict[str, object]],
        identity_assignments: dict[int, dict[str, object]],
        identity_rows: list[dict[str, object]],
        score_rows: list[dict[str, object]],
        events: list[dict[str, object]],
    ) -> None:
        candidate_tracks = [track for track_id, track in track_lookup.items() if track_id not in assigned_track_ids and track_id in feature_map]
        candidate_entries = [
            entry
            for identity_id, entry in sorted(self.identities.items())
            if identity_id not in assigned_identity_ids and frame_index - int(entry.last_seen_frame) <= self.identity_max_age
        ]

        valid_scores_by_track: dict[int, list[tuple[int, float, int]]] = {}
        if candidate_tracks and candidate_entries:
            large_cost = 1e6
            costs = np.full((len(candidate_tracks), len(candidate_entries)), large_cost, dtype=np.float32)

            for row_index, track in enumerate(candidate_tracks):
                track_feat = feature_map[int(track.track_id)]
                for col_index, entry in enumerate(candidate_entries):
                    age = max(0, int(frame_index - entry.last_seen_frame))
                    score = self._appearance_score(entry, track_feat)
                    if score < self._base_reactivate_thresh(age):
                        continue
                    spatial_ok, penalty = self._passes_spatial_gate(entry.last_bbox_xyxy, track.bbox_xyxy, age)
                    if not spatial_ok:
                        continue
                    costs[row_index, col_index] = 1.0 - score + penalty * 0.04
                    valid_scores_by_track.setdefault(int(track.track_id), []).append((entry.identity_id, score, age))

            if np.any(costs < large_cost):
                row_ind, col_ind = linear_sum_assignment(costs)
                for row_index, col_index in zip(row_ind.tolist(), col_ind.tolist()):
                    if costs[row_index, col_index] >= large_cost:
                        continue
                    track = candidate_tracks[row_index]
                    entry = candidate_entries[col_index]
                    track_id = int(track.track_id)
                    if track_id in assigned_track_ids or entry.identity_id in assigned_identity_ids:
                        continue

                    score = next(
                        candidate_score
                        for candidate_identity_id, candidate_score, _candidate_age in valid_scores_by_track.get(track_id, [])
                        if candidate_identity_id == entry.identity_id
                    )
                    age = max(0, int(frame_index - entry.last_seen_frame))
                    score_components = self._appearance_score_components(entry, feature_map[track_id])
                    if age > self.recent_reactivate_window:
                        stable_score = max(
                            float(score_components["seed_score"]),
                            float(score_components["ema_score"]),
                        )
                        if stable_score < max(0.70, self.long_lost_reactivate_thresh - 0.06):
                            events.append(
                                {
                                    "frame_index": frame_index,
                                    "event_type": "IDENTITY_REACTIVATION_REJECTED_RECENT_BANK_ONLY",
                                    "identity_id": entry.identity_id,
                                    "track_id": track_id,
                                    "score": float(score),
                                    "stable_score": float(stable_score),
                                    "score_components": score_components,
                                    "reason": "long-lost reactivation cannot rely only on recent feature-bank max score",
                                }
                            )
                            continue
                    if not self._passes_post_match_checks(track_id, entry.identity_id, score, age, valid_scores_by_track):
                        continue

                    self._bind_existing(
                        entry=entry,
                        frame_index=frame_index,
                        track=track,
                        feature=feature_map[track_id],
                        score=score,
                        allow_feature_update=self._allow_feature_update(
                            entry.identity_id,
                            track_id,
                            track_quality_map,
                            feature_update_suppression_map,
                        ),
                    )
                    match_type = "reactivate_recent" if age <= self.recent_reactivate_window else "reactivate_long"
                    payload = {
                        "frame_index": frame_index,
                        "identity_id": entry.identity_id,
                        "track_id": track_id,
                        "score": float(score),
                        "match_type": match_type,
                        "score_components": score_components,
                    }
                    self._record_assignment(payload, track, assignment_map, identity_assignments, identity_rows, score_rows)
                    assigned_track_ids.add(track_id)
                    assigned_identity_ids.add(entry.identity_id)
                    events.append(
                        {
                            "frame_index": frame_index,
                            "event_type": "IDENTITY_REACTIVATED",
                            "identity_id": entry.identity_id,
                            "track_id": track_id,
                            "score": float(score),
                            "reason": match_type,
                        }
                    )

    def _create_new_identities(
        self,
        frame_index: int,
        track_lookup: dict[int, TrackRecord],
        feature_map: dict[int, np.ndarray],
        assigned_track_ids: set[int],
        assigned_identity_ids: set[int],
        assignment_map: dict[int, dict[str, object]],
        identity_assignments: dict[int, dict[str, object]],
        identity_rows: list[dict[str, object]],
        score_rows: list[dict[str, object]],
        events: list[dict[str, object]],
    ) -> None:
        for track in track_lookup.values():
            track_id = int(track.track_id)
            if track_id in assigned_track_ids:
                continue
            if track_id not in feature_map:
                continue
            identity_id = self._create_identity(frame_index, track, feature_map[track_id])
            payload = {
                "frame_index": frame_index,
                "identity_id": identity_id,
                "track_id": track_id,
                "score": 1.0,
                "match_type": "new",
            }
            self._record_assignment(payload, track, assignment_map, identity_assignments, identity_rows, score_rows)
            assigned_track_ids.add(track_id)
            assigned_identity_ids.add(identity_id)
            events.append(
                {
                    "frame_index": frame_index,
                    "event_type": "NEW_IDENTITY",
                    "identity_id": identity_id,
                    "track_id": track_id,
                    "score": 1.0,
                    "reason": "no eligible identity match",
                }
            )

    def _retire_stale(
        self,
        frame_index: int,
        assigned_identity_ids: set[int],
    ) -> None:
        for identity_id, entry in self.identities.items():
            if identity_id in assigned_identity_ids:
                continue
            entry.current_track_id = None
            age = max(0, int(frame_index - entry.last_seen_frame))
            entry.visibility_state = "RETIRED" if age > self.identity_max_age else "LOST"

    def update(
        self,
        frame_index: int,
        tracks: list[TrackRecord],
        feature_map: dict[int, np.ndarray],
        track_quality_map: Optional[dict[int, dict[str, object]]] = None,
        feature_update_suppression_map: Optional[dict[tuple[int, int], dict[str, object]]] = None,
    ) -> dict[str, object]:
        track_quality_map = track_quality_map or {}
        feature_update_suppression_map = feature_update_suppression_map or {}
        track_lookup = {int(track.track_id): track for track in tracks}
        for track in tracks:
            track.identity_id = None

        assignment_map: dict[int, dict[str, object]] = {}
        identity_assignments: dict[int, dict[str, object]] = {}
        identity_rows: list[dict[str, object]] = []
        score_rows: list[dict[str, object]] = []
        events: list[dict[str, object]] = []

        assigned_track_ids: set[int] = set()
        assigned_identity_ids: set[int] = set()

        # Phase 1: Keep-track binding
        self._hold_existing_bindings(
            frame_index, track_lookup, feature_map,
            track_quality_map, feature_update_suppression_map,
            assigned_track_ids, assigned_identity_ids,
            assignment_map, identity_assignments, identity_rows, score_rows, events,
        )

        # Phase 2: Reactivation via Hungarian matching
        self._reactivate_lost_identities(
            frame_index, track_lookup, feature_map,
            track_quality_map, feature_update_suppression_map,
            assigned_track_ids, assigned_identity_ids,
            assignment_map, identity_assignments, identity_rows, score_rows, events,
        )

        # Phase 3: New identity creation for unmatched tracks
        self._create_new_identities(
            frame_index, track_lookup, feature_map,
            assigned_track_ids, assigned_identity_ids,
            assignment_map, identity_assignments, identity_rows, score_rows, events,
        )

        # Phase 4: Mark unassigned identities LOST/RETIRED
        self._retire_stale(frame_index, assigned_identity_ids)

        return {
            "track_assignments": assignment_map,
            "identity_assignments": identity_assignments,
            "identity_rows": identity_rows,
            "score_rows": score_rows,
            "events": events,
        }

    def _record_assignment(
        self,
        payload: dict[str, object],
        track: TrackRecord,
        assignment_map: dict[int, dict[str, object]],
        identity_assignments: dict[int, dict[str, object]],
        identity_rows: list[dict[str, object]],
        score_rows: list[dict[str, object]],
    ) -> None:
        track.identity_id = int(payload["identity_id"])
        assignment_map[int(track.track_id)] = payload
        identity_assignments[int(payload["identity_id"])] = payload

        identity_row = IdentityTrackRecord(
            frame_index=int(payload["frame_index"]),
            identity_id=int(payload["identity_id"]),
            track_id=int(track.track_id),
            bbox_xyxy=list(track.bbox_xyxy),
            identity_score=float(payload["score"]),
            visibility_state="VISIBLE",
        )
        identity_rows.append(identity_row.__dict__)
        score_rows.append(
            {
                "frame_index": int(payload["frame_index"]),
                "identity_id": int(payload["identity_id"]),
                "track_id": int(track.track_id),
                "score": float(payload["score"]),
                "score_components": payload.get("score_components", {}),
                "bbox_xyxy": list(track.bbox_xyxy),
                "match_type": payload["match_type"],
            }
        )

    def _create_identity(self, frame_index: int, track: TrackRecord, feature: np.ndarray) -> int:
        normed = l2_normalize(np.asarray(feature, dtype=np.float32).reshape(1, -1))[0]
        identity_id = int(self.next_identity_id)
        self.next_identity_id += 1
        self.identities[identity_id] = IdentityEntry(
            identity_id=identity_id,
            current_track_id=int(track.track_id),
            last_seen_frame=int(frame_index),
            last_bbox_xyxy=list(track.bbox_xyxy),
            ema_feature=normed.copy(),
            seed_feature=normed.copy(),
            recent_feature_bank=[normed.copy()],
            keyframe_bank=[normed.copy()],
            visibility_state="VISIBLE",
        )
        track.identity_id = identity_id
        return identity_id

    def _bind_existing(
        self,
        *,
        entry: IdentityEntry,
        frame_index: int,
        track: TrackRecord,
        feature: np.ndarray,
        score: float,
        allow_feature_update: bool = True,
    ) -> None:
        entry.current_track_id = int(track.track_id)
        entry.last_seen_frame = int(frame_index)
        entry.last_bbox_xyxy = list(track.bbox_xyxy)
        entry.visibility_state = "VISIBLE"
        track.identity_id = entry.identity_id

        if not allow_feature_update or float(score) < self.feature_update_thresh:
            return
        normed = l2_normalize(np.asarray(feature, dtype=np.float32).reshape(1, -1))[0]
        entry.ema_feature = l2_normalize(
            (self.ema_keep * entry.ema_feature + (1.0 - self.ema_keep) * normed).reshape(1, -1)
        )[0]
        entry.recent_feature_bank.append(normed.copy())
        if len(entry.recent_feature_bank) > self.feature_bank_size:
            entry.recent_feature_bank = entry.recent_feature_bank[-self.feature_bank_size :]
        # Keyframe bank: store diverse snapshots far from current EMA
        cosine_dist = 1.0 - float(np.dot(normed, entry.ema_feature))
        if cosine_dist > self.keyframe_distance_thresh:
            entry.keyframe_bank.append(normed.copy())
        while len(entry.keyframe_bank) > self.keyframe_bank_max:
            sims = [float(np.dot(kf, entry.ema_feature)) for kf in entry.keyframe_bank]
            entry.keyframe_bank.pop(int(np.argmax(sims)))

    def _appearance_score(self, entry: IdentityEntry, feature: np.ndarray) -> float:
        return float(self._appearance_score_components(entry, feature)["max_score"])

    def _appearance_score_components(self, entry: IdentityEntry, feature: np.ndarray) -> dict[str, float]:
        normed = l2_normalize(np.asarray(feature, dtype=np.float32).reshape(1, -1))[0]
        seed_score = float(np.dot(normed, entry.seed_feature))
        ema_score = float(np.dot(normed, entry.ema_feature))
        recent_scores = []
        for bank_feature in entry.recent_feature_bank:
            recent_scores.append(float(np.dot(normed, bank_feature)))
        recent_bank_score = max(recent_scores) if recent_scores else float("-inf")
        keyframe_scores = [float(np.dot(normed, kf)) for kf in entry.keyframe_bank]
        keyframe_bank_score = max(keyframe_scores) if keyframe_scores else float("-inf")
        return {
            "seed_score": float(seed_score),
            "ema_score": float(ema_score),
            "recent_bank_score": float(recent_bank_score if recent_scores else 0.0),
            "keyframe_bank_score": float(keyframe_bank_score if keyframe_scores else 0.0),
            "max_score": float(max([seed_score, ema_score] + recent_scores + keyframe_scores)),
        }

    def _allow_feature_update(
        self,
        identity_id: int,
        track_id: int,
        track_quality_map: dict[int, dict[str, object]],
        feature_update_suppression_map: dict[tuple[int, int], dict[str, object]],
    ) -> bool:
        if (int(identity_id), int(track_id)) in feature_update_suppression_map or (0, int(track_id)) in feature_update_suppression_map:
            return False
        quality = track_quality_map.get(int(track_id), {})
        if bool(quality.get("merged_suspicious", False)):
            return False
        quality_score = quality.get("quality_score")
        if quality_score is not None and float(quality_score) < 0.65:
            return False
        return True

    def _base_reactivate_thresh(self, age: int) -> float:
        if age <= self.recent_reactivate_window:
            return self.recent_reactivate_thresh
        return self.long_lost_reactivate_thresh

    def _passes_post_match_checks(
        self,
        track_id: int,
        chosen_identity_id: int,
        chosen_score: float,
        age: int,
        valid_scores_by_track: dict[int, list[tuple[int, float, int]]],
    ) -> bool:
        candidates = sorted(valid_scores_by_track.get(int(track_id), []), key=lambda item: item[1], reverse=True)
        if not candidates:
            return False

        if len(candidates) == 1:
            if age <= self.recent_reactivate_window:
                return float(chosen_score) >= self.recent_reactivate_thresh
            return float(chosen_score) >= self.single_candidate_reactivate_thresh

        second_score = next(
            (score for identity_id, score, _age in candidates if int(identity_id) != int(chosen_identity_id)),
            None,
        )
        if second_score is None:
            if age <= self.recent_reactivate_window:
                return float(chosen_score) >= self.recent_reactivate_thresh
            return float(chosen_score) >= self.single_candidate_reactivate_thresh
        if age <= self.recent_reactivate_window:
            return float(chosen_score - second_score) >= self.recent_margin_thresh
        long_lost_margin = max(self.recent_margin_thresh, 0.08)
        return float(chosen_score - second_score) >= long_lost_margin or float(chosen_score) >= self.single_candidate_reactivate_thresh

    def _passes_spatial_gate(
        self,
        last_bbox_xyxy: list[float],
        current_bbox_xyxy: list[float],
        age: int,
    ) -> tuple[bool, float]:
        prev_center = self._bbox_center(last_bbox_xyxy)
        curr_center = self._bbox_center(current_bbox_xyxy)
        prev_w, prev_h = self._bbox_size(last_bbox_xyxy)
        curr_w, curr_h = self._bbox_size(current_bbox_xyxy)

        max_dim = max(1.0, prev_w, prev_h, curr_w, curr_h)
        max_dist = max_dim * (2.0 + 0.35 * min(age, 20))
        dist = math.hypot(curr_center[0] - prev_center[0], curr_center[1] - prev_center[1])
        if dist > max_dist:
            return False, 1.0

        min_size_ratio = 0.15 if age > self.recent_reactivate_window else 0.25
        width_ratio = min(prev_w, curr_w) / max(prev_w, curr_w) if prev_w > 0.0 and curr_w > 0.0 else 0.0
        height_ratio = min(prev_h, curr_h) / max(prev_h, curr_h) if prev_h > 0.0 and curr_h > 0.0 else 0.0
        size_ratio = min(width_ratio, height_ratio)
        if size_ratio < min_size_ratio:
            return False, 1.0

        return True, min(1.0, dist / max_dist)

    def _bbox_center(self, bbox_xyxy: list[float]) -> tuple[float, float]:
        return ((float(bbox_xyxy[0]) + float(bbox_xyxy[2])) * 0.5, (float(bbox_xyxy[1]) + float(bbox_xyxy[3])) * 0.5)

    def _bbox_size(self, bbox_xyxy: list[float]) -> tuple[float, float]:
        return (max(0.0, float(bbox_xyxy[2]) - float(bbox_xyxy[0])), max(0.0, float(bbox_xyxy[3]) - float(bbox_xyxy[1])))
