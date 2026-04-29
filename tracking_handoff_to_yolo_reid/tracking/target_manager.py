"""Designated fruit-farmer target manager."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .reid_adapter import cosine_similarity, validate_embedding
from .target_state import TargetState


class TargetManager:
    def __init__(
        self,
        source: str,
        selection_mode: str = "largest_bbox",
        initial_track_id: Optional[int] = None,
        max_lost_frames: int = 30,
        max_extrapolate_frames: int = 10,
        reid_enabled: bool = True,
        reid_similarity_threshold: float = 0.6,
        embedding_bank_size: int = 20,
        reid_max_center_jump_ratio: Optional[float] = None,
        reid_max_center_jump_px: Optional[float] = None,
        reid_far_jump_min_score: Optional[float] = None,
        reid_min_area_ratio: Optional[float] = None,
        reid_max_area_ratio: Optional[float] = None,
    ) -> None:
        self.source = source
        self.selection_mode = selection_mode
        self.initial_track_id = None if initial_track_id is None else int(initial_track_id)
        self.max_lost_frames = int(max_lost_frames)
        self.max_extrapolate_frames = int(max_extrapolate_frames)
        self.reid_enabled = bool(reid_enabled)
        self.reid_similarity_threshold = float(reid_similarity_threshold)
        self.embedding_bank_size = int(embedding_bank_size)
        self.reid_max_center_jump_ratio = (
            None if reid_max_center_jump_ratio is None else float(reid_max_center_jump_ratio)
        )
        self.reid_max_center_jump_px = None if reid_max_center_jump_px is None else float(reid_max_center_jump_px)
        self.reid_far_jump_min_score = (
            float(reid_similarity_threshold) if reid_far_jump_min_score is None else float(reid_far_jump_min_score)
        )
        self.reid_min_area_ratio = None if reid_min_area_ratio is None else float(reid_min_area_ratio)
        self.reid_max_area_ratio = None if reid_max_area_ratio is None else float(reid_max_area_ratio)

        self.target_id: Optional[int] = None
        self.current_track_id: Optional[int] = None
        self.history: List[Tuple[int, List[float]]] = []
        self.velocity: Optional[List[float]] = None
        self.embedding_bank: List[np.ndarray] = []
        self.lost_frames = 0

    def update(self, frame_id: int, timestamp: float, tracks: Iterable[Dict]) -> Dict:
        tracks = list(tracks)

        if self.target_id is None:
            selected = self._select_initial_track(tracks)
            if selected is None:
                return self._make_state(timestamp, frame_id, False, None, "lost", 0.0, None).to_dict()
            self.target_id = 1
            self.current_track_id = int(selected["track_id"])
            self.lost_frames = 0
            self._remember(frame_id, selected)
            return self._make_state_from_track(timestamp, frame_id, selected, "tracking", None).to_dict()

        direct = self._find_track_by_id(tracks, self.current_track_id)
        if direct is not None:
            self.lost_frames = 0
            self._remember(frame_id, direct)
            return self._make_state_from_track(timestamp, frame_id, direct, "tracking", None).to_dict()

        reidentified, reid_score = self._find_reidentified_track(tracks)
        if reidentified is not None:
            self.current_track_id = int(reidentified["track_id"])
            self.lost_frames = 0
            self._remember(frame_id, reidentified)
            return self._make_state_from_track(timestamp, frame_id, reidentified, "reidentified", reid_score).to_dict()

        self.lost_frames += 1
        if not self.history or self.lost_frames > self.max_lost_frames:
            return self._make_state(timestamp, frame_id, False, None, "lost", 0.0, None).to_dict()

        if self.lost_frames == 1:
            return self._make_state(timestamp, frame_id, True, self.history[-1][1], "occluded", 0.0, None).to_dict()

        if self.lost_frames <= self.max_extrapolate_frames:
            predicted = self._predict_bbox(frame_id)
            if predicted is not None:
                return self._make_state(timestamp, frame_id, True, predicted, "extrapolated", 0.0, None).to_dict()

        return self._make_state(timestamp, frame_id, False, None, "lost", 0.0, None).to_dict()

    def _select_initial_track(self, tracks: List[Dict]) -> Optional[Dict]:
        if not tracks:
            return None
        if self.selection_mode == "initial_track_id" and self.initial_track_id is not None:
            return self._find_track_by_id(tracks, self.initial_track_id)
        return max(tracks, key=lambda track: _bbox_area(track["bbox"]))

    def _find_track_by_id(self, tracks: List[Dict], track_id: Optional[int]) -> Optional[Dict]:
        if track_id is None:
            return None
        for track in tracks:
            if int(track["track_id"]) == int(track_id):
                return track
        return None

    def _find_reidentified_track(self, tracks: List[Dict]) -> Tuple[Optional[Dict], Optional[float]]:
        if not self.reid_enabled or not self.embedding_bank:
            return None, None
        best_track = None
        best_score = -1.0
        expected_dim = self.embedding_bank[0].size
        for track in tracks:
            embedding = track.get("embedding")
            if embedding is None:
                continue
            embedding = validate_embedding(embedding, expected_dim=expected_dim)
            score = max(cosine_similarity(embedding, stored) for stored in self.embedding_bank)
            if score > best_score and self._passes_reid_motion_gate(track, score):
                best_track = track
                best_score = score
        if best_track is not None and best_score >= self.reid_similarity_threshold:
            return best_track, float(best_score)
        return None, None

    def _passes_reid_motion_gate(self, track: Dict, score: float) -> bool:
        """Reject weak ReID matches that make physically implausible jumps.

        This is disabled unless the corresponding config fields are set. It
        does not change direct track holding; it only prevents low-confidence
        re-identification from jumping to a distant person while preserving
        the existing target_state schema.
        """
        if not self.history:
            return True
        previous_bbox = self.history[-1][1]
        bbox = [float(value) for value in track["bbox"]]
        previous_center = np.asarray(_bbox_center(previous_bbox), dtype=np.float32)
        current_center = np.asarray(_bbox_center(bbox), dtype=np.float32)
        center_jump = float(np.linalg.norm(current_center - previous_center))

        previous_area = max(_bbox_area(previous_bbox), 1.0)
        current_area = max(_bbox_area(bbox), 1.0)
        area_ratio = current_area / previous_area

        weak_far_match = float(score) < self.reid_far_jump_min_score
        if not weak_far_match:
            return True

        if self.reid_max_center_jump_px is not None and center_jump > self.reid_max_center_jump_px:
            return False

        if self.reid_max_center_jump_ratio is not None:
            x1, y1, x2, y2 = [float(value) for value in previous_bbox]
            previous_diag = max(1.0, float(np.hypot(x2 - x1, y2 - y1)))
            if center_jump > previous_diag * self.reid_max_center_jump_ratio:
                return False

        if self.reid_min_area_ratio is not None and area_ratio < self.reid_min_area_ratio:
            return False
        if self.reid_max_area_ratio is not None and area_ratio > self.reid_max_area_ratio:
            return False

        return True

    def _remember(self, frame_id: int, track: Dict) -> None:
        bbox = [float(value) for value in track["bbox"]]
        if self.history:
            previous_frame_id, previous_bbox = self.history[-1]
            frame_delta = max(1, int(frame_id) - int(previous_frame_id))
            self.velocity = [
                (current - previous) / float(frame_delta)
                for current, previous in zip(bbox, previous_bbox)
            ]
        self.history.append((int(frame_id), bbox))
        self.history = self.history[-30:]

        embedding = track.get("embedding")
        if embedding is not None:
            expected_dim = self.embedding_bank[0].size if self.embedding_bank else None
            self.embedding_bank.append(validate_embedding(embedding, expected_dim=expected_dim))
            self.embedding_bank = self.embedding_bank[-self.embedding_bank_size :]

    def _predict_bbox(self, frame_id: int) -> Optional[List[float]]:
        if not self.history:
            return None
        last_frame_id, last_bbox = self.history[-1]
        if self.velocity is None:
            return list(last_bbox)
        delta = max(1, int(frame_id) - int(last_frame_id))
        return [value + velocity * delta for value, velocity in zip(last_bbox, self.velocity)]

    def _make_state_from_track(
        self,
        timestamp: float,
        frame_id: int,
        track: Dict,
        state: str,
        reid_score: Optional[float],
    ) -> TargetState:
        return self._make_state(
            timestamp,
            frame_id,
            True,
            track["bbox"],
            state,
            float(track.get("score", 0.0)),
            reid_score,
        )

    def _make_state(
        self,
        timestamp: float,
        frame_id: int,
        valid: bool,
        bbox: Optional[Sequence[float]],
        state: str,
        confidence: float,
        reid_score: Optional[float],
    ) -> TargetState:
        bbox_values = None if bbox is None else [round(float(value), 3) for value in bbox]
        center = None if bbox_values is None else [round(value, 3) for value in _bbox_center(bbox_values)]
        area = None if bbox_values is None else round(_bbox_area(bbox_values), 3)
        return TargetState(
            timestamp=float(timestamp),
            frame_id=int(frame_id),
            valid=bool(valid),
            target_id=self.target_id,
            bbox=bbox_values,
            center=center,
            area=area,
            confidence=round(float(confidence), 4) if valid else 0.0,
            state=state,
            lost_frames=int(self.lost_frames),
            source=self.source,
            reid_score=None if reid_score is None else round(float(reid_score), 4),
        )


def _bbox_area(bbox: Sequence[float]) -> float:
    x1, y1, x2, y2 = [float(value) for value in bbox]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _bbox_center(bbox: Sequence[float]) -> List[float]:
    x1, y1, x2, y2 = [float(value) for value in bbox]
    return [(x1 + x2) / 2.0, (y1 + y2) / 2.0]
