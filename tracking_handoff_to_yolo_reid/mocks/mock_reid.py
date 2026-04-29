"""Mock ReID for handoff smoke tests only."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from tracking.reid_adapter import ReIDAdapter, validate_embedding


class MockReID(ReIDAdapter):
    def __init__(
        self,
        input_size=(256, 128),
        embedding_dim: int = 512,
        similarity_threshold: float = 0.6,
        seed: int = 20260424,
    ) -> None:
        super().__init__(input_size=input_size, embedding_dim=embedding_dim, similarity_threshold=similarity_threshold)
        self.seed = int(seed)

    def extract(self, frame: np.ndarray, bbox: Sequence[float]) -> np.ndarray:
        _ = frame
        # Deterministic pseudo-random embedding, already L2 normalized.
        bbox_hash = int(sum((index + 1) * round(float(value) * 10.0) for index, value in enumerate(bbox)))
        rng = np.random.default_rng(self.seed + bbox_hash)
        values = rng.standard_normal(int(self.embedding_dim)).astype(np.float32)
        values = values / max(float(np.linalg.norm(values)), 1e-12)
        return validate_embedding(values, expected_dim=self.embedding_dim)
