"""ReID interface owned by the ReID group."""

from __future__ import annotations

import logging
from typing import Optional, Sequence

import numpy as np


LOGGER = logging.getLogger(__name__)


class ReIDAdapter:
    """ReID group should subclass this and implement extract()."""

    def __init__(
        self,
        input_size: Sequence[int] = (256, 128),
        embedding_dim: Optional[int] = None,
        similarity_threshold: float = 0.6,
    ) -> None:
        self.input_size = [int(input_size[0]), int(input_size[1])]
        self.embedding_dim = None if embedding_dim is None else int(embedding_dim)
        self.similarity_threshold = float(similarity_threshold)

    def extract(self, frame: np.ndarray, bbox: Sequence[float]) -> np.ndarray:
        raise NotImplementedError

    def validate(self, embedding: np.ndarray) -> np.ndarray:
        return validate_embedding(embedding, expected_dim=self.embedding_dim)


def validate_embedding(embedding: np.ndarray, expected_dim: Optional[int] = None) -> np.ndarray:
    values = np.asarray(embedding, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError(f"ReID embedding must be 1-D shape [D], got shape={values.shape}.")
    if values.size == 0:
        raise ValueError("ReID embedding is empty.")
    if expected_dim is not None and values.size != int(expected_dim):
        raise ValueError(f"ReID embedding_dim mismatch: expected {expected_dim}, got {values.size}.")

    norm = float(np.linalg.norm(values))
    if norm <= 1e-12:
        raise ValueError("ReID embedding has zero norm and cannot be L2 normalized.")
    if abs(norm - 1.0) > 1e-3:
        LOGGER.warning("ReID embedding was not L2 normalized (norm=%.6f); normalizing in adapter layer.", norm)
        values = values / norm
    return values.astype(np.float32)


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left = validate_embedding(left)
    right = validate_embedding(right, expected_dim=left.size)
    return float(np.dot(left, right))
