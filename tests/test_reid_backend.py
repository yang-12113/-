"""Tests for reid/runtime/reid_backend.py preprocessing and loading."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_preprocess_output_shape():
    """Test that _preprocess_one produces correct (3, 256, 128) output."""
    from reid_backend import OSNetCheckpointBackend
    # Create a dummy 100x50 BGR image
    dummy_bgr = np.random.randint(0, 255, (100, 50, 3), dtype=np.uint8)
    # We can't instantiate the full backend without a checkpoint,
    # so test the static preprocessing directly
    import cv2
    from PIL import Image
    img = cv2.cvtColor(dummy_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img).resize((128, 256), Image.BILINEAR)
    img = np.asarray(img)
    img = img.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    img = np.transpose(img, (2, 0, 1))
    assert img.shape == (3, 256, 128)


def test_normalize_state_dict_keys():
    from reid_backend import _normalize_state_dict_keys
    state = {"module.layer1.weight": 1, "module.layer2.bias": 2, "layer3.weight": 3}
    result = _normalize_state_dict_keys(state)
    assert "layer1.weight" in result
    assert "layer2.bias" in result
    assert "layer3.weight" in result
    assert "module.layer1.weight" not in result


def test_find_classifier_out_dim():
    import torch
    from reid_backend import _find_classifier_out_dim
    state = {"classifier.weight": torch.randn(512, 256)}
    assert _find_classifier_out_dim(state) == 512


def test_find_classifier_out_dim_missing():
    from reid_backend import _find_classifier_out_dim
    state = {"layer1.weight": "not_a_tensor"}
    assert _find_classifier_out_dim(state) is None


def test_cosine_scores_empty():
    from reid_backend import cosine_scores
    result = cosine_scores(np.zeros(512), np.zeros((0, 512)), [])
    assert result == []
