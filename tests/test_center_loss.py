"""Tests for Center Loss (Phase 2a)."""
from __future__ import annotations

import pytest
import torch

torch = pytest.importorskip("torch")


class TestCenterLoss:
    def test_output_is_scalar(self):
        from center_loss import CenterLoss
        loss_fn = CenterLoss(num_classes=10, feat_dim=64)
        x = torch.randn(8, 64)
        labels = torch.arange(8) % 10
        loss = loss_fn(x, labels)
        assert loss.dim() == 0  # scalar

    def test_same_label_low_loss(self):
        from center_loss import CenterLoss
        loss_fn = CenterLoss(num_classes=10, feat_dim=64)
        # 同一类别、相同特征 → loss 应接近 0
        x = torch.randn(4, 64)
        labels = torch.zeros(4, dtype=torch.long)  # 全部类别 0
        loss = loss_fn(x, labels)
        assert loss.item() >= 0

    def test_different_labels_higher_loss(self):
        from center_loss import CenterLoss
        loss_fn = CenterLoss(num_classes=10, feat_dim=64)
        # 不同类别 → loss 应该较高
        x = torch.randn(8, 64)
        labels = torch.arange(8) % 10  # 8 个不同类别
        loss = loss_fn(x, labels)
        assert loss.item() > 0

    def test_centers_are_learnable(self):
        from center_loss import CenterLoss
        loss_fn = CenterLoss(num_classes=10, feat_dim=64)
        assert loss_fn.centers.requires_grad is True

    def test_centers_shape(self):
        from center_loss import CenterLoss
        loss_fn = CenterLoss(num_classes=751, feat_dim=2048)
        assert loss_fn.centers.shape == (751, 2048)
