"""Tests for BNNeck + Last Stride=1 (Phase 2a)."""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

torch = pytest.importorskip("torch")


class TestBNNeck:
    def test_output_shape(self):
        from bnnneck import BNNeck
        bn = BNNeck(2048)
        x = torch.randn(8, 2048)
        out = bn(x)
        assert out.shape == (8, 2048)

    def test_bias_requires_grad_false(self):
        from bnnneck import BNNeck
        bn = BNNeck(2048)
        assert bn.bottleneck.bias.requires_grad is False

    def test_weight_requires_grad_true(self):
        from bnnneck import BNNeck
        bn = BNNeck(2048)
        assert bn.bottleneck.weight.requires_grad is True


class TestBNNeckWrapper:
    def _make_dummy_base(self):
        """创建一个简单的 base model 用于测试。"""
        class DummyBase(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 2048, 1)
                self.classifier = nn.Linear(2048, 100)

            def featuremaps(self, x):
                return self.conv(x)
        return DummyBase()

    def test_training_output(self):
        from bnnneck import BNNeckWrapper
        base = self._make_dummy_base()
        wrapper = BNNeckWrapper(base, num_classes=100)
        wrapper.train()
        x = torch.randn(4, 3, 256, 128)
        cls_score, global_feat = wrapper(x)
        assert cls_score.shape == (4, 100)
        assert global_feat.shape == (4, 2048)

    def test_eval_output(self):
        from bnnneck import BNNeckWrapper
        base = self._make_dummy_base()
        wrapper = BNNeckWrapper(base, num_classes=100)
        wrapper.eval()
        x = torch.randn(4, 3, 256, 128)
        feat = wrapper(x)
        assert feat.shape == (4, 2048)

    def test_classifier_no_bias(self):
        from bnnneck import BNNeckWrapper
        base = self._make_dummy_base()
        wrapper = BNNeckWrapper(base, num_classes=100)
        assert wrapper.classifier.bias is None


class TestLastStrideOne:
    def _make_resnet_like(self):
        """创建一个模拟 ResNet layer4 的结构。"""
        class FakeBlock(nn.Module):
            def __init__(self, stride=(2, 2)):
                super().__init__()
                self.conv1 = nn.Conv2d(2048, 2048, 3, stride=stride, padding=1)
                self.conv2 = nn.Conv2d(2048, 2048, 3, padding=1)
                self.downsample = nn.Sequential(
                    nn.Conv2d(2048, 2048, 1, stride=stride),
                    nn.BatchNorm2d(2048),
                )
            def forward(self, x):
                return self.conv2(self.conv1(x))

        class FakeResNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer4 = nn.Sequential(FakeBlock(stride=(2, 2)))
        return FakeResNet()

    def test_stride_changed(self):
        from bnnneck import apply_last_stride_one
        model = self._make_resnet_like()
        # 验证初始 stride 是 2
        assert model.layer4[0].conv1.stride == (2, 2)
        apply_last_stride_one(model)
        # 验证 stride 变为 1
        assert model.layer4[0].conv1.stride == (1, 1)

    def test_downsample_stride_changed(self):
        from bnnneck import apply_last_stride_one
        model = self._make_resnet_like()
        apply_last_stride_one(model)
        assert model.layer4[0].downsample[0].stride == (1, 1)
