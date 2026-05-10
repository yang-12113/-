"""BNNeck + Last Stride=1 for person ReID.

基于 reid-strong-baseline (CVPR 2019):
- BNNeck: GAP 后插入 BatchNorm1d, 分离 softmax 和 triplet 的特征空间
- Last Stride=1: 保持 layer4 的空间分辨率, 提升细粒度特征

论文: "A Bag of Tricks and a Strong Baseline for Deep Person Re-Identification"

BNNeck 原理:
- 训练时: softmax 用 BN 后的 feat, triplet 用 BN 前的 global_feat
- 测试时: 用 BN 后的 feat + cosine 距离
- 效果: 分离分类和度量学习的特征空间, 避免梯度冲突

Last Stride=1 原理:
- 原始 ResNet layer4 stride=2 → 特征图 8x4
- 改为 stride=1 → 特征图 16x8
- GAP 自动处理不同尺寸, 不需要额外修改
- 效果: 保留更多空间信息, 提升遮挡场景表现

Usage:
    model = build_model_with_bnnneck('resnet50_ibn_a', num_classes=751)
    # 训练时
    cls_score, global_feat = model(images)  # softmax用cls_score, triplet用global_feat
    # 测试时
    feat = model(images)  # 2048-dim, 已BN归一化
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BNNeck(nn.Module):
    """BNNeck: BatchNorm1d bottleneck for feature normalization.

    在 GAP 和分类器之间插入 BN, 解耦 softmax 和 triplet 的特征空间。
    """

    def __init__(self, in_features: int = 2048):
        super().__init__()
        self.bottleneck = nn.BatchNorm1d(in_features)
        self.bottleneck.bias.requires_grad_(False)  # 关键: BN bias 冻结为 0
        nn.init.constant_(self.bottleneck.weight, 1)
        nn.init.constant_(self.bottleneck.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bottleneck(x)


class BNNeckWrapper(nn.Module):
    """包装 torchreid 模型, 添加 BNNeck + 可选的分类头。

    训练时返回 (cls_score, global_feat):
        - cls_score: BN 后的分类 logits (用于 softmax loss)
        - global_feat: BN 前的全局特征 (用于 triplet loss / center loss)

    测试时返回 feat:
        - feat: BN 后的 2048-dim 特征 (用于 cosine 距离匹配)

    Args:
        base_model: torchreid 基础模型 (如 resnet50_ibn_a)
        num_classes: 身份数量
        feat_dim: 特征维度 (默认 2048)
    """

    def __init__(self, base_model: nn.Module, num_classes: int, feat_dim: int = 2048):
        super().__init__()
        self.base = base_model
        self.bnnneck = BNNeck(feat_dim)
        self.classifier = nn.Linear(feat_dim, num_classes, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)

    def forward(self, x: torch.Tensor):
        # 从 base model 获取特征图
        if hasattr(self.base, "featuremaps"):
            feat_map = self.base.featuremaps(x)
        else:
            feat_map = self.base(x)

        # GAP → global_feat
        global_feat = F.adaptive_avg_pool2d(feat_map, 1).view(feat_map.size(0), -1)

        if self.training:
            # 训练: softmax 用 BN 后的 feat, triplet 用 global_feat
            feat = self.bnnneck(global_feat)
            cls_score = self.classifier(feat)
            return cls_score, global_feat
        else:
            # 测试: 用 BN 后的 feat
            feat = self.bnnneck(global_feat)
            return feat


def apply_last_stride_one(model: nn.Module) -> nn.Module:
    """修改 ResNet layer4 的 stride 为 1 (Last Stride=1 trick).

    原始 ResNet layer4 第一个 block 的 stride=2, 将其改为 1。
    特征图从 8x4 变为 16x8, GAP 自动处理。

    Args:
        model: torchreid 模型 (需要有 layer4 属性)

    Returns:
        修改后的模型 (in-place)
    """
    if hasattr(model, "layer4"):
        # 修改 layer4 第一个 block 的 stride
        for m in model.layer4[0].modules():
            if isinstance(m, nn.Conv2d) and m.stride == (2, 2):
                m.stride = (1, 1)
        # 修改 downsample (如果有)
        if hasattr(model.layer4[0], "downsample") and model.layer4[0].downsample is not None:
            for m in model.layer4[0].downsample.modules():
                if isinstance(m, nn.Conv2d) and m.stride == (2, 2):
                    m.stride = (1, 1)
    return model


def build_model_with_bnnneck(
    model_name: str = "resnet50_ibn_a",
    num_classes: int = 751,
    pretrained: bool = True,
    last_stride_one: bool = True,
) -> BNNeckWrapper:
    """构建带 BNNeck + Last Stride=1 的 ReID 模型。

    Args:
        model_name: torchreid 模型名
        num_classes: 身份数量
        pretrained: 是否使用 ImageNet 预训练
        last_stride_one: 是否启用 Last Stride=1

    Returns:
        BNNeckWrapper 模型
    """
    import torchreid

    base_model = torchreid.models.build_model(
        name=model_name,
        num_classes=num_classes,
        loss="triplet",
        pretrained=pretrained,
    )

    if last_stride_one:
        apply_last_stride_one(base_model)

    model = BNNeckWrapper(base_model, num_classes)
    return model
