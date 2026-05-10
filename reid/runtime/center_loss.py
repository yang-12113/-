"""Center Loss for person ReID.

论文: "A Discriminative Feature Learning Approach for Deep Face Recognition" (ECCV 2016)
应用于 ReID: reid-strong-baseline (CVPR 2019)

原理: 最小化同类特征到类中心的距离，增强类内紧凑性。
与 Softmax + Triplet Loss 互补:
- Softmax: 学习决策边界 (类间可分)
- Triplet: 拉近正对、推远负对 (相对距离)
- Center: 拉近同类到中心 (绝对距离，类内紧凑)

Usage:
    center_loss = CenterLoss(num_classes=751, feat_dim=2048)
    center_optimizer = torch.optim.SGD(center_loss.parameters(), lr=0.5)
    loss = center_loss(features, labels)
    loss.backward()
    # 梯度缩放: param.grad *= (1. / center_loss_weight)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CenterLoss(nn.Module):
    """Center Loss: 最小化特征到类中心的欧氏距离。

    Args:
        num_classes: 身份数量
        feat_dim: 特征维度 (ResNet50 = 2048)
        use_gpu: 是否使用 GPU
    """

    def __init__(self, num_classes: int = 751, feat_dim: int = 2048, use_gpu: bool = True):
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.use_gpu = use_gpu

        # 类中心参数 (可学习)
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))
        nn.init.xavier_uniform_(self.centers)

        # 距离矩阵缓存 (避免重复计算)
        self._distmat = None
        self._mask = None

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, feat_dim) 特征向量
            labels: (batch_size,) 类别标签

        Returns:
            标量 loss
        """
        batch_size = x.size(0)

        # 计算欧氏距离矩阵: (batch_size, num_classes)
        distmat = (
            torch.pow(x, 2).sum(1, keepdim=True).expand(batch_size, self.num_classes)
            + torch.pow(self.centers, 2).sum(1, keepdim=True).expand(self.num_classes, batch_size).t()
        )
        distmat.addmm_(1, -2, x, self.centers.t())

        # 生成 mask: 同类为 1, 不同类为 0
        classes = torch.arange(self.num_classes, device=x.device).long()
        mask = labels.unsqueeze(1).expand(batch_size, self.num_classes).eq(
            classes.expand(batch_size, self.num_classes)
        )

        # 只计算同类距离
        dist = distmat * mask.float()
        loss = dist.clamp(min=1e-12, max=1e+12).sum() / batch_size

        return loss
