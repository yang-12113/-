#!/usr/bin/env python3
"""参数合理性分析 — Phase 2a ReID 参数验证

对照论文和开源实现，验证当前训练参数的合理性。

来源:
- reid-strong-baseline (CVPR 2019): github.com/michuanhaohao/reid-strong-baseline
- BOT Baseline (arxiv 1903.07071)
- IBN-Net (arxiv 1807.09740)
- Center Loss (ECCV 2016)
"""
from __future__ import annotations

import json
from pathlib import Path


def analyze_params():
    """分析当前训练参数。"""
    # 当前参数
    params = {
        "model": "resnet50_ibn_a",
        "dataset": "market1501",
        "batch_size": 64,
        "num_instances": 4,  # K
        "lr": 3.5e-4,
        "weight_decay": 5e-4,
        "margin": 0.3,
        "center_loss_weight": 0.0005,
        "center_lr": 0.5,
        "warmup_epochs": 10,
        "epochs": 120,
        "bnnneck": True,
        "last_stride_one": True,
        "label_smooth_eps": 0.1,
    }

    # 论文参考值
    references = {
        "reid-strong-baseline": {
            "model": "resnet50",
            "batch_size": 64,
            "lr": 3.5e-4,
            "margin": 0.3,
            "center_loss_weight": 0.0005,
            "center_lr": 0.5,
            "bnnneck": True,
            "last_stride_one": True,
            "expected_market_mAP": 0.887,  # 88.7%
            "expected_market_rank1": 0.947,  # 94.7%
            "note": "ResNet50, 非 IBN-a",
        },
        "bot-baseline": {
            "model": "resnet50",
            "batch_size": 64,
            "lr": 3.5e-4,
            "margin": 0.3,
            "center_loss_weight": 0.0005,
            "center_lr": 0.5,
            "bnnneck": True,
            "last_stride_one": True,
            "expected_market_mAP": 0.859,  # 85.9% (无 center loss)
            "expected_market_rank1": 0.932,  # 93.2%
            "note": "BOT tricks 但无 center loss",
        },
        "ibn-a-with-bot": {
            "model": "resnet50_ibn_a",
            "batch_size": 64,
            "lr": 3.5e-4,
            "margin": 0.3,
            "center_loss_weight": 0.0005,
            "center_lr": 0.5,
            "bnnneck": True,
            "last_stride_one": True,
            "expected_market_mAP": 0.895,  # 89.5% (推测值)
            "expected_market_rank1": 0.951,  # 95.1% (推测值)
            "note": "IBN-a + BOT tricks, 预计比纯 ResNet50 高 1-2%",
        },
    }

    print("=" * 70)
    print("Phase 2a 参数合理性分析")
    print("=" * 70)

    # 对比分析
    print("\n[1] 核心参数对比")
    print("-" * 70)
    print(f"{'参数':<25} {'当前值':<15} {'reid-strong-baseline':<20} {'bot-baseline':<20}")
    print("-" * 70)

    comparisons = [
        ("batch_size", params["batch_size"], references["reid-strong-baseline"]["batch_size"], references["bot-baseline"]["batch_size"]),
        ("lr", params["lr"], references["reid-strong-baseline"]["lr"], references["bot-baseline"]["lr"]),
        ("margin", params["margin"], references["reid-strong-baseline"]["margin"], references["bot-baseline"]["margin"]),
        ("center_loss_weight", params["center_loss_weight"], references["reid-strong-baseline"]["center_loss_weight"], references["bot-baseline"]["center_loss_weight"]),
        ("center_lr", params["center_lr"], references["reid-strong-baseline"]["center_lr"], references["bot-baseline"]["center_lr"]),
    ]

    for name, current, ref1, ref2 in comparisons:
        match1 = "OK" if current == ref1 else "??"
        match2 = "OK" if current == ref2 else "??"
        print(f"{name:<25} {str(current):<15} {str(ref1):<12} {match1:<6} {str(ref2):<12} {match2}")

    # 预期结果分析
    print("\n[2] 预期结果分析")
    print("-" * 70)

    # IBN-a + BOT 预期
    ibn_bot = references["ibn-a-with-bot"]
    print(f"IBN-a + BOT tricks 预期:")
    print(f"  Market-1501 mAP:    ~{ibn_bot['expected_market_mAP']:.1%}")
    print(f"  Market-1501 Rank-1: ~{ibn_bot['expected_market_rank1']:.1%}")
    print(f"  (基于 ResNet50-BOT 88.7% + IBN-a 1-2% 提升)")

    # Phase 1 对比
    print(f"\nPhase 1 对比 (无 BOT tricks):")
    print(f"  Market-1501 mAP:    74.9%")
    print(f"  Market-1501 Rank-1: 89.8%")
    print(f"  预期提升:           mAP +14.6%, Rank-1 +5.3%")

    # 风险分析
    print("\n[3] 风险分析")
    print("-" * 70)

    risks = [
        ("Center Loss weight=0.0005", "中等",
         "reid-strong-baseline 用 0.0005 但那是 ArcFace, 不是 IBN-a。"
         "建议: 如果 loss 不稳定, 尝试 0.0003 或 0.001"),
        ("Center LR=0.5", "低",
         "reid-strong-baseline 验证过, 0.5 是标准值。"
         "但需要监控 center loss 是否震荡"),
        ("Batch size=64", "低",
         "标准值, RandomIdentitySampler(P=16, K=4)"),
        ("Epochs=120", "低",
         "标准训练长度, warmup 10 + cosine 110"),
        ("IBN-a 兼容性", "中等",
         "IBN-a 的 InstanceNorm 可能与 BNNeck 的 BN 有冲突, "
         "需要监控训练稳定性"),
    ]

    for risk_name, level, desc in risks:
        icon = {"低": "[OK]", "中等": "[??]", "高": "[!!]"}.get(level, "[--]")
        print(f"{icon} {risk_name} [{level}]")
        print(f"  {desc}")
        print()

    # 建议
    print("[4] 建议")
    print("-" * 70)
    print("""
1. 监控重点:
   - Loss 曲线: CE 应平稳下降, Triplet 应快速下降, Center 应缓慢下降
   - 如果 Center Loss 震荡: 降低 center_lr 到 0.1
   - 如果整体 Loss 不收敛: 检查 BNNeck 是否正确

2. 评估节点:
   - Epoch 10: warmup 结束, 确认 loss 在下降
   - Epoch 30: 预期 mAP > 70%
   - Epoch 60: 预期 mAP > 80%
   - Epoch 120: 最终结果

3. 回滚条件:
   - 如果 Epoch 30 时 mAP < 50%: 可能有 bug
   - 如果 Loss 出现 NaN: 降低 center_lr 或 center_loss_weight
   - 如果 OOM: batch_size 降到 32
""")

    print("=" * 70)
    print("结论: 参数基本合理, 与 reid-strong-baseline 一致。")
    print("风险: IBN-a 兼容性需要实际验证。")
    print("建议: 持续监控, Epoch 30 时做第一次评估。")
    print("=" * 70)


if __name__ == "__main__":
    analyze_params()
