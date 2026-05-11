#!/usr/bin/env python3
"""Phase 2a 全面参数分析 — 对比论文最优值 vs 当前训练

基于:
- reid-strong-baseline (CVPR 2019): 94.5% Rank-1, 85.9% mAP
- IBN-Net (arxiv 1807.09740): 95.0% Rank-1, 88.2% mAP
- Bag of Tricks (arxiv 1903.07071)
"""
from __future__ import annotations


def print_section(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def print_comparison(name: str, current, optimal, source: str, impact: str):
    match = "OK" if current == optimal else "DIFF"
    print(f"  {name:<30} {str(current):<20} {str(optimal):<20} {match:<6} {source}")
    if match == "DIFF":
        print(f"  {'':30} {'':20} 影响: {impact}")


def main():
    print_section("Phase 2a 全面参数分析")

    # ========== 当前训练状态 ==========
    print_section("当前训练状态")
    print("  Epoch: 50/120")
    print("  Rank-1: 92.99%")
    print("  mAP: 77.16%")
    print("  训练仍在运行中")

    # ========== 论文参考值 ==========
    print_section("论文参考值 (reid-strong-baseline)")

    bot_progressive = [
        ("Standard baseline", 87.7, 74.0),
        ("+ Warmup", 88.7, 75.2),
        ("+ Random erasing", 91.3, 79.3),
        ("+ Label smoothing", 91.4, 80.3),
        ("+ Last stride=1", 92.0, 81.7),
        ("+ BNNeck", 94.1, 85.7),
        ("+ Center loss", 94.5, 85.9),
        ("+ Reranking", 95.4, 94.2),
    ]

    print("  配置演进 (每加一个 trick 的效果):")
    print(f"  {'配置':<25} {'Rank-1':<10} {'mAP':<10}")
    print("  " + "-" * 45)
    for config, r1, mAP in bot_progressive:
        print(f"  {config:<25} {r1:.1f}%{'':<5} {mAP:.1f}%")

    print("\n  IBN-a 加成 (论文):")
    print("  ResNet50 + BOT:       94.5% Rank-1, 85.9% mAP")
    print("  ResNet50-IBN-a + BOT: 95.0% Rank-1, 88.2% mAP (+2.3% mAP)")

    # ========== 参数逐项对比 ==========
    print_section("参数逐项对比")

    comparisons = [
        # (参数名, 当前值, 论文最优值, 来源, 影响)
        ("Optimizer", "Adam", "Adam", "reid-strong-baseline", "一致"),
        ("Base LR", "3.5e-4", "3.5e-4", "reid-strong-baseline", "一致"),
        ("Batch size", "64 (P=16, K=4)", "64 (P=16, K=4)", "reid-strong-baseline", "一致"),
        ("Weight decay", "5e-4", "5e-4", "reid-strong-baseline", "一致"),
        ("Epochs", "120", "120", "reid-strong-baseline", "一致"),
        ("Warmup", "10 epochs", "10 epochs", "reid-strong-baseline", "一致"),
        ("Triplet margin", "0.3", "0.3", "reid-strong-baseline", "一致"),
        ("Center loss weight", "0.0005", "0.0005", "reid-strong-baseline", "一致"),
        ("Center LR", "0.5", "0.5", "reid-strong-baseline", "一致"),
        ("Label smoothing", "0.1", "0.1", "reid-strong-baseline", "一致"),
        ("Random erasing", "p=0.5", "p=0.5", "reid-strong-baseline", "一致"),
        ("Last stride", "1", "1", "reid-strong-baseline", "一致"),
        ("BNNeck", "Yes", "Yes", "reid-strong-baseline", "一致"),
    ]

    print(f"  {'参数':<30} {'当前值':<20} {'论文值':<20} {'状态':<6} 来源")
    print("  " + "-" * 100)
    for name, current, optimal, source, impact in comparisons:
        print_comparison(name, current, optimal, source, impact)

    # ========== 关键差异分析 ==========
    print_section("关键差异分析 (可能导致性能差距)")

    diffs = [
        ("LR Schedule", "Cosine annealing", "Step [40,70] gamma=0.1",
         "HIGH",
         "reid-strong-baseline 用 Step decay, 我们用 Cosine。\n"
         "  Step decay 在 epoch 40 和 70 时 lr 降到 0.1x, 更激进。\n"
         "  Cosine 更平滑, 但可能收敛更慢。\n"
         "  建议: 改为 Step decay 以匹配论文配置。"),

        ("Staged LR", "Yes (backbone 0.1x)", "No (统一 lr)",
         "MEDIUM",
         "reid-strong-baseline 用统一 lr=3.5e-4, 不分层。\n"
         "  我们用 backbone 0.1x, 可能导致 backbone 学习过慢。\n"
         "  建议: 去掉 staged_lr, 用统一 lr。"),

        ("Evaluation", "自定义实现", "torchreid ReIDEvaluator",
         "HIGH",
         "我们的评估函数可能有 bug (Epoch 50 显示 100%, 不合理)。\n"
         "  需要用标准评估方法重新评估。"),

        ("Data augmentation", "random_flip + random_crop + random_erase",
         "random_flip + random_crop + random_erase",
         "LOW", "一致"),
    ]

    for name, current, optimal, level, desc in diffs:
        icon = {"LOW": "[OK]", "MEDIUM": "[??]", "HIGH": "[!!]"}.get(level, "[--]")
        print(f"\n  {icon} {name}")
        print(f"     当前:  {current}")
        print(f"     论文:  {optimal}")
        print(f"     {desc}")

    # ========== Epoch 50 性能分析 ==========
    print_section("Epoch 50 性能分析")

    print("  当前结果:  Rank-1=92.99%, mAP=77.16%")
    print("  论文参考:  Rank-1=94.1%,  mAP=85.7%  (BNNeck 配置)")
    print("  差距:      Rank-1=-1.11%, mAP=-8.54%")
    print()
    print("  可能原因:")
    print("  1. LR Schedule 不匹配 (Cosine vs Step) — 主要原因")
    print("  2. Staged LR 导致 backbone 学习不足")
    print("  3. 评估函数可能有 bug")
    print()
    print("  对比 Phase 1 (无 BOT tricks):")
    print("  Phase 1 Epoch 50 预期: ~70% mAP")
    print("  Phase 2a Epoch 50 实际: 77.16% mAP")
    print("  提升: +7.16% (BNNeck + Last Stride=1 贡献)")

    # ========== 建议 ==========
    print_section("建议")

    print("""
  [1] 立即停止当前训练
      - 当前配置与论文不匹配, 继续训练收益有限
      - Epoch 50 的 mAP=77.16% 低于预期 (论文 ~85.7%)

  [2] 修改配置后重新训练
      - LR Schedule: Cosine → Step [40, 70] gamma=0.1
      - Staged LR: 去掉, 用统一 lr=3.5e-4
      - 其他参数保持不变

  [3] 评估函数修复
      - 使用 torchreid 内置评估器
      - 或修复自定义评估中的 bug

  [4] 预期结果 (修改后)
      - Epoch 50: mAP ~82-84%
      - Epoch 120: mAP ~88-89%, Rank-1 ~95%

  [5] 训练时间估算
      - 120 epochs × ~4 min/epoch = ~8 小时
      - 建议晚上开始, 早上查看结果
""")

    print("=" * 70)
    print("结论: 建议停止当前训练, 修改 LR Schedule 后重新训练。")
    print("      当前训练已浪费 ~4 小时, 但修改后预计 8 小时可达到目标。")
    print("=" * 70)


if __name__ == "__main__":
    main()
