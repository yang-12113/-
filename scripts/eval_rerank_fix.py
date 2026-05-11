#!/usr/bin/env python3
"""ReID Re-ranking 修复验证脚本

评估 Phase 2b v2 的所有 checkpoint, 验证 Re-ranking 修复效果:
1. model_best.pth.tar 和 model.pth.tar-90 的有/无 Reranking 对比
2. 所有 checkpoint 的过拟合检查
3. 权重健康检查 (NaN/Inf)

Usage:
    cd D:/orchard_farmer_group1
    .venv_reid/Scripts/python scripts/eval_rerank_fix.py
"""
import sys
import json
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np

# 确保可以导入项目模块
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torchreid
from train_reid_resnet50_ibn_a import evaluate
from bnnneck import build_model_with_bnnneck, apply_last_stride_one

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

OUTPUT_DIR = Path("reid/outputs/resnet50_ibn_a_phase2b_v2")
CKPT_DIR = OUTPUT_DIR / "model"


def load_model(ckpt_path, device):
    """从 checkpoint 加载模型"""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)

    # 构建模型
    model = build_model_with_bnnneck(
        model_name="resnet50_ibn_a",
        num_classes=751,
        pretrained=False,
    )
    apply_last_stride_one(model)
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()
    return model, ckpt


def build_test_loaders():
    """构建 Market-1501 测试加载器"""
    dm = torchreid.data.ImageDataManager(
        root="reid/data",
        sources=["market1501"],
        height=256,
        width=128,
        batch_size_train=64,
        batch_size_test=256,
        transforms=None,
    )
    test_loader = dm.test_loader
    return test_loader, dm.sources[0]


def check_weight_health(ckpt_path):
    """检查模型权重健康状况"""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)

    nan_count = 0
    inf_count = 0
    total_params = 0
    bad_params = []

    for name, tensor in state_dict.items():
        if not isinstance(tensor, torch.Tensor):
            continue
        total_params += tensor.numel()
        nan_count += torch.isnan(tensor).sum().item()
        inf_count += torch.isinf(tensor).sum().item()

        if torch.isnan(tensor).any() or torch.isinf(tensor).any():
            bad_params.append(name)

    return {
        "total_params": total_params,
        "nan_count": int(nan_count),
        "inf_count": int(inf_count),
        "bad_params": bad_params,
        "healthy": nan_count == 0 and inf_count == 0,
    }


def evaluate_checkpoint(model, test_loader, dataset_name, ckpt_name):
    """评估单个 checkpoint, 返回有/无 Re-ranking 的结果"""
    log.info(f"=== 评估 {ckpt_name} ===")

    # 无 Re-ranking
    rank1, mAP = evaluate(model, test_loader, device, name=dataset_name, use_rerank=False)
    log.info(f"  无 Re-ranking: Rank-1={rank1:.2%}, mAP={mAP:.2%}")

    # 有 Re-ranking
    rank1_r, mAP_r = evaluate(model, test_loader, device, name=dataset_name, use_rerank=True)
    log.info(f"  有 Re-ranking: Rank-1={rank1_r:.2%}, mAP={mAP_r:.2%}")

    return {
        "rank1": float(rank1),
        "mAP": float(mAP),
        "rank1_rerank": float(rank1_r),
        "mAP_rerank": float(mAP_r),
    }


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # 构建测试加载器
    test_loader, dataset_name = build_test_loaders()
    log.info(f"Dataset: {dataset_name}")

    # ===== Step 1: 权重健康检查 =====
    log.info("\n" + "=" * 60)
    log.info("Step 1: 权重健康检查")
    log.info("=" * 60)

    health = check_weight_health(CKPT_DIR / "model_best.pth.tar")
    log.info(f"  model_best.pth.tar:")
    log.info(f"    Params: {health['total_params']:,}")
    log.info(f"    NaN: {health['nan_count']}, Inf: {health['inf_count']}")
    log.info(f"    Healthy: {health['healthy']}")
    if health["bad_params"]:
        log.warning(f"    Bad params: {health['bad_params'][:10]}")

    # ===== Step 2: 核心评估 (model_best + model-90) =====
    log.info("\n" + "=" * 60)
    log.info("Step 2: 核心评估 (有/无 Re-ranking)")
    log.info("=" * 60)

    results = {}

    for ckpt_name in ["model_best.pth.tar", "model.pth.tar-90"]:
        ckpt_path = CKPT_DIR / ckpt_name
        if not ckpt_path.exists():
            log.warning(f"  跳过 {ckpt_name} (不存在)")
            continue

        model, ckpt_info = load_model(ckpt_path, device)
        epoch = ckpt_info.get("epoch", "?")
        log.info(f"  Checkpoint: {ckpt_name}, epoch={epoch}")

        result = evaluate_checkpoint(model, test_loader, dataset_name, ckpt_name)
        result["epoch"] = epoch
        results[ckpt_name] = result

        del model
        torch.cuda.empty_cache()

    # ===== Step 3: 过拟合检查 (所有 checkpoint) =====
    log.info("\n" + "=" * 60)
    log.info("Step 3: 过拟合检查 (所有 checkpoint)")
    log.info("=" * 60)

    epochs = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    epoch_results = []

    for ep in epochs:
        ckpt_name = f"model.pth.tar-{ep}"
        ckpt_path = CKPT_DIR / ckpt_name
        if not ckpt_path.exists():
            log.warning(f"  跳过 {ckpt_name} (不存在)")
            continue

        model, ckpt_info = load_model(ckpt_path, device)
        rank1, mAP = evaluate(model, test_loader, device, name=dataset_name, use_rerank=False)
        log.info(f"  Epoch {ep:3d}: Rank-1={rank1:.2%}, mAP={mAP:.2%}")
        epoch_results.append({"epoch": ep, "rank1": float(rank1), "mAP": float(mAP)})

        del model
        torch.cuda.empty_cache()

    # 过拟合检测
    if len(epoch_results) >= 2:
        best_epoch = max(epoch_results, key=lambda x: x["mAP"])
        log.info(f"\n  最佳 epoch: {best_epoch['epoch']} (mAP={best_epoch['mAP']:.2%})")

        for i in range(1, len(epoch_results)):
            prev = epoch_results[i - 1]
            curr = epoch_results[i]
            drop = prev["mAP"] - curr["mAP"]
            if drop > 0.02:
                log.warning(f"  过拟合警告: epoch {prev['epoch']} -> {curr['epoch']}, mAP 下降 {drop:.2%}")

    # ===== 输出汇总 =====
    log.info("\n" + "=" * 60)
    log.info("汇总结果")
    log.info("=" * 60)
    log.info(f"{'Checkpoint':<25} {'Rank-1':>8} {'mAP':>8} {'Rank-1 RR':>10} {'mAP RR':>10}")
    log.info("-" * 65)

    for name, r in results.items():
        log.info(f"{name:<25} {r['rank1']:>7.2%} {r['mAP']:>7.2%} {r['rank1_rerank']:>9.2%} {r['mAP_rerank']:>9.2%}")

    # 保存结果
    report = {
        "phase": "2c_rerank_fix",
        "weight_health": health,
        "core_results": results,
        "epoch_results": epoch_results,
    }
    report_path = OUTPUT_DIR / "rerank_fix_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info(f"\n报告已保存: {report_path}")
