#!/usr/bin/env python3
"""ReID 标准化评估脚本

使用 torchreid 标准评估协议评估所有关键 checkpoint。
与自定义 evaluate() 的差异:
1. 同摄像头排除: torchreid 只排除同ID+同摄像头, 自定义版本排除所有同摄像头
2. 距离矩阵: torchreid 使用 compute_distance_matrix(), 支持 cosine/euclidean
3. CMC: torchreid 返回完整 Rank-1~50 曲线
4. Re-ranking: torchreid 使用标准 re_ranking() 输入 euclidean squared distance

Usage:
    cd D:/orchard_farmer_group1
    .venv_reid/Scripts/python scripts/verify_model_standard.py
"""
import sys
import json
import time
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
# 添加 reid/runtime 到路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reid" / "runtime"))

import torchreid
from torchreid.reid.metrics.distance import compute_distance_matrix
from torchreid.reid.metrics.rank import evaluate_rank
from torchreid.reid.utils.rerank import re_ranking
from bnnneck import build_model_with_bnnneck, apply_last_stride_one

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# ── Checkpoint 定义 ──────────────────────────────────────────────
CHECKPOINTS = [
    # (label, phase, epoch, path, model_size_mb, has_bnnneck)
    ("Phase1-120", "Phase 1", 120,
     "reid/outputs/resnet50_ibn_a_phase1/model/model.pth.tar-120", 287.1, False),
    ("Phase1-best", "Phase 1", "best",
     "reid/outputs/resnet50_ibn_a_phase1/model/model.pth.tar-120", 287.1, False),
    ("Phase2a-90", "Phase 2a", 90,
     "reid/outputs/resnet50_ibn_a_phase2a/model/model.pth.tar-90", 101.8, True),
    ("Phase2a-best", "Phase 2a", "best",
     "reid/outputs/resnet50_ibn_a_phase2a/model/model_best.pth.tar", 101.8, True),
    ("Phase2b-90", "Phase 2b v2", 90,
     "reid/outputs/resnet50_ibn_a_phase2b_v2/model/model.pth.tar-90", 101.8, True),
    ("Phase2b-best", "Phase 2b v2", "best",
     "reid/outputs/resnet50_ibn_a_phase2b_v2/model/model_best.pth.tar", 101.8, True),
]

# Phase 2b v2 全部 epoch (过拟合检查)
PHASE2B_ALL_EPOCHS = list(range(10, 101, 10))


def build_data_manager():
    """构建 torchreid 标准数据管理器"""
    dm = torchreid.data.ImageDataManager(
        root="reid/data",
        sources=["market1501"],
        height=256,
        width=128,
        batch_size_train=64,
        batch_size_test=256,
        transforms=None,
    )
    return dm


def load_model(ckpt_path, device, has_bnnneck=True):
    """从 checkpoint 加载模型"""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)

    if has_bnnneck:
        model = build_model_with_bnnneck(
            model_name="resnet50_ibn_a",
            num_classes=751,
            pretrained=False,
        )
        apply_last_stride_one(model)
    else:
        # Phase 1: 无 BNNeck, 用 torchreid 直接构建
        model = torchreid.models.build_model(
            name="resnet50_ibn_a",
            num_classes=751,
            pretrained=False,
        )
        apply_last_stride_one(model)

    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()
    return model, ckpt


def extract_features(model, loader, device):
    """提取特征 (torchreid 标准方式)"""
    features, labels, camids = [], [], []
    with torch.no_grad():
        for batch in loader:
            imgs = batch["img"].to(device)
            feat = model(imgs)
            feat = F.normalize(feat, p=2, dim=1)  # L2 归一化
            features.append(feat.cpu())
            labels.append(batch["pid"])
            camids.append(batch["camid"])
    return (torch.cat(features),
            torch.cat(labels).numpy(),
            torch.cat(camids).numpy())


def standard_evaluate(q_feats, g_feats, q_pids, g_pids, q_camids, g_camids,
                       dist_metric="cosine", use_rerank=False):
    """torchreid 标准评估流程

    关键: 使用 torchreid 的 compute_distance_matrix 和 evaluate_rank
    """
    # 1. 计算距离矩阵 (torchreid 标准方式)
    distmat = compute_distance_matrix(q_feats, g_feats, metric=dist_metric)
    distmat = distmat.numpy()

    # 2. Re-ranking (可选)
    if use_rerank:
        distmat_qq = compute_distance_matrix(q_feats, q_feats, metric=dist_metric)
        distmat_gg = compute_distance_matrix(g_feats, g_feats, metric=dist_metric)
        distmat = re_ranking(
            distmat, distmat_qq.numpy(), distmat_gg.numpy(),
            k1=20, k2=6, lambda_value=0.3
        )

    # 3. torchreid 标准评估 (Market-1501 协议)
    cmc, mAP = evaluate_rank(
        distmat, q_pids, g_pids, q_camids, g_camids,
        max_rank=50, use_metric_cuhk03=False, use_cython=False
    )

    return {
        "Rank-1": float(cmc[0]),
        "Rank-5": float(cmc[4]),
        "Rank-10": float(cmc[9]),
        "Rank-20": float(cmc[19]),
        "mAP": float(mAP),
    }


def evaluate_checkpoint(model, test_loader, dataset_name, device, use_rerank=False):
    """评估单个 checkpoint"""
    query_loader = test_loader[dataset_name]["query"]
    gallery_loader = test_loader[dataset_name]["gallery"]

    q_feats, q_pids, q_camids = extract_features(model, query_loader, device)
    g_feats, g_pids, g_camids = extract_features(model, gallery_loader, device)

    results = standard_evaluate(
        q_feats, g_feats, q_pids, g_pids, q_camids, g_camids,
        dist_metric="cosine", use_rerank=use_rerank
    )
    return results


def check_reproducibility(model, test_loader, dataset_name, device, runs=2):
    """可复现性检查: 运行 N 次结果应完全一致"""
    results_list = []
    for r in range(runs):
        res = evaluate_checkpoint(model, test_loader, dataset_name, device, use_rerank=False)
        results_list.append(res)
        log.info(f"  Run {r+1}: Rank-1={res['Rank-1']:.4f}, mAP={res['mAP']:.4f}")

    # 检查一致性
    consistent = True
    for key in ["Rank-1", "mAP"]:
        vals = [r[key] for r in results_list]
        if max(vals) - min(vals) > 1e-6:
            consistent = False
            log.warning(f"  不一致! {key} 差异: {max(vals) - min(vals)}")
    return consistent, results_list[0]


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # 构建数据
    dm = build_data_manager()
    dataset_name = dm.sources[0]
    test_loader = dm.test_loader
    log.info(f"Dataset: {dataset_name}")

    all_results = []

    # ═══════════════════════════════════════════════════════════════
    # Step 1: 评估所有关键 checkpoint (无 Re-ranking)
    # ═══════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 70)
    log.info("Step 1: 标准化评估 (无 Re-ranking)")
    log.info("=" * 70)

    for label, phase, epoch, ckpt_path, size_mb, has_bnn in CHECKPOINTS:
        full_path = Path(ckpt_path)
        if not full_path.exists():
            log.warning(f"  跳过 {label}: {ckpt_path} 不存在")
            continue

        log.info(f"\n--- {label} (Phase={phase}, Epoch={epoch}, {size_mb}MB) ---")
        model, ckpt_info = load_model(full_path, device, has_bnn)

        t0 = time.time()
        results = evaluate_checkpoint(model, test_loader, dataset_name, device, use_rerank=False)
        elapsed = time.time() - t0

        log.info(f"  Rank-1={results['Rank-1']:.2%}, Rank-5={results['Rank-5']:.2%}, "
                 f"Rank-10={results['Rank-10']:.2%}, Rank-20={results['Rank-20']:.2%}, "
                 f"mAP={results['mAP']:.2%} ({elapsed:.1f}s)")

        results.update({"label": label, "phase": phase, "epoch": epoch, "rerank": False})
        all_results.append(results)

        del model
        torch.cuda.empty_cache()

    # ═══════════════════════════════════════════════════════════════
    # Step 2: 评估关键 checkpoint (有 Re-ranking)
    # ═══════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 70)
    log.info("Step 2: 标准化评估 (有 Re-ranking)")
    log.info("=" * 70)

    rerank_checkpoints = [
        ("Phase2a-90", "Phase 2a", 90,
         "reid/outputs/resnet50_ibn_a_phase2a/model/model.pth.tar-90", True),
        ("Phase2a-best", "Phase 2a", "best",
         "reid/outputs/resnet50_ibn_a_phase2a/model/model_best.pth.tar", True),
        ("Phase2b-90", "Phase 2b v2", 90,
         "reid/outputs/resnet50_ibn_a_phase2b_v2/model/model.pth.tar-90", True),
        ("Phase2b-best", "Phase 2b v2", "best",
         "reid/outputs/resnet50_ibn_a_phase2b_v2/model/model_best.pth.tar", True),
    ]

    for label, phase, epoch, ckpt_path, has_bnn in rerank_checkpoints:
        full_path = Path(ckpt_path)
        if not full_path.exists():
            continue

        log.info(f"\n--- {label} + Re-ranking ---")
        model, _ = load_model(full_path, device, has_bnn)

        t0 = time.time()
        results = evaluate_checkpoint(model, test_loader, dataset_name, device, use_rerank=True)
        elapsed = time.time() - t0

        log.info(f"  RR Rank-1={results['Rank-1']:.2%}, RR mAP={results['mAP']:.2%} ({elapsed:.1f}s)")

        results.update({"label": label, "phase": phase, "epoch": epoch, "rerank": True})
        all_results.append(results)

        del model
        torch.cuda.empty_cache()

    # ═══════════════════════════════════════════════════════════════
    # Step 3: Phase 2b v2 过拟合检查
    # ═══════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 70)
    log.info("Step 3: Phase 2b v2 过拟合检查 (全部 epoch)")
    log.info("=" * 70)

    epoch_results = []
    model, _ = load_model(
        "reid/outputs/resnet50_ibn_a_phase2b_v2/model/model.pth.tar-10",
        device, True
    )
    del model
    torch.cuda.empty_cache()

    for ep in PHASE2B_ALL_EPOCHS:
        ckpt_path = f"reid/outputs/resnet50_ibn_a_phase2b_v2/model/model.pth.tar-{ep}"
        if not Path(ckpt_path).exists():
            log.warning(f"  跳过 epoch {ep}")
            continue

        model, _ = load_model(ckpt_path, device, True)
        t0 = time.time()
        results = evaluate_checkpoint(model, test_loader, dataset_name, device, use_rerank=False)
        elapsed = time.time() - t0

        log.info(f"  Epoch {ep:3d}: Rank-1={results['Rank-1']:.2%}, mAP={results['mAP']:.2%} ({elapsed:.1f}s)")
        epoch_results.append({"epoch": ep, **results})
        del model
        torch.cuda.empty_cache()

    # 过拟合检测
    if len(epoch_results) >= 2:
        best_ep = max(epoch_results, key=lambda x: x["mAP"])
        log.info(f"\n  最佳 epoch: {best_ep['epoch']} (mAP={best_ep['mAP']:.2%})")
        for i in range(1, len(epoch_results)):
            prev, curr = epoch_results[i-1], epoch_results[i]
            drop = prev["mAP"] - curr["mAP"]
            if drop > 0.02:
                log.warning(f"  过拟合警告: epoch {prev['epoch']}→{curr['epoch']}, mAP 下降 {drop:.2%}")

    # ═══════════════════════════════════════════════════════════════
    # Step 4: 可复现性检查
    # ═══════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 70)
    log.info("Step 4: 可复现性检查")
    log.info("=" * 70)

    model, _ = load_model(
        "reid/outputs/resnet50_ibn_a_phase2b_v2/model/model_best.pth.tar",
        device, True
    )
    consistent, ref_result = check_reproducibility(model, test_loader, dataset_name, device, runs=2)
    log.info(f"  可复现: {'YES' if consistent else 'NO'}")
    del model
    torch.cuda.empty_cache()

    # ═══════════════════════════════════════════════════════════════
    # 汇总输出
    # ═══════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 70)
    log.info("汇总结果")
    log.info("=" * 70)
    log.info(f"{'Label':<20} {'Phase':<12} {'Epoch':<6} {'Rank-1':>8} {'Rank-5':>8} {'mAP':>8} {'RR':>3}")
    log.info("-" * 80)

    # 无 Re-ranking 结果
    for r in all_results:
        if not r.get("rerank", False):
            log.info(f"{r['label']:<20} {r['phase']:<12} {str(r['epoch']):<6} "
                     f"{r['Rank-1']:>7.2%} {r['Rank-5']:>7.2%} {r['mAP']:>7.2%}   -")

    log.info("-" * 80)
    # 有 Re-ranking 结果
    for r in all_results:
        if r.get("rerank", False):
            log.info(f"{r['label']:<20} {r['phase']:<12} {str(r['epoch']):<6} "
                     f"{r['Rank-1']:>7.2%} {r['Rank-5']:>7.2%} {r['mAP']:>7.2%}  RR")

    # ═══════════════════════════════════════════════════════════════
    # 保存报告
    # ═══════════════════════════════════════════════════════════════
    report = {
        "phase": "standard_eval",
        "eval_protocol": "torchreid_market1501",
        "dist_metric": "cosine",
        "rerank_params": {"k1": 20, "k2": 6, "lambda_value": 0.3},
        "results": all_results,
        "epoch_curve": epoch_results,
        "reproducibility": consistent,
    }
    report_path = Path("reid/outputs/standard_eval_report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info(f"\n报告已保存: {report_path}")
