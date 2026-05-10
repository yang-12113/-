#!/usr/bin/env python3
"""ResNet50-IBN-a Person ReID 训练脚本

基于以下最佳实践:
- reid-strong-baseline (michuanhaohao/reid-strong-baseline) — BOT tricks
- torchreid (KaiyangZhou/deep-person-reid) — 框架
- BoT-SORT / StrongSORT — 参数参考

训练策略:
- Loss: Softmax(CrossEntropy + Label Smoothing) + Triplet(Batch Hard)
- 采样: RandomIdentitySampler (P=16, K=4, batch=64)
- 优化器: Adam, staged LR (backbone 0.1x, classifier 1x)
- 调度: Linear Warmup 10 epochs + Cosine Annealing
- 增强: Random Flip + Random Crop + Random Erasing (p=0.5)
- 模型: resnet50_ibn_a (IBN-a 提供跨域泛化能力)

参考:
- BOT Baseline: arxiv 1903.07071 (Bag of Tricks for ReID)
- OSNet: arxiv 1905.04911 (Omni-Scale Feature Learning)
- IBN-Net: arxiv 1807.09740 (Instance-Batch Normalization)

Usage:
    # Phase 1: Market-1501 单数据集
    python scripts/train_reid_resnet50_ibn_a.py --dataset market1501 --epochs 120

    # Phase 1: Market + Duke 联合
    python scripts/train_reid_resnet50_ibn_a.py --dataset combined --epochs 120

    # Phase 2: 在 Phase 1 基础上微调 (更低学习率)
    python scripts/train_reid_resnet50_ibn_a.py --dataset combined --epochs 45 \\
        --lr 0.0001 --resume reid/outputs/resnet50_ibn_a_phase1/model/model.pth.tar-120

    # 干跑测试
    python scripts/train_reid_resnet50_ibn_a.py --dataset market1501 --epochs 1 --batch-size 8
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torchreid

# Phase 2a: BNNeck + Last Stride=1 + Center Loss
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reid" / "runtime"))
from bnnneck import build_model_with_bnnneck, apply_last_stride_one
from center_loss import CenterLoss

# ---------------------------------------------------------------------------
# Windows DataLoader 兼容补丁 (来自项目 reid_train_osnet.py)
# ---------------------------------------------------------------------------
def patch_dataloader_for_windows(torch_module, *, disable_pin_memory=True, persistent_workers=False):
    """Windows 下 pin_memory 和多进程 DataLoader 有兼容问题，需要 patch。"""
    original = torch_module.utils.data.DataLoader

    class PatchedDataLoader(original):
        def __init__(self, *args, **kwargs):
            if disable_pin_memory:
                kwargs["pin_memory"] = False
            nw = int(kwargs.get("num_workers", 0) or 0)
            if nw > 0 and persistent_workers:
                kwargs["persistent_workers"] = True
            super().__init__(*args, **kwargs)

    torch_module.utils.data.DataLoader = PatchedDataLoader


# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ResNet50-IBN-a ReID Training")

    # 数据
    p.add_argument("--dataset", default="market1501",
                    choices=["market1501", "dukemtmcreid", "combined"],
                    help="训练数据集 (combined = market1501 + dukemtmcreid)")
    p.add_argument("--data-root", default=None,
                    help="数据集根目录 (默认: reid/data，torchreid自动下载)")

    # 模型
    p.add_argument("--model", default="resnet50_ibn_a",
                    help="torchreid 模型名")
    p.add_argument("--pretrained", action="store_true", default=True,
                    help="使用 ImageNet 预训练权重")
    p.add_argument("--resume", default=None,
                    help="从 checkpoint 恢复训练 (路径)")

    # 训练超参 (基于 reid-strong-baseline)
    p.add_argument("--epochs", type=int, default=120,
                    help="总训练轮数")
    p.add_argument("--batch-size", type=int, default=64,
                    help="训练 batch size (P*K, 推荐 64)")
    p.add_argument("--num-instances", type=int, default=4,
                    help="RandomIdentitySampler: 每身份采样数 K")
    p.add_argument("--lr", type=float, default=3.5e-4,
                    help="基础学习率 (reid-strong-baseline: 3.5e-4)")
    p.add_argument("--weight-decay", type=float, default=5e-4,
                    help="权重衰减")
    p.add_argument("--warmup-epochs", type=int, default=10,
                    help="Linear warmup 轮数")
    p.add_argument("--staged-lr", action="store_true", default=True,
                    help="分层学习率 (backbone 0.1x, classifier 1x)")
    p.add_argument("--margin", type=float, default=0.3,
                    help="Triplet loss margin")
    p.add_argument("--weight-t", type=float, default=1.0,
                    help="Triplet loss 权重")
    p.add_argument("--weight-x", type=float, default=1.0,
                    help="Softmax loss 权重")

    # 增强
    p.add_argument("--random-erase", type=float, default=0.5,
                    help="Random Erasing 概率 (BOT trick: +4-5%% mAP)")

    # 评估
    p.add_argument("--eval-freq", type=int, default=10,
                    help="每 N epoch 评估一次")
    p.add_argument("--start-eval", type=int, default=0,
                    help="从第 N epoch 开始评估")

    # 输出
    p.add_argument("--output-dir", default=None,
                    help="输出目录 (默认: reid/outputs/resnet50_ibn_a_phase1)")
    p.add_argument("--print-freq", type=int, default=50,
                    help="每 N batch 打印一次")

    # 系统
    p.add_argument("--workers", type=int, default=4,
                    help="DataLoader workers")
    p.add_argument("--device", default="cuda",
                    help="设备 (cuda/cpu)")
    p.add_argument("--seed", type=int, default=42,
                    help="随机种子")

    return p.parse_args()


# ---------------------------------------------------------------------------
# 数据管理器
# ---------------------------------------------------------------------------
def build_datamanager(args) -> torchreid.data.ImageDataManager:
    """构建 torchreid 数据管理器。

    数据集选择:
    - market1501: 1501 ID, 32K 图, 6 摄像头, 户外校园
    - dukemtmcreid: 1404 ID, 36K 图, 8 摄像头, 户外校园
    - combined: 两者联合, ~2905 ID, ~69K 图
    """
    if args.dataset == "combined":
        sources = ["market1501", "dukemtmcreid"]
    else:
        sources = [args.dataset]

    root = args.data_root or str(Path(__file__).resolve().parent.parent / "reid" / "data")

    # 增强列表 (BOT tricks)
    transforms = ["random_flip", "random_crop"]
    if args.random_erase > 0:
        transforms.append("random_erase")

    datamanager = torchreid.data.ImageDataManager(
        root=root,
        sources=sources,
        targets=sources,  # 同域评估
        height=256,
        width=128,
        batch_size_train=args.batch_size,
        batch_size_test=100,
        transforms=transforms,
        num_instances=args.num_instances,
        train_sampler="RandomIdentitySampler",
        workers=args.workers,
        use_gpu=(args.device == "cuda"),
    )

    logging.info(f"数据集: {sources}")
    logging.info(f"训练身份数: {datamanager.num_train_pids}")
    logging.info(f"训练摄像头数: {datamanager.num_train_cams}")
    logging.info(f"采样: RandomIdentitySampler(P={args.batch_size // args.num_instances}, K={args.num_instances})")
    logging.info(f"增强: {transforms}")

    return datamanager


# ---------------------------------------------------------------------------
# 模型 (Phase 2a: BNNeck + Last Stride=1)
# ---------------------------------------------------------------------------
def build_model(num_classes: int, model_name: str, pretrained: bool) -> torch.nn.Module:
    """构建带 BNNeck + Last Stride=1 的 ReID 模型。

    Phase 2a BOT tricks:
    - BNNeck: GAP 后插入 BatchNorm1d, 分离 softmax 和 triplet 特征空间
    - Last Stride=1: layer4 stride 2→1, 保留更多空间信息
    - 效果: 预计 mAP +8% (74.9% → ~83%)

    模型结构:
    - Input (3x256x128) → ResNet50-IBN-a → feature_map (2048x16x8)
    - GAP → global_feat (2048)
    - BNNeck (BatchNorm1d) → feat (2048)
    - Classifier (Linear) → cls_score (num_classes)
    """
    model = build_model_with_bnnneck(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        last_stride_one=True,
    )
    logging.info("BNNeck: BatchNorm1d(2048) + Linear(2048, num_classes, bias=False)")
    logging.info("Last Stride=1: layer4 stride 2→1, 特征图 16x8")
    return model


# ---------------------------------------------------------------------------
# 优化器 (分层学习率 + Center Loss 独立优化器)
# ---------------------------------------------------------------------------
def build_optimizer(model: torch.nn.Module, center_loss: CenterLoss, args) -> tuple:
    """构建优化器。

    主优化器 (Adam):
    - Backbone (卷积层): lr × 0.1 (慢学习，保留预训练特征)
    - BNNeck + Classifier: lr × 1.0 (快学习，适应新身份)

    Center Loss 优化器 (SGD):
    - lr=0.5, 无 weight_decay
    - 梯度缩放: grad *= (1. / center_loss_weight)

    Returns:
        (main_optimizer, center_optimizer)
    """
    # 主模型参数
    params = []
    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue
        if "classifier" in key or "bnnneck" in key or "fc" in key:
            params.append({"params": value, "lr": args.lr, "weight_decay": args.weight_decay})
        else:
            params.append({"params": value, "lr": args.lr * 0.1, "weight_decay": args.weight_decay})

    main_optimizer = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)

    # Center Loss 独立 SGD 优化器
    center_optimizer = torch.optim.SGD(center_loss.parameters(), lr=args.center_lr)

    logging.info(f"主优化器: Adam, lr={args.lr}, staged_lr=True (backbone 0.1x)")
    logging.info(f"Center优化器: SGD, lr={args.center_lr}")
    return main_optimizer, center_optimizer


# ---------------------------------------------------------------------------
# 学习率调度 (Warmup + Cosine)
# ---------------------------------------------------------------------------
def build_scheduler(optimizer: torch.optim.Adam, args) -> object:
    """构建学习率调度器。

    策略 (来自 reid-strong-baseline + torchreid 最佳实践):
    - Phase 1 (epoch 0-9): Linear warmup, lr 从 0.01×base 线性增长到 base
    - Phase 2 (epoch 10-119): Cosine annealing, lr 从 base 余弦衰减到 0
    """
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

    warmup = LinearLR(optimizer, start_factor=0.01, total_iters=args.warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=args.epochs - args.warmup_epochs)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[args.warmup_epochs])

    logging.info(f"调度: Linear Warmup {args.warmup_epochs} epochs + Cosine Annealing")
    return scheduler


# ---------------------------------------------------------------------------
# 训练引擎 (Phase 2a: CE + Triplet + Center Loss)
# ---------------------------------------------------------------------------
def build_engine(datamanager, model, optimizer, scheduler, center_loss, center_optimizer, args):
    """构建训练引擎 (自定义训练循环)。

    Loss 组合 (来自 reid-strong-baseline):
    - CrossEntropy(label_smooth=0.1): 用 BNNeck 后的 feat
    - TripletLoss(margin=0.3, batch_hard): 用 BN 前的 global_feat
    - CenterLoss(weight=0.0005): 用 BN 前的 global_feat

    Returns:
        (criterion_x, criterion_t, train_loader, test_loader)
    """
    # Loss 函数
    criterion_x = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    criterion_t = torchreid.losses.TripletLoss(margin=args.margin)

    # 训练/测试 DataLoader
    train_loader = datamanager.train_loader
    test_loader = datamanager.test_loader

    logging.info(f"Loss: CE(label_smooth=0.1) + Triplet(margin={args.margin}) + Center(weight={args.center_loss_weight})")
    return criterion_x, criterion_t, train_loader, test_loader


# ---------------------------------------------------------------------------
# 评估函数
# ---------------------------------------------------------------------------
def evaluate(model, test_loader, device, name="market1501"):
    """在测试集上评估模型 (自定义特征提取, 兼容 BNNeckWrapper)。"""
    model.eval()
    logging.info(f"评估 {name} ...")

    # test_loader 是 dict: {dataset_name: {"query": loader, "gallery": loader}}
    # 提取 query 和 gallery 特征
    query_loader = test_loader[name]["query"]
    gallery_loader = test_loader[name]["gallery"]

    def extract_features(loader):
        features, labels, camids = [], [], []
        with torch.no_grad():
            for batch in loader:
                imgs = batch["img"].to(device)
                feat = model(imgs)
                feat = F.normalize(feat, p=2, dim=1)
                features.append(feat.cpu())
                labels.append(batch["pid"])
                camids.append(batch["camid"])
        return torch.cat(features).numpy(), torch.cat(labels).numpy(), torch.cat(camids).numpy()

    q_feats, q_labels, q_camids = extract_features(query_loader)
    g_feats, g_labels, g_camids = extract_features(gallery_loader)

    # 计算相似度矩阵 (cosine similarity, 已L2归一化)
    # distmat = -similarity (距离 = -相似度)
    distmat = -(q_feats @ g_feats.T)  # (num_query, num_gallery)

    # 排除同一图片 (距离=0) 和同一 camera 的匹配
    matches = (q_labels[:, None] == g_labels[None, :])
    for i in range(len(q_labels)):
        same_cam = (q_camids[i] == g_camids)
        matches[i, same_cam] = False

    # 计算 Rank-1
    num_query = len(q_labels)
    rank1_count = 0
    for i in range(num_query):
        if matches[i].any():
            valid_dist = distmat[i].copy()
            valid_dist[~matches[i]] = np.inf
            nearest = np.argmin(valid_dist)
            if matches[i, nearest]:
                rank1_count += 1
    rank1 = rank1_count / num_query

    # 计算 mAP
    ap_sum = 0.0
    for i in range(num_query):
        if not matches[i].any():
            continue
        valid_dist = distmat[i].copy()
        valid_dist[~matches[i]] = np.inf
        sorted_idx = np.argsort(valid_dist)
        sorted_matches = matches[i, sorted_idx]
        tp = np.cumsum(sorted_matches)
        fp = np.cumsum(~sorted_matches)
        precision = tp / (tp + fp)
        recall = tp / matches[i].sum()
        ap = 0.0
        for r in np.arange(0, 1.1, 0.1):
            prec_at_r = precision[recall >= r]
            if len(prec_at_r) > 0:
                ap += np.max(prec_at_r) / 11
        ap_sum += ap
    mAP = ap_sum / num_query

    logging.info(f"  Rank-1: {rank1:.2%}, mAP: {mAP:.2%}")
    return rank1, mAP


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------
def main():
    args = parse_args()

    # 添加 center loss 参数
    args.center_loss_weight = 0.0005
    args.center_lr = 0.5

    # 日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    # 输出目录
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(__file__).resolve().parent.parent / "reid" / "outputs" / "resnet50_ibn_a_phase2a"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "model"
    model_dir.mkdir(exist_ok=True)

    # 设备
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        logging.warning("CUDA 不可用，回退到 CPU")
        device = "cpu"
    logging.info(f"设备: {device}")
    if device == "cuda":
        logging.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logging.info(f"显存: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB")

    # Windows 兼容
    if sys.platform == "win32":
        patch_dataloader_for_windows(torch)
        logging.info("Windows DataLoader 补丁已应用")

    # 随机种子
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed(args.seed)

    # 数据
    logging.info(f"构建数据管理器: {args.dataset}")
    datamanager = build_datamanager(args)

    # 模型 (BNNeck + Last Stride=1)
    logging.info(f"构建模型: {args.model} + BNNeck + Last Stride=1")
    model = build_model(datamanager.num_train_pids, args.model, args.pretrained)
    model = model.to(device)

    # Center Loss
    center_loss = CenterLoss(
        num_classes=datamanager.num_train_pids,
        feat_dim=2048,
        use_gpu=(device == "cuda"),
    ).to(device)

    # 恢复训练
    start_epoch = 0
    best_mAP = 0.0
    if args.resume:
        resume_path = Path(args.resume)
        if resume_path.exists():
            logging.info(f"恢复训练: {resume_path}")
            # 尝试加载 BNNeck 模型权重
            checkpoint = torch.load(str(resume_path), map_location="cpu")
            if "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
            else:
                state_dict = checkpoint
            # 过滤掉不匹配的 key (如旧的 classifier)
            model_state = model.state_dict()
            filtered = {k: v for k, v in state_dict.items() if k in model_state and v.shape == model_state[k].shape}
            model_state.update(filtered)
            model.load_state_dict(model_state)
            logging.info(f"加载了 {len(filtered)}/{len(state_dict)} 个权重")

            stem = resume_path.stem
            if "-" in stem:
                try:
                    start_epoch = int(stem.split("-")[-1])
                    logging.info(f"从 epoch {start_epoch} 继续")
                except ValueError:
                    pass
        else:
            logging.warning(f"checkpoint 不存在: {resume_path}，从头训练")

    # VRAM
    if device == "cuda":
        mem_mb = torch.cuda.memory_allocated() / (1024 * 1024)
        logging.info(f"模型显存: {mem_mb:.1f} MB")

    # 优化器
    main_optimizer, center_optimizer = build_optimizer(model, center_loss, args)
    scheduler = build_scheduler(main_optimizer, args)

    # Loss 函数
    criterion_x = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    criterion_t = torchreid.losses.TripletLoss(margin=args.margin)

    # 训练 DataLoader
    train_loader = datamanager.train_loader
    test_loader = datamanager.test_loader

    # 训练
    logging.info(f"Phase 2a 开始训练: {args.epochs} epochs, batch_size={args.batch_size}")
    logging.info(f"  BNNeck + Last Stride=1 + Center Loss(weight={args.center_loss_weight})")
    logging.info(f"输出目录: {output_dir}")
    train_start = time.time()

    for epoch in range(start_epoch, args.epochs):
        # ---- 训练 ----
        model.train()
        running_loss = 0.0
        running_ce = 0.0
        running_triplet = 0.0
        running_center = 0.0
        batch_count = 0

        for batch_idx, batch in enumerate(train_loader):
            imgs = batch["img"].to(device)
            labels = batch["pid"].to(device)

            # Forward: BNNeck 返回 (cls_score, global_feat)
            cls_score, global_feat = model(imgs)

            # Loss 计算
            loss_ce = criterion_x(cls_score, labels)
            loss_t = criterion_t(global_feat, labels)
            loss_center = center_loss(global_feat, labels)

            # 总 Loss
            loss = args.weight_x * loss_ce + args.weight_t * loss_t + args.center_loss_weight * loss_center

            # 反向传播
            main_optimizer.zero_grad()
            center_optimizer.zero_grad()
            loss.backward()

            # Center Loss 梯度缩放
            for param in center_loss.parameters():
                if param.grad is not None:
                    param.grad.data *= (1.0 / args.center_loss_weight)

            main_optimizer.step()
            center_optimizer.step()

            running_loss += loss.item()
            running_ce += loss_ce.item()
            running_triplet += loss_t.item()
            running_center += loss_center.item()
            batch_count += 1

            if (batch_idx + 1) % args.print_freq == 0:
                avg_loss = running_loss / batch_count
                avg_ce = running_ce / batch_count
                avg_t = running_triplet / batch_count
                avg_c = running_center / batch_count
                lr = main_optimizer.param_groups[0]["lr"]
                logging.info(
                    f"Epoch [{epoch+1}/{args.epochs}] Batch [{batch_idx+1}/{len(train_loader)}] "
                    f"Loss={avg_loss:.4f} CE={avg_ce:.4f} Triplet={avg_t:.4f} Center={avg_c:.4f} lr={lr:.6f}"
                )

        # 学习率调度
        scheduler.step()

        # ---- 评估 ----
        if (epoch + 1) % args.eval_freq == 0 or epoch == args.epochs - 1:
            rank1, mAP = evaluate(model, test_loader, device, name=datamanager.sources[0] if datamanager.sources else "test")

            # 保存 checkpoint
            ckpt_path = model_dir / f"model.pth.tar-{epoch + 1}"
            torch.save({"state_dict": model.state_dict(), "epoch": epoch + 1, "mAP": mAP}, str(ckpt_path))

            if mAP > best_mAP:
                best_mAP = mAP
                best_path = model_dir / "model_best.pth.tar"
                torch.save({"state_dict": model.state_dict(), "epoch": epoch + 1, "mAP": mAP}, str(best_path))
                logging.info(f"  新最佳模型: mAP={best_mAP:.2%}")

        # 每 10 epoch 保存
        if (epoch + 1) % 10 == 0:
            ckpt_path = model_dir / f"model.pth.tar-{epoch + 1}"
            torch.save({"state_dict": model.state_dict(), "epoch": epoch + 1}, str(ckpt_path))

    train_time = time.time() - train_start
    logging.info(f"训练完成: {train_time / 3600:.1f} 小时")

    # 最终评估
    rank1, mAP = evaluate(model, test_loader, device, name=datamanager.sources[0] if datamanager.sources else "test")
    logging.info(f"最终: Rank-1={rank1:.2%}, mAP={mAP:.2%}")

    # 训练报告
    report = {
        "model_name": args.model,
        "phase": "2a_bnnneck_laststride_center",
        "dataset": args.dataset,
        "num_train_pids": int(datamanager.num_train_pids),
        "num_train_cams": int(datamanager.num_train_cams),
        "epochs": args.epochs,
        "start_epoch": start_epoch,
        "batch_size": args.batch_size,
        "num_instances": args.num_instances,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "margin": args.margin,
        "center_loss_weight": args.center_loss_weight,
        "center_lr": args.center_lr,
        "staged_lr": args.staged_lr,
        "random_erase": args.random_erase,
        "bnnneck": True,
        "last_stride_one": True,
        "final_rank1": float(rank1),
        "final_mAP": float(mAP),
        "best_mAP": float(best_mAP),
        "device": device,
        "train_time_hours": round(train_time / 3600, 2),
        "output_dir": str(output_dir),
    }
    report_path = output_dir / "train_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logging.info(f"训练报告: {report_path}")


if __name__ == "__main__":
    main()
