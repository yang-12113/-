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
import torchreid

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
                    help="Random Erasing 概率 (BOT trick: +4-5% mAP)")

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
    logging.info(f"训练图片数: {datamanager.num_train_images}")
    logging.info(f"采样: RandomIdentitySampler(P={args.batch_size // args.num_instances}, K={args.num_instances})")
    logging.info(f"增强: {transforms}")

    return datamanager


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------
def build_model(num_classes: int, model_name: str, pretrained: bool) -> torch.nn.Module:
    """构建 ReID 模型。

    resnet50_ibn_a:
    - ResNet50 backbone + IBN-a (Instance-Batch Normalization)
    - IBN-a 在前几层用 InstanceNorm, 后面用 BatchNorm
    - 提供更好的跨域泛化能力 (论文: arxiv 1807.09740)
    - 参数量: 25.6M, 推理: ~40-50 FPS (RTX 4060)
    - 输出: 2048-dim 全局特征 (经过 BNNeck 后 2048-dim)
    """
    model = torchreid.models.build_model(
        name=model_name,
        num_classes=num_classes,
        loss="triplet",  # 启用分类头 + 特征头
        pretrained=pretrained,
    )
    return model


# ---------------------------------------------------------------------------
# 优化器 (分层学习率)
# ---------------------------------------------------------------------------
def build_optimizer(model: torch.nn.Module, args) -> torch.optim.Adam:
    """构建 Adam 优化器，分层学习率。

    策略 (来自 reid-strong-baseline):
    - Backbone (卷积层): lr × 0.1 (慢学习，保留预训练特征)
    - Classifier (全连接层): lr × 1.0 (快学习，适应新身份)
    """
    params = []
    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue
        if "classifier" in key or "fc" in key:
            params.append({"params": value, "lr": args.lr, "weight_decay": args.weight_decay})
        else:
            params.append({"params": value, "lr": args.lr * 0.1, "weight_decay": args.weight_decay})

    optimizer = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    logging.info(f"优化器: Adam, lr={args.lr}, staged_lr=True (backbone 0.1x)")
    return optimizer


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
# 训练引擎
# ---------------------------------------------------------------------------
def build_engine(datamanager, model, optimizer, scheduler, args) -> torchreid.engine.ImageTripletEngine:
    """构建训练引擎。

    ImageTripletEngine = CrossEntropy(label_smooth) + TripletLoss(batch_hard)
    - CrossEntropy: eps=0.1 (label smoothing, BOT trick)
    - TripletLoss: margin=0.3, Batch Hard 策略
    - weight_t=1.0, weight_x=1.0: 两个 loss 等权
    """
    engine = torchreid.engine.ImageTripletEngine(
        datamanager=datamanager,
        model=model,
        optimizer=optimizer,
        margin=args.margin,
        weight_t=args.weight_t,
        weight_x=args.weight_x,
        scheduler=scheduler,
        use_gpu=(args.device == "cuda"),
        label_smooth=True,
    )
    logging.info(f"引擎: ImageTripletEngine (CE + Triplet)")
    logging.info(f"  margin={args.margin}, weight_t={args.weight_t}, weight_x={args.weight_x}")
    logging.info(f"  label_smooth=True (eps=0.1)")
    return engine


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------
def main():
    args = parse_args()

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
        output_dir = Path(__file__).resolve().parent.parent / "reid" / "outputs" / "resnet50_ibn_a_phase1"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 设备
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        logging.warning("CUDA 不可用，回退到 CPU")
        device = "cpu"
    logging.info(f"设备: {device}")
    if device == "cuda":
        logging.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logging.info(f"显存: {torch.cuda.get_device_properties(0).total_mem / (1024**3):.1f} GB")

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

    # 模型
    logging.info(f"构建模型: {args.model}")
    model = build_model(datamanager.num_train_pids, args.model, args.pretrained)
    model = model.to(device)

    # 恢复训练
    start_epoch = 0
    if args.resume:
        resume_path = Path(args.resume)
        if resume_path.exists():
            logging.info(f"恢复训练: {resume_path}")
            torchreid.utils.load_pretrained_weights(model, str(resume_path))
            # 从文件名推断 epoch: model.pth.tar-120 → start_epoch=120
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

    # 优化器 & 调度器
    optimizer = build_optimizer(model, args)
    scheduler = build_scheduler(optimizer, args)

    # 引擎
    engine = build_engine(datamanager, model, optimizer, scheduler, args)

    # 训练
    logging.info(f"开始训练: {args.epochs} epochs, batch_size={args.batch_size}")
    logging.info(f"输出目录: {output_dir}")
    train_start = time.time()

    engine.run(
        save_dir=str(output_dir),
        max_epoch=args.epochs,
        start_epoch=start_epoch,
        print_freq=args.print_freq,
        eval_freq=args.eval_freq,
        start_eval=args.start_eval,
        test_only=False,
        ranks=[1, 5, 10, 20],
        rerank=False,
        normalize_feature=True,
    )

    train_time = time.time() - train_start
    logging.info(f"训练完成: {train_time / 3600:.1f} 小时")

    # 训练报告
    report = {
        "model_name": args.model,
        "dataset": args.dataset,
        "num_train_pids": int(datamanager.num_train_pids),
        "num_train_images": int(datamanager.num_train_images),
        "epochs": args.epochs,
        "start_epoch": start_epoch,
        "batch_size": args.batch_size,
        "num_instances": args.num_instances,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "margin": args.margin,
        "staged_lr": args.staged_lr,
        "random_erase": args.random_erase,
        "device": device,
        "train_time_hours": round(train_time / 3600, 2),
        "output_dir": str(output_dir),
    }
    report_path = output_dir / "train_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logging.info(f"训练报告: {report_path}")


if __name__ == "__main__":
    main()
