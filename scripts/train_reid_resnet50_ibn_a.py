"""Train ResNet50-IBN-a for person ReID.

Phase 1: Market-1501 + DukeMTMC-reID
Target: Market mAP > 80%, Duke mAP > 70%

Usage:
    python scripts/train_reid_resnet50_ibn_a.py --epochs 120 --batch-size 64
    python scripts/train_reid_resnet50_ibn_a.py --dataset market1501 --epochs 60
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torchreid
from torchreid.data import ImageDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Train ResNet50-IBN-a for ReID")
    parser.add_argument("--dataset", default="market1501", choices=["market1501", "duke", "combined"])
    parser.add_argument("--data-root", default=None, help="Root dir for dataset (auto-downloaded if None)")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-instances", type=int, default=4, help="P/K sampler: K images per identity")
    parser.add_argument("--lr", type=float, default=0.00035)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume", default=None, help="Resume from checkpoint")
    parser.add_argument("--eval-only", action="store_true")
    return parser.parse_args()


def download_dataset(name, root):
    """Download dataset using torchreid built-in downloader."""
    try:
        if name == "market1501":
            torchreid.data.datasets.image.market1501.Market1501(root=root, download=True)
            return True
        elif name == "duke":
            torchreid.data.datasets.image.duke.DukeMTMCReID(root=root, download=True)
            return True
    except Exception as e:
        print(f"[WARN] Failed to download {name}: {e}")
        return False
    return False


def build_datamanager(args):
    """Build torchreid DataManagers for train/test."""
    datasets = []
    if args.dataset == "combined":
        datasets = ["market1501", "duke"]
    else:
        datasets = [args.dataset]

    root = args.data_root or str(Path(__file__).resolve().parent.parent / "reid" / "data")

    datamanager = torchreid.data.DataManager(
        dataset_names=datasets,
        root=root,
        height=256,
        width=128,
        batch_size_train=args.batch_size,
        batch_size_test=100,
        transforms=["random_flip", "random_crop", "random_erase", "color_jitter"],
        num_instances=args.num_instances,
        train_sampler="RandomIdentitySampler",
    )
    return datamanager


def build_model(datamanager, pretrained=True):
    """Build ResNet50-IBN-a model."""
    model = torchreid.models.build_model(
        name="resnet50_ibn_a",
        num_classes=datamanager.num_train_pids,
        loss="triplet",
        pretrained=pretrained,
    )
    return model


def build_optimizer(model, lr, weight_decay):
    """Build optimizer with staged learning rates."""
    params = []
    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue
        # Lower LR for backbone, full LR for classifier
        if "classifier" in key or "fc" in key:
            params.append({"params": value, "lr": lr, "weight_decay": weight_decay})
        else:
            params.append({"params": value, "lr": lr * 0.1, "weight_decay": weight_decay})

    optimizer = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    return optimizer


def build_scheduler(optimizer, warmup_epochs, total_epochs):
    """Build warmup + cosine annealing scheduler."""
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

    warmup = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=total_epochs - warmup_epochs)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])
    return scheduler


def main():
    args = parse_args()

    # Output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(__file__).resolve().parent.parent / "reid" / "outputs" / "resnet50_ibn_a_phase1"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "model"
    model_dir.mkdir(exist_ok=True)

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device = {device}")
    if device == "cuda":
        print(f"gpu_name = {torch.cuda.get_device_name(0)}")
        print(f"gpu_memory_gb = {torch.cuda.get_device_properties(0).total_mem / (1024**3):.1f}")

    # Data
    print(f"dataset = {args.dataset}")
    print(f"building datamanager ...")
    datamanager = build_datamanager(args)
    print(f"num_train_pids = {datamanager.num_train_pids}")
    print(f"num_train_images = {datamanager.num_train_images}")

    # Model
    print("building model resnet50_ibn_a ...")
    model = build_model(datamanager, pretrained=True)
    model = model.to(device)

    # VRAM check after model load
    if device == "cuda":
        allocated_mb = torch.cuda.memory_allocated() / (1024 * 1024)
        print(f"model_vram_mb = {allocated_mb:.1f}")

    # Optimizer & scheduler
    optimizer = build_optimizer(model, args.lr, args.weight_decay)
    scheduler = build_scheduler(optimizer, args.warmup_epochs, args.epochs)

    # Engine
    engine = torchreid.engine.ImageTripletEngine(
        datamanager=datamanager,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        label_smooth=True,
        mixer_batch_size=0,
        pair_type="none",
        metric_loss_type="triplet",
        with_classfier_loss=True,
    )

    # Resume
    start_epoch = 0
    best_mAP = 0.0
    if args.resume and Path(args.resume).exists():
        engine.load_checkpoint(args.resume)
        print(f"resumed from {args.resume}")

    # Train
    print(f"epochs = {args.epochs}")
    print(f"batch_size = {args.batch_size}")
    print(f"num_instances = {args.num_instances}")
    print(f"lr = {args.lr}")
    print(f"warmup_epochs = {args.warmup_epochs}")
    print(f"starting training ...")

    train_start = time.time()
    for epoch in range(start_epoch, args.epochs):
        engine.train(epoch=epoch, max_epoch=args.epochs, print_freq=50, save_license=False)

        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            ckpt_path = model_dir / f"model.pth.tar-{epoch + 1}"
            engine.save_checkpoint(ckpt_path)

        # Evaluate every 20 epochs
        if (epoch + 1) % 20 == 0 or epoch == args.epochs - 1:
            rank1, mAP = engine.test(epoch=epoch)
            print(f"epoch {epoch + 1}: Rank-1={rank1:.2%}, mAP={mAP:.2%}")

            if mAP > best_mAP:
                best_mAP = mAP
                best_path = model_dir / "model_best.pth.tar"
                engine.save_checkpoint(best_path)
                print(f"new best model saved: mAP={best_mAP:.2%}")

    train_time = time.time() - train_start
    print(f"training complete in {train_time / 3600:.1f} hours")

    # Final evaluation
    rank1, mAP = engine.test(epoch=args.epochs - 1)
    print(f"final: Rank-1={rank1:.2%}, mAP={mAP:.2%}")

    # Save train report
    report = {
        "model_name": "resnet50_ibn_a",
        "num_train_pids": int(datamanager.num_train_pids),
        "num_train_images": int(datamanager.num_train_images),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_instances": args.num_instances,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "final_rank1": float(rank1),
        "final_mAP": float(mAP),
        "best_mAP": float(best_mAP),
        "train_time_hours": round(train_time / 3600, 2),
        "dataset": args.dataset,
        "device": device,
    }
    report_path = output_dir / "train_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"train report saved to {report_path}")

    # Final best model
    best_path = model_dir / "model_best.pth.tar"
    if best_path.exists():
        print(f"best model: {best_path}")
        print(f"best mAP: {best_mAP:.2%}")


if __name__ == "__main__":
    main()
