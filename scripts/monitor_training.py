#!/usr/bin/env python3
"""训练监测脚本 — Phase 2a ReID Training Monitor

功能:
1. 实时追踪 Loss 趋势 (CE, Triplet, Center)
2. VRAM 使用监控
3. 异常检测 (NaN, OOM, 训练停滞)
4. 自动评估 checkpoint
5. 生成训练报告

Usage:
    # 监测最近的训练输出
    python scripts/monitor_training.py

    # 监测指定输出目录
    python scripts/monitor_training.py --output-dir reid/outputs/resnet50_ibn_a_phase2a

    # 持续监测 (每 5 分钟刷新)
    python scripts/monitor_training.py --watch --interval 300
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Training Monitor")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--watch", action="store_true", help="持续监测模式")
    p.add_argument("--interval", type=int, default=300, help="监测间隔 (秒)")
    return p.parse_args()


def find_latest_log(output_dir: Path) -> Path | None:
    """查找最新的训练日志文件。"""
    # 检查常见的日志位置
    candidates = [
        output_dir / "train.log",
        output_dir / "training.log",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def parse_training_output(output_text: str) -> dict:
    """解析训练输出，提取 loss、lr、epoch 等信息。"""
    result = {
        "epoch": 0,
        "batch": 0,
        "loss_total": None,
        "loss_ce": None,
        "loss_triplet": None,
        "loss_center": None,
        "lr": None,
        "rank1": None,
        "mAP": None,
        "best_mAP": None,
        "is_nan": False,
        "is_oom": False,
    }

    lines = output_text.strip().split("\n")
    for line in lines:
        # Epoch/Batch 信息
        m = re.search(r"Epoch \[(\d+)/(\d+)\] Batch \[(\d+)/(\d+)\]", line)
        if m:
            result["epoch"] = int(m.group(1))
            result["batch"] = int(m.group(4))

        # Loss 信息
        m = re.search(r"Loss=([\d.]+) CE=([\d.]+) Triplet=([\d.]+) Center=([\d.]+)", line)
        if m:
            result["loss_total"] = float(m.group(1))
            result["loss_ce"] = float(m.group(2))
            result["loss_triplet"] = float(m.group(3))
            result["loss_center"] = float(m.group(4))

        # 学习率
        m = re.search(r"lr=([\d.e+-]+)", line)
        if m:
            result["lr"] = float(m.group(1))

        # 评估结果
        m = re.search(r"Rank-1: ([\d.]+)%, mAP: ([\d.]+)%", line)
        if m:
            result["rank1"] = float(m.group(1))
            result["mAP"] = float(m.group(2))

        # 异常检测
        if "nan" in line.lower() or "NaN" in line:
            result["is_nan"] = True
        if "out of memory" in line.lower() or "OOM" in line:
            result["is_oom"] = True

    return result


def get_gpu_info() -> dict:
    """获取 GPU 使用信息 (nvidia-smi)。"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            parts = result.stdout.strip().split(", ")
            return {
                "gpu_util": int(parts[0]),
                "vram_used_mb": int(parts[1]),
                "vram_total_mb": int(parts[2]),
                "temperature": int(parts[3]),
            }
    except Exception:
        pass
    return {}


def check_training_health(info: dict, history: list) -> list[str]:
    """检查训练健康状态，返回告警列表。"""
    warnings = []

    # NaN 检测
    if info.get("is_nan"):
        warnings.append("CRITICAL: 检测到 NaN loss，训练可能崩溃")

    # OOM 检测
    if info.get("is_oom"):
        warnings.append("CRITICAL: 检测到 OOM，需要减小 batch_size")

    # Loss 异常
    if info.get("loss_total") is not None:
        if info["loss_total"] > 100:
            warnings.append(f"HIGH: Loss 异常偏高 ({info['loss_total']:.2f})")
        if info["loss_total"] < 0.01:
            warnings.append(f"MEDIUM: Loss 异常偏低 ({info['loss_total']:.4f})，可能过拟合")

    # Loss 停滞检测 (最近 10 个 batch)
    if len(history) >= 10:
        recent_losses = [h["loss_total"] for h in history[-10:] if h.get("loss_total") is not None]
        if len(recent_losses) >= 10:
            avg_recent = sum(recent_losses) / len(recent_losses)
            avg_prev = sum(h["loss_total"] for h in history[-20:-10] if h.get("loss_total") is not None) / max(1, len([h for h in history[-20:-10] if h.get("loss_total") is not None]))
            if avg_recent > avg_prev * 0.99:  # loss 减少不到 1%
                warnings.append(f"MEDIUM: Loss 停滞 (最近10 batch 均值 {avg_recent:.4f})")

    # GPU 温度
    gpu = get_gpu_info()
    if gpu.get("temperature", 0) > 85:
        warnings.append(f"HIGH: GPU 温度过高 ({gpu['temperature']}°C)")

    # VRAM 使用率
    if gpu.get("vram_used_mb", 0) > gpu.get("vram_total_mb", 1) * 0.95:
        warnings.append(f"HIGH: VRAM 使用率 > 95% ({gpu['vram_used_mb']}/{gpu['vram_total_mb']} MB)")

    return warnings


def format_report(info: dict, warnings: list[str], gpu: dict) -> str:
    """格式化训练报告。"""
    lines = []
    lines.append("=" * 60)
    lines.append(f"Phase 2a ReID Training Monitor — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 60)

    # 训练进度
    lines.append(f"\n[训练进度]")
    lines.append(f"  Epoch: {info.get('epoch', '?')}")
    lines.append(f"  Batch: {info.get('batch', '?')}")

    # Loss
    lines.append(f"\n[Loss]")
    if info.get("loss_total") is not None:
        lines.append(f"  Total:   {info['loss_total']:.4f}")
        lines.append(f"  CE:      {info['loss_ce']:.4f}")
        lines.append(f"  Triplet: {info['loss_triplet']:.4f}")
        lines.append(f"  Center:  {info['loss_center']:.4f}")
    else:
        lines.append("  (无数据)")

    # 学习率
    lines.append(f"\n[学习率]")
    lines.append(f"  LR: {info.get('lr', '?')}")

    # 评估
    if info.get("rank1") is not None:
        lines.append(f"\n[评估结果]")
        lines.append(f"  Rank-1: {info['rank1']:.2%}")
        lines.append(f"  mAP:    {info['mAP']:.2%}")

    # GPU
    if gpu:
        lines.append(f"\n[GPU]")
        lines.append(f"  使用率: {gpu.get('gpu_util', '?')}%")
        lines.append(f"  VRAM:   {gpu.get('vram_used_mb', '?')} / {gpu.get('vram_total_mb', '?')} MB")
        lines.append(f"  温度:   {gpu.get('temperature', '?')}°C")

    # 告警
    if warnings:
        lines.append(f"\n[告警] ({len(warnings)})")
        for w in warnings:
            lines.append(f"  ⚠ {w}")
    else:
        lines.append(f"\n[状态] ✅ 正常")

    lines.append("=" * 60)
    return "\n".join(lines)


def main():
    args = parse_args()

    # 输出目录
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(__file__).resolve().parent.parent / "reid" / "outputs" / "resnet50_ibn_a_phase2a"

    # 查找最新日志
    log_file = find_latest_log(output_dir)

    # 历史记录
    history = []

    if args.watch:
        print(f"持续监测模式 (每 {args.interval} 秒刷新)")
        print(f"输出目录: {output_dir}")
        print(f"按 Ctrl+C 停止\n")

        while True:
            try:
                # 读取最新输出
                if log_file and log_file.exists():
                    text = log_file.read_text(encoding="utf-8", errors="ignore")
                else:
                    # 尝试从 checkpoint 目录获取信息
                    text = ""

                info = parse_training_output(text)
                gpu = get_gpu_info()
                warnings = check_training_health(info, history)

                # 清屏并打印报告
                print("\033[2J\033[H")  # ANSI clear screen
                print(format_report(info, warnings, gpu))

                # 记录历史
                if info.get("loss_total") is not None:
                    history.append(info)
                    if len(history) > 1000:
                        history = history[-500:]

                time.sleep(args.interval)

            except KeyboardInterrupt:
                print("\n监测已停止")
                break
            except Exception as e:
                print(f"监测错误: {e}")
                time.sleep(60)
    else:
        # 单次报告
        if log_file and log_file.exists():
            text = log_file.read_text(encoding="utf-8", errors="ignore")
        else:
            text = ""
            print(f"未找到日志文件: {log_file}")
            print(f"检查 checkpoint 目录: {output_dir / 'model'}")

        info = parse_training_output(text)
        gpu = get_gpu_info()
        warnings = check_training_health(info, history)
        print(format_report(info, warnings, gpu))


if __name__ == "__main__":
    main()
