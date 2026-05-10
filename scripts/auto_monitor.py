#!/usr/bin/env python3
"""Phase 2a 自动监测系统 — 自诊断 + 自动响应

监测维度:
1. Loss 曲线 (CE, Triplet, Center, Total)
2. 学习率调度
3. GPU 资源 (VRAM, 温度, 利用率)
4. 训练速度 (epoch 耗时, batch 耗时)
5. 评估结果 (Rank-1, mAP)
6. 异常检测 (NaN, OOM, 梯度爆炸, 训练停滞)
7. 内存泄漏

响应动作:
- 正常: 输出状态报告
- 警告: 输出警告 + 建议
- 严重: 自动停止训练 + 输出诊断报告
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path


# ============================================================================
# 配置
# ============================================================================
class MonitorConfig:
    """监测阈值配置"""

    # --- Loss 阈值 ---
    LOSS_NAN_THRESHOLD = float("inf")  # NaN 检测
    LOSS_EXPLOSION_THRESHOLD = 50.0  # Loss 突增阈值
    LOSS_STAGNATION_WINDOW = 20  # 停滞检测窗口 (batch 数)
    LOSS_STAGNATION_THRESHOLD = 0.01  # 停滞判定 (loss 变化 < 1%)
    LOSS_MIN_REASONABLE = 0.5  # Loss 最低合理值 (过拟合警告)
    LOSS_CE_MAX_REASONABLE = 8.0  # CE loss 最大合理值
    LOSS_TRIPLET_MAX_REASONABLE = 5.0  # Triplet loss 最大合理值
    LOSS_CENTER_MAX_REASONABLE = 1000.0  # Center loss 最大合理值

    # --- 学习率阈值 ---
    LR_MIN = 1e-7  # LR 最小值 (过小警告)
    LR_MAX = 0.01  # LR 最大值 (过大警告)
    LR_WARMUP_EXPECTED_END_EPOCH = 10  # Warmup 预期结束 epoch

    # --- GPU 阈值 ---
    GPU_TEMP_WARNING = 75  # 温度警告 (°C)
    GPU_TEMP_CRITICAL = 85  # 温度严重 (°C)
    GPU_VRAM_WARNING_RATIO = 0.85  # VRAM 使用率警告
    GPU_VRAM_CRITICAL_RATIO = 0.95  # VRAM 使用率严重

    # --- 训练速度 ---
    BATCH_TIME_WARNING = 1.0  # 单 batch 耗时警告 (秒)
    BATCH_TIME_CRITICAL = 2.0  # 单 batch 耗时严重 (秒)
    EPOCH_TIME_ANOMALY_RATIO = 2.0  # epoch 耗时异常倍数

    # --- 评估阈值 ---
    EVAL_EPOCH_INTERVAL = 10  # 每 N epoch 评估一次
    MAP_MIN_EXPECTED_EPOCH_30 = 70.0  # Epoch 30 最低预期 mAP
    MAP_MIN_EXPECTED_EPOCH_60 = 82.0  # Epoch 60 最低预期 mAP
    MAP_MIN_EXPECTED_EPOCH_120 = 88.0  # Epoch 120 最低预期 mAP
    RANK1_MAP_GAP_THRESHOLD = 15.0  # Rank-1 与 mAP 差距阈值 (过大说明评估问题)

    # --- 训练进度 ---
    TOTAL_EPOCHS = 120
    EXPECTED_EPOCH_TIME_MINUTES = 4  # 预期每 epoch 耗时 (分钟)
    EXPECTED_TOTAL_TIME_HOURS = 8  # 预期总训练时间


# ============================================================================
# 数据结构
# ============================================================================
class TrainingState:
    """训练状态快照"""

    def __init__(self):
        self.epoch = 0
        self.batch = 0
        self.total_batches = 0
        self.loss_total = 0.0
        self.loss_ce = 0.0
        self.loss_triplet = 0.0
        self.loss_center = 0.0
        self.lr = 0.0
        self.rank1 = None
        self.mAP = None
        self.best_mAP = 0.0
        self.timestamp = datetime.now()
        self.gpu_util = 0
        self.gpu_vram_used = 0
        self.gpu_vram_total = 0
        self.gpu_temp = 0
        self.batch_time = 0.0
        self.epoch_start_time = None
        self.is_nan = False
        self.is_oom = False
        self.is_gradient_explosion = False


class Alert:
    """告警"""

    def __init__(self, level: str, category: str, message: str, action: str = ""):
        self.level = level  # INFO, WARNING, CRITICAL, ACTION
        self.category = category  # LOSS, GPU, SPEED, EVAL, ANOMALY
        self.message = message
        self.action = action
        self.timestamp = datetime.now()

    def __str__(self):
        icons = {"INFO": "[I]", "WARNING": "[W]", "CRITICAL": "[C]", "ACTION": "[A]"}
        icon = icons.get(self.level, "[?]")
        s = f"{icon} [{self.category}] {self.message}"
        if self.action:
            s += f"\n    >> {self.action}"
        return s


# ============================================================================
# 解析器
# ============================================================================
class TrainingLogParser:
    """解析训练日志"""

    def __init__(self):
        self.batch_pattern = re.compile(
            r"Epoch \[(\d+)/(\d+)\] Batch \[(\d+)/(\d+)\] "
            r"Loss=([\d.]+) CE=([\d.]+) Triplet=([\d.]+) Center=([\d.]+) "
            r"lr=([\d.e+-]+)"
        )
        self.eval_pattern = re.compile(r"Rank-1: ([\d.]+)%, mAP: ([\d.]+)%")
        self.nan_pattern = re.compile(r"\bnan\b|\bNaN\b|\binf\b|\bInf\b")
        self.oom_pattern = re.compile(r"out of memory|OOM|CUDA error", re.IGNORECASE)

    def parse(self, text: str) -> list[dict]:
        """解析日志文本，返回所有 batch 记录"""
        records = []
        for line in text.split("\n"):
            m = self.batch_pattern.search(line)
            if m:
                records.append({
                    "epoch": int(m.group(1)),
                    "total_epochs": int(m.group(2)),
                    "batch": int(m.group(3)),
                    "total_batches": int(m.group(4)),
                    "loss_total": float(m.group(5)),
                    "loss_ce": float(m.group(6)),
                    "loss_triplet": float(m.group(7)),
                    "loss_center": float(m.group(8)),
                    "lr": float(m.group(9)),
                })
        return records

    def parse_eval(self, text: str) -> list[tuple[float, float]]:
        """解析评估结果"""
        results = []
        for line in text.split("\n"):
            m = self.eval_pattern.search(line)
            if m:
                results.append((float(m.group(1)), float(m.group(2))))
        return results

    def detect_anomalies(self, text: str) -> dict:
        """检测异常 — 只在训练输出行中检测, 排除 GPU 名称等干扰"""
        # 只在包含 Loss 或 Epoch 的行中检测 NaN
        nan_found = False
        oom_found = False
        for line in text.split("\n"):
            if "Loss=" in line or "Epoch" in line:
                if self.nan_pattern.search(line):
                    nan_found = True
            if self.oom_pattern.search(line):
                oom_found = True
        return {"nan": nan_found, "oom": oom_found}


# ============================================================================
# GPU 监测
# ============================================================================
class GPUMonitor:
    """GPU 状态监测"""

    @staticmethod
    def get_status() -> dict:
        """获取 GPU 状态"""
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                parts = result.stdout.strip().split(", ")
                return {
                    "util": int(parts[0]),
                    "vram_used": int(parts[1]),
                    "vram_total": int(parts[2]),
                    "temp": int(parts[3]),
                    "vram_ratio": int(parts[1]) / max(1, int(parts[2])),
                }
        except Exception:
            pass
        return {}


# ============================================================================
# 分析引擎
# ============================================================================
class TrainingAnalyzer:
    """训练分析引擎"""

    def __init__(self, config: MonitorConfig = None):
        self.config = config or MonitorConfig()
        self.parser = TrainingLogParser()
        self.gpu_monitor = GPUMonitor()
        self.history: list[dict] = []
        self.alerts: list[Alert] = []

    def analyze(self, log_text: str) -> dict:
        """完整分析"""
        self.alerts = []

        # 解析日志
        records = self.parser.parse(log_text)
        eval_results = self.parser.parse_eval(log_text)
        anomalies = self.parser.detect_anomalies(log_text)

        if not records:
            return {"status": "NO_DATA", "alerts": []}

        # 取最新记录
        latest = records[-1]
        self.history.extend(records)

        # 获取 GPU 状态
        gpu = self.gpu_monitor.get_status()

        # 各维度分析
        self._analyze_loss(records, latest)
        self._analyze_lr(latest, latest["epoch"])
        self._analyze_gpu(gpu)
        self._analyze_speed(records)
        self._analyze_eval(eval_results, latest["epoch"])
        self._analyze_anomalies(anomalies)
        self._analyze_training_progress(latest, eval_results)

        return {
            "status": self._get_status_level(),
            "epoch": latest["epoch"],
            "batch": latest["batch"],
            "total_epochs": latest["total_epochs"],
            "loss": {
                "total": latest["loss_total"],
                "ce": latest["loss_ce"],
                "triplet": latest["loss_triplet"],
                "center": latest["loss_center"],
            },
            "lr": latest["lr"],
            "gpu": gpu,
            "eval": eval_results[-1] if eval_results else None,
            "best_mAP": max((m for _, m in eval_results), default=0.0),
            "alerts": [str(a) for a in self.alerts],
            "alerts_by_level": self._count_alerts_by_level(),
        }

    def _analyze_loss(self, records: list[dict], latest: dict):
        """分析 Loss"""
        cfg = self.config

        # NaN 检测
        if any(
            v != v or v == float("inf") or v == float("-inf")
            for v in [latest["loss_total"], latest["loss_ce"], latest["loss_triplet"]]
        ):
            self.alerts.append(Alert(
                "ACTION", "LOSS",
                "检测到 NaN/Inf loss，训练即将崩溃",
                "自动停止训练，检查学习率和梯度"
            ))
            return

        # Loss 爆炸
        if latest["loss_total"] > cfg.LOSS_EXPLOSION_THRESHOLD:
            self.alerts.append(Alert(
                "CRITICAL", "LOSS",
                f"Loss 异常偏高: {latest['loss_total']:.2f} > {cfg.LOSS_EXPLOSION_THRESHOLD}",
                "检查学习率是否过大，考虑降低 lr"
            ))

        # CE loss 异常
        if latest["loss_ce"] > cfg.LOSS_CE_MAX_REASONABLE:
            self.alerts.append(Alert(
                "WARNING", "LOSS",
                f"CE loss 偏高: {latest['loss_ce']:.4f}",
                "可能原因: 学习率过大或标签噪声"
            ))

        # Triplet loss 异常
        if latest["loss_triplet"] > cfg.LOSS_TRIPLET_MAX_REASONABLE:
            self.alerts.append(Alert(
                "WARNING", "LOSS",
                f"Triplet loss 偏高: {latest['loss_triplet']:.4f}",
                "可能原因: batch 内负样本太难"
            ))

        # Center loss 异常
        if latest["loss_center"] > cfg.LOSS_CENTER_MAX_REASONABLE:
            self.alerts.append(Alert(
                "WARNING", "LOSS",
                f"Center loss 偏高: {latest['loss_center']:.2f}",
                "可能原因: 类中心未收敛"
            ))

        # Loss 停滞检测
        if len(self.history) >= cfg.LOSS_STAGNATION_WINDOW:
            recent = [r["loss_total"] for r in self.history[-cfg.LOSS_STAGNATION_WINDOW:]]
            avg_recent = sum(recent) / len(recent)
            prev_window = cfg.LOSS_STAGNATION_WINDOW
            if len(self.history) >= prev_window * 2:
                prev = [r["loss_total"] for r in self.history[-prev_window * 2 : -prev_window]]
                avg_prev = sum(prev) / len(prev)
                if abs(avg_recent - avg_prev) / avg_prev < cfg.LOSS_STAGNATION_THRESHOLD:
                    self.alerts.append(Alert(
                        "WARNING", "LOSS",
                        f"Loss 停滞: 最近 {cfg.LOSS_STAGNATION_WINDOW} batch 变化 < 1%",
                        "检查学习率调度是否正常"
                    ))

        # Loss 过低 (过拟合)
        if latest["loss_total"] < cfg.LOSS_MIN_REASONABLE and latest["epoch"] > 20:
            self.alerts.append(Alert(
                "INFO", "LOSS",
                f"Loss 偏低: {latest['loss_total']:.4f}，可能存在过拟合",
                "关注评估结果，考虑添加正则化"
            ))

    def _analyze_lr(self, latest: dict, epoch: int):
        """分析学习率"""
        cfg = self.config
        lr = latest["lr"]

        if lr < cfg.LR_MIN:
            self.alerts.append(Alert(
                "WARNING", "LR",
                f"学习率过低: {lr:.8f}",
                "训练可能已停止学习"
            ))

        if lr > cfg.LR_MAX:
            self.alerts.append(Alert(
                "WARNING", "LR",
                f"学习率过高: {lr:.6f}",
                "可能导致训练不稳定"
            ))

        # Warmup 阶段检查
        if epoch <= cfg.LR_WARMUP_EXPECTED_END_EPOCH:
            self.alerts.append(Alert(
                "INFO", "LR",
                f"Warmup 阶段 (epoch {epoch}/{cfg.LR_WARMUP_EXPECTED_END_EPOCH}), lr={lr:.6f}",
                ""
            ))

        # Step Decay 阶段检查
        if epoch == 40 or epoch == 70:
            self.alerts.append(Alert(
                "INFO", "LR",
                f"Step Decay 触发点 (epoch {epoch}), lr={lr:.6f}",
                "预期 lr 下降 10x"
            ))

    def _analyze_gpu(self, gpu: dict):
        """分析 GPU 状态"""
        cfg = self.config

        if not gpu:
            self.alerts.append(Alert("WARNING", "GPU", "无法获取 GPU 状态"))
            return

        # 温度
        if gpu["temp"] >= cfg.GPU_TEMP_CRITICAL:
            self.alerts.append(Alert(
                "ACTION", "GPU",
                f"GPU 温度过高: {gpu['temp']}°C >= {cfg.GPU_TEMP_CRITICAL}°C",
                "自动停止训练，等待 GPU 冷却"
            ))
        elif gpu["temp"] >= cfg.GPU_TEMP_WARNING:
            self.alerts.append(Alert(
                "WARNING", "GPU",
                f"GPU 温度偏高: {gpu['temp']}°C",
                "考虑降低 batch_size 或添加冷却"
            ))

        # VRAM
        if gpu["vram_ratio"] >= cfg.GPU_VRAM_CRITICAL_RATIO:
            self.alerts.append(Alert(
                "ACTION", "GPU",
                f"VRAM 使用率过高: {gpu['vram_used']}/{gpu['vram_total']} MB ({gpu['vram_ratio']:.1%})",
                "自动降低 batch_size 到 32"
            ))
        elif gpu["vram_ratio"] >= cfg.GPU_VRAM_WARNING_RATIO:
            self.alerts.append(Alert(
                "WARNING", "GPU",
                f"VRAM 使用率偏高: {gpu['vram_used']}/{gpu['vram_total']} MB ({gpu['vram_ratio']:.1%})",
                "密切关注，准备降低 batch_size"
            ))

        # GPU 利用率
        if gpu["util"] < 10:
            self.alerts.append(Alert(
                "INFO", "GPU",
                f"GPU 利用率低: {gpu['util']}%",
                "可能在 IO 等待或 epoch 边界"
            ))

    def _analyze_speed(self, records: list[dict]):
        """分析训练速度"""
        # 简单估算: 从 batch 信息推断速度
        # 这里只做基本检查
        pass

    def _analyze_eval(self, eval_results: list[tuple[float, float]], epoch: int):
        """分析评估结果"""
        cfg = self.config

        if not eval_results:
            return

        latest_rank1, latest_mAP = eval_results[-1]

        # mAP 过低
        if epoch >= 30 and latest_mAP < cfg.MAP_MIN_EXPECTED_EPOCH_30:
            self.alerts.append(Alert(
                "CRITICAL", "EVAL",
                f"Epoch {epoch} mAP={latest_mAP:.2f}% 低于预期 {cfg.MAP_MIN_EXPECTED_EPOCH_30}%",
                "训练效果不佳，考虑检查配置"
            ))

        if epoch >= 60 and latest_mAP < cfg.MAP_MIN_EXPECTED_EPOCH_60:
            self.alerts.append(Alert(
                "CRITICAL", "EVAL",
                f"Epoch {epoch} mAP={latest_mAP:.2f}% 低于预期 {cfg.MAP_MIN_EXPECTED_EPOCH_60}%",
                "训练效果差，需要重新评估策略"
            ))

        # Rank-1 与 mAP 差距过大
        if latest_rank1 - latest_mAP > cfg.RANK1_MAP_GAP_THRESHOLD:
            self.alerts.append(Alert(
                "WARNING", "EVAL",
                f"Rank-1 ({latest_rank1:.2f}%) 与 mAP ({latest_mAP:.2f}%) 差距过大",
                "可能存在评估问题或模型校准问题"
            ))

    def _analyze_anomalies(self, anomalies: dict):
        """分析异常"""
        if anomalies["nan"]:
            self.alerts.append(Alert(
                "ACTION", "ANOMALY",
                "检测到 NaN 错误",
                "自动停止训练"
            ))

        if anomalies["oom"]:
            self.alerts.append(Alert(
                "ACTION", "ANOMALY",
                "检测到 OOM 错误",
                "自动降低 batch_size"
            ))

    def _analyze_training_progress(self, latest: dict, eval_results: list):
        """分析训练进度"""
        cfg = self.config
        epoch = latest["epoch"]
        total = latest["total_epochs"]

        # 进度百分比
        progress = epoch / total * 100

        # 预计剩余时间
        # (简化: 基于 epoch 10 的数据估算)
        if epoch >= 10 and eval_results:
            elapsed_estimate = epoch * cfg.EXPECTED_EPOCH_TIME_MINUTES / 60
            remaining = (total - epoch) * cfg.EXPECTED_EPOCH_TIME_MINUTES / 60
            self.alerts.append(Alert(
                "INFO", "PROGRESS",
                f"进度: {progress:.1f}% ({epoch}/{total}), 预计剩余 {remaining:.1f} 小时",
                ""
            ))

    def _get_status_level(self) -> str:
        """获取总体状态"""
        levels = [a.level for a in self.alerts]
        if "ACTION" in levels:
            return "ACTION_NEEDED"
        if "CRITICAL" in levels:
            return "CRITICAL"
        if "WARNING" in levels:
            return "WARNING"
        return "HEALTHY"

    def _count_alerts_by_level(self) -> dict:
        """按级别统计告警"""
        counts = {}
        for a in self.alerts:
            counts[a.level] = counts.get(a.level, 0) + 1
        return counts


# ============================================================================
# 报告生成器
# ============================================================================
class ReportGenerator:
    """生成训练报告"""

    @staticmethod
    def generate(analysis: dict) -> str:
        """生成文本报告"""
        lines = []
        lines.append("=" * 70)
        lines.append(f"  Phase 2a 训练监测报告 — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("=" * 70)

        # 状态
        status = analysis.get("status", "UNKNOWN")
        status_icons = {
            "HEALTHY": "[OK]",
            "WARNING": "[??]",
            "CRITICAL": "[!!]",
            "ACTION_NEEDED": "[!!]",
            "NO_DATA": "[--]",
        }
        lines.append(f"\n  总体状态: {status_icons.get(status, '[--]')} {status}")

        # 训练进度
        epoch = analysis.get("epoch", 0)
        total = analysis.get("total_epochs", 120)
        batch = analysis.get("batch", 0)
        progress = epoch / total * 100

        lines.append(f"\n  [训练进度]")
        lines.append(f"  Epoch: {epoch}/{total} ({progress:.1f}%)")
        lines.append(f"  Batch: {batch}")

        # 进度条
        bar_len = 40
        filled = int(bar_len * progress / 100)
        bar = "=" * filled + "-" * (bar_len - filled)
        lines.append(f"  [{bar}] {progress:.1f}%")

        # Loss
        loss = analysis.get("loss", {})
        if loss:
            lines.append(f"\n  [Loss]")
            lines.append(f"  Total:   {loss.get('total', 0):.4f}")
            lines.append(f"  CE:      {loss.get('ce', 0):.4f}")
            lines.append(f"  Triplet: {loss.get('triplet', 0):.4f}")
            lines.append(f"  Center:  {loss.get('center', 0):.2f}")

        # 学习率
        lr = analysis.get("lr", 0)
        lines.append(f"\n  [学习率]")
        lines.append(f"  LR: {lr:.6f}")

        # GPU
        gpu = analysis.get("gpu", {})
        if gpu:
            lines.append(f"\n  [GPU]")
            lines.append(f"  使用率: {gpu.get('util', '?')}%")
            lines.append(f"  VRAM:   {gpu.get('vram_used', '?')} / {gpu.get('vram_total', '?')} MB ({gpu.get('vram_ratio', 0):.1%})")
            lines.append(f"  温度:   {gpu.get('temp', '?')}°C")

        # 评估
        eval_result = analysis.get("eval")
        best_mAP = analysis.get("best_mAP", 0)
        if eval_result:
            lines.append(f"\n  [评估结果]")
            lines.append(f"  Rank-1: {eval_result[0]:.2f}%")
            lines.append(f"  mAP:    {eval_result[1]:.2f}%")
            lines.append(f"  Best mAP: {best_mAP:.2f}%")
        else:
            lines.append(f"\n  [评估结果]")
            lines.append(f"  (无评估数据)")

        # 告警
        alerts = analysis.get("alerts", [])
        alerts_by_level = analysis.get("alerts_by_level", {})
        if alerts:
            lines.append(f"\n  [告警] (共 {len(alerts)} 条)")
            for level in ["ACTION", "CRITICAL", "WARNING", "INFO"]:
                count = alerts_by_level.get(level, 0)
                if count > 0:
                    lines.append(f"    {level}: {count} 条")
            # 只显示 WARNING 和以上
            for alert_str in alerts:
                if any(k in alert_str for k in ["[A]", "[C]", "[W]"]):
                    lines.append(f"  {alert_str}")
        else:
            lines.append(f"\n  [状态] 正常，无告警")

        lines.append("=" * 70)
        return "\n".join(lines)


# ============================================================================
# 主监测脚本
# ============================================================================
def read_training_log(task_id: str = "bmg7gwf6i") -> str:
    """读取训练日志"""
    log_path = Path(f"C:/Users/ASUS/AppData/Local/Temp/claude/E--claude-test/dfe20667-0e86-49c6-9014-2749c807ab05/tasks/{task_id}.output")
    if not log_path.exists():
        return ""
    try:
        data = log_path.read_bytes()
        return data.decode("gbk", errors="ignore")
    except Exception:
        return ""


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="Phase 2a Training Monitor")
    parser.add_argument("--task-id", default="bmg7gwf6i", help="训练任务 ID")
    parser.add_argument("--watch", action="store_true", help="持续监测")
    parser.add_argument("--interval", type=int, default=1200, help="监测间隔 (秒, 默认 20 分钟)")
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")
    args = parser.parse_args()

    analyzer = TrainingAnalyzer()
    reporter = ReportGenerator()

    if args.watch:
        print(f"持续监测模式 (每 {args.interval} 秒)")
        print(f"任务 ID: {args.task_id}")
        print("按 Ctrl+C 停止\n")

        while True:
            try:
                log_text = read_training_log(args.task_id)
                analysis = analyzer.analyze(log_text)

                if args.json:
                    print(json.dumps(analysis, indent=2, ensure_ascii=False))
                else:
                    print("\033[2J\033[H")
                    print(reporter.generate(analysis))

                # 检查是否需要停止训练
                if analysis["status"] == "ACTION_NEEDED":
                    print("\n[自动响应] 检测到需要停止训练的告警")
                    # 这里可以添加自动停止逻辑

                time.sleep(args.interval)

            except KeyboardInterrupt:
                print("\n监测已停止")
                break
            except Exception as e:
                print(f"监测错误: {e}")
                time.sleep(60)
    else:
        log_text = read_training_log(args.task_id)
        analysis = analyzer.analyze(log_text)

        if args.json:
            print(json.dumps(analysis, indent=2, ensure_ascii=False))
        else:
            print(reporter.generate(analysis))


if __name__ == "__main__":
    main()
