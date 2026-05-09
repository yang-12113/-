import logging

logger = logging.getLogger(__name__)
from pathlib import Path
import shutil
import random

random.seed(42)

ROOT = Path(r"D:\orchard_farmer_group1")
BUCKET_ROOT = ROOT / "raw" / "orchard_mining" / "buckets"
TO_LABEL_ROOT = ROOT / "raw" / "orchard_mining" / "to_label"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 这是“理想目标配额”
TARGET_PLAN = {
    "edge": 250,
    "close": 250,
    "crowd": 250,
    "tiny": 250,
    "empty": 200,
    "normal": 200,
}

def count_images(folder: Path):
    if not folder.exists():
        return 0
    return len([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])

def reset_dir(path: Path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)

def collect_images(folder: Path):
    if not folder.exists():
        return []
    return [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]

def main():
    bucket_names = ["edge", "close", "crowd", "tiny", "empty", "normal"]

    logger.info("=== 1) 六个桶当前图片数 ===")
    counts = {}
    for name in bucket_names:
        c = count_images(BUCKET_ROOT / name)
        counts[name] = c
        logger.info(f"{name:>6}: {c}")

    logger.info("\n=== 2) 自动生成 1400 张 orchard-only 标注计划 ===")
    # 先按目标配额取 min(目标, 实际)
    plan = {}
    for name in bucket_names:
        plan[name] = min(TARGET_PLAN[name], counts[name])

    planned_total = sum(plan.values())

    # 如果不足 1400，则按优先级把剩余图再补满
    # 优先级：crowd > edge > close > tiny > empty > normal
    priority = ["crowd", "edge", "close", "tiny", "empty", "normal"]
    target_total = 1400

    if planned_total < target_total:
        need = target_total - planned_total
        logger.info(f"当前按理想配额还差 {need} 张，将按优先级补齐。")
        for name in priority:
            can_add = counts[name] - plan[name]
            if can_add <= 0:
                continue
            add_now = min(can_add, need)
            plan[name] += add_now
            need -= add_now
            if need == 0:
                break

    final_total = sum(plan.values())

    for name in bucket_names:
        logger.info(f"{name:>6}: 计划标 {plan[name]} 张（可用 {counts[name]} 张）")
    logger.info(f"TOTAL : {final_total}")

    logger.info("\n=== 3) 复制待标注图片到 to_label 目录 ===")
    reset_dir(TO_LABEL_ROOT)

    for name in bucket_names:
        src_dir = BUCKET_ROOT / name
        dst_dir = TO_LABEL_ROOT / name
        dst_dir.mkdir(parents=True, exist_ok=True)

        imgs = collect_images(src_dir)
        k = min(plan[name], len(imgs))
        if len(imgs) > k:
            imgs = random.sample(imgs, k)

        for img in imgs:
            shutil.copy2(img, dst_dir / img.name)

        logger.info(f"{name:>6}: 已复制 {k} 张 -> {dst_dir}")

    logger.info("\n=== 4) 汇总 ===")
    logger.info(f"待标注总数: {sum(plan.values())}")
    logger.info(f"待标注目录: {TO_LABEL_ROOT}")

if __name__ == "__main__":
    main()
