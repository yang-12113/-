from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import cv2
import torch
import yaml
from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML 不是 dict: {path}")
    return data


def resolve_dataset_root(data_yaml: Path, cfg: dict) -> Path:
    raw = cfg.get("path")
    if raw:
        p = Path(str(raw))
        if not p.is_absolute():
            p = (data_yaml.parent / p).resolve()
        return p.resolve()
    return data_yaml.parent.resolve()


def resolve_split(root: Path, raw_value):
    if isinstance(raw_value, list):
        raw_value = raw_value[0]
    p = Path(str(raw_value))
    if not p.is_absolute():
        p = (root / p).resolve()
    return p.resolve()


def collect_images(folder: Path) -> list[Path]:
    return sorted([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS])


def img_to_label(img: Path) -> Path:
    parts = list(img.parts)
    if "images" in parts:
        idx = parts.index("images")
        parts[idx] = "labels"
        return Path(*parts).with_suffix(".txt")
    return img.with_suffix(".txt")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str]) -> dict:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return {
            "cmd": cmd,
            "returncode": p.returncode,
            "stdout": p.stdout,
            "stderr": p.stderr,
        }
    except Exception as e:
        return {
            "cmd": cmd,
            "error": repr(e),
        }


def env_snapshot() -> dict:
    payload = {
        "python": sys.version,
        "torch": {
            "version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "torch_cuda": getattr(torch.version, "cuda", None),
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "device_name_0": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cudnn_enabled": torch.backends.cudnn.enabled,
            "cudnn_version": torch.backends.cudnn.version(),
        },
        "ultralytics_version": __import__("ultralytics").__version__,
    }
    payload["nvidia_smi"] = run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,utilization.memory,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    return payload


def dataset_integrity(data_yaml: Path) -> dict:
    cfg = read_yaml(data_yaml)
    root = resolve_dataset_root(data_yaml, cfg)
    train_dir = resolve_split(root, cfg["train"])
    val_dir = resolve_split(root, cfg["val"])

    train_images = collect_images(train_dir)
    val_images = collect_images(val_dir)

    train_hashes = {}
    train_missing_labels = []
    for p in train_images:
        lbl = img_to_label(p)
        if not lbl.exists():
            train_missing_labels.append(str(lbl))
        h = sha256_file(p)
        train_hashes.setdefault(h, []).append(str(p))

    val_hashes = {}
    val_missing_labels = []
    for p in val_images:
        lbl = img_to_label(p)
        if not lbl.exists():
            val_missing_labels.append(str(lbl))
        h = sha256_file(p)
        val_hashes.setdefault(h, []).append(str(p))

    train_internal_dup = [
        {"sha256": h, "images": paths}
        for h, paths in train_hashes.items()
        if len(paths) > 1
    ]
    val_internal_dup = [
        {"sha256": h, "images": paths}
        for h, paths in val_hashes.items()
        if len(paths) > 1
    ]

    train_val_dup = []
    for h, val_paths in val_hashes.items():
        if h in train_hashes:
            train_val_dup.append(
                {
                    "sha256": h,
                    "val_images": val_paths,
                    "train_images": train_hashes[h],
                }
            )

    return {
        "data_yaml": str(data_yaml),
        "dataset_root": str(root),
        "train_dir": str(train_dir),
        "val_dir": str(val_dir),
        "train_count": len(train_images),
        "val_count": len(val_images),
        "train_missing_label_count": len(train_missing_labels),
        "val_missing_label_count": len(val_missing_labels),
        "train_internal_sha_dup_count": len(train_internal_dup),
        "val_internal_sha_dup_count": len(val_internal_dup),
        "train_val_sha_dup_count": len(train_val_dup),
        "train_missing_label_examples": train_missing_labels[:20],
        "val_missing_label_examples": val_missing_labels[:20],
        "train_internal_sha_dup_examples": train_internal_dup[:10],
        "val_internal_sha_dup_examples": val_internal_dup[:10],
        "train_val_sha_dup_examples": train_val_dup[:10],
        "train_images": [str(p) for p in train_images[:5]],
        "val_images": [str(p) for p in val_images[:5]],
    }


def image_decode_bench(data_yaml: Path, imgsz: int, sample_count: int) -> dict:
    cfg = read_yaml(data_yaml)
    root = resolve_dataset_root(data_yaml, cfg)
    train_dir = resolve_split(root, cfg["train"])
    train_images = collect_images(train_dir)

    if not train_images:
        raise RuntimeError("train images 为空")

    sample = train_images if len(train_images) <= sample_count else random.sample(train_images, sample_count)

    per_image_ms = []
    resize_ms = []
    shapes = []

    for p in sample:
        t0 = time.perf_counter()
        img = cv2.imread(str(p))
        t1 = time.perf_counter()
        if img is None:
            continue
        h, w = img.shape[:2]
        shapes.append((w, h))
        _ = cv2.resize(img, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
        t2 = time.perf_counter()
        per_image_ms.append((t1 - t0) * 1000.0)
        resize_ms.append((t2 - t1) * 1000.0)

    widths = [x[0] for x in shapes]
    heights = [x[1] for x in shapes]

    return {
        "sample_count": len(per_image_ms),
        "decode_ms_avg": statistics.mean(per_image_ms) if per_image_ms else None,
        "decode_ms_p95": sorted(per_image_ms)[int(len(per_image_ms) * 0.95) - 1] if len(per_image_ms) >= 20 else None,
        "resize_ms_avg": statistics.mean(resize_ms) if resize_ms else None,
        "width_min": min(widths) if widths else None,
        "width_max": max(widths) if widths else None,
        "height_min": min(heights) if heights else None,
        "height_max": max(heights) if heights else None,
    }


def gpu_forward_bench(model_path: Path, imgsz: int, batch: int, iters: int) -> dict:
    if not torch.cuda.is_available():
        return {"status": "cuda_unavailable"}

    y = YOLO(str(model_path))
    net = y.model
    net.to("cuda")
    net.eval()

    x = torch.rand(batch, 3, imgsz, imgsz, device="cuda")

    with torch.inference_mode():
        for _ in range(5):
            _ = net(x)
        torch.cuda.synchronize()

        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = net(x)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)

    mem = torch.cuda.memory_allocated() / 1024 / 1024
    mem_reserved = torch.cuda.memory_reserved() / 1024 / 1024

    return {
        "iters": iters,
        "avg_ms": statistics.mean(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "gpu_mem_allocated_mb": mem,
        "gpu_mem_reserved_mb": mem_reserved,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-yaml", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--imgsz", type=int, default=896)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--sample-count", type=int, default=200)
    ap.add_argument("--forward-iters", type=int, default=30)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    random.seed(42)

    report = {
        "env": env_snapshot(),
        "dataset_integrity": dataset_integrity(Path(args.data_yaml).resolve()),
        "image_decode_bench": image_decode_bench(Path(args.data_yaml).resolve(), args.imgsz, args.sample_count),
        "gpu_forward_bench": gpu_forward_bench(Path(args.model).resolve(), args.imgsz, args.batch, args.forward_iters),
    }

    out_json = Path(args.out_json).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nREPORT_JSON={out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
