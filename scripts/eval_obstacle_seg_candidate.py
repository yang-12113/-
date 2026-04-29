from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "reid" / "data" / "obstacle_seg_yolo" / "obstacle_binary_v1" / "data.yaml"
DEFAULT_OUT = ROOT / "reid" / "outputs" / "obstacle_seg_eval"
DEFAULT_RESULTS = ROOT / "reid" / "runtime" / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an obstacle segmentation candidate without touching runtime defaults.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.60)
    parser.add_argument("--device", default="0")
    parser.add_argument("--max-images", type=int, default=250)
    parser.add_argument("--max-video-frames", type=int, default=300)
    parser.add_argument("--video-stride", type=int, default=5)
    parser.add_argument("--video", action="append", default=[])
    return parser.parse_args()


def dataset_root_from_yaml(data_yaml: Path) -> Path:
    for line in data_yaml.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip().startswith("path:"):
            return Path(line.split(":", 1)[1].strip())
    return data_yaml.parent


def image_files(root: Path, split: str) -> list[Path]:
    img_dir = root / "images" / split
    if not img_dir.exists():
        return []
    return sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}])


def label_path(root: Path, split: str, image_path: Path) -> Path:
    return root / "labels" / split / f"{image_path.stem}.txt"


def has_label_objects(label: Path) -> bool:
    if not label.exists():
        return False
    return bool(label.read_text(encoding="utf-8", errors="replace").strip())


def latest_videos() -> list[Path]:
    candidates: list[Path] = []
    if DEFAULT_RESULTS.exists():
        for run in sorted(DEFAULT_RESULTS.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            for name in ("live_raw.mp4", "live_overlay.mp4"):
                p = run / name
                if p.exists() and p.stat().st_size > 1024:
                    candidates.append(p)
                    break
            if len(candidates) >= 3:
                break
    return candidates


def prediction_count(result: Any) -> int:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return 0
    try:
        return int(len(boxes))
    except TypeError:
        return 0


def evaluate_images(model: YOLO, data_root: Path, args: argparse.Namespace) -> dict[str, Any]:
    rows = []
    for split in ("val", "test"):
        for image_path in image_files(data_root, split):
            rows.append((split, image_path))
    rows = sorted(rows, key=lambda x: str(x[1]))[: max(1, int(args.max_images))]

    stats = Counter()
    examples: list[dict[str, Any]] = []
    latencies: list[float] = []
    for split, image_path in rows:
        label = label_path(data_root, split, image_path)
        gt_positive = has_label_objects(label)
        start = time.perf_counter()
        result = model.predict(
            str(image_path),
            imgsz=int(args.imgsz),
            conf=float(args.conf),
            iou=float(args.iou),
            device=str(args.device),
            verbose=False,
        )[0]
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        latencies.append(elapsed_ms)
        pred_count = prediction_count(result)
        stats[f"{split}_images"] += 1
        stats[f"{split}_gt_positive"] += int(gt_positive)
        stats[f"{split}_gt_empty"] += int(not gt_positive)
        stats[f"{split}_pred_positive"] += int(pred_count > 0)
        if not gt_positive and pred_count > 0:
            stats[f"{split}_false_positive_empty_label"] += 1
            if len(examples) < 12:
                examples.append({"split": split, "image": str(image_path), "pred_count": pred_count, "latency_ms": elapsed_ms})
        if gt_positive and pred_count == 0:
            stats[f"{split}_miss_positive_label"] += 1
            if len(examples) < 12:
                examples.append({"split": split, "image": str(image_path), "pred_count": pred_count, "latency_ms": elapsed_ms})

    return {
        "image_rows": len(rows),
        "stats": dict(stats),
        "latency_ms_avg": mean(latencies) if latencies else 0.0,
        "latency_ms_p95": percentile(latencies, 0.95),
        "examples": examples,
    }


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    vals = sorted(values)
    idx = min(len(vals) - 1, max(0, int(round((len(vals) - 1) * q))))
    return float(vals[idx])


def draw_masks(frame: np.ndarray, result: Any) -> np.ndarray:
    out = frame.copy()
    masks = getattr(result, "masks", None)
    if masks is not None and getattr(masks, "xy", None) is not None:
        for polygon in masks.xy[:8]:
            pts = np.asarray(polygon, dtype=np.int32)
            if len(pts) >= 3:
                cv2.polylines(out, [pts], True, (0, 255, 255), 3)
                overlay = out.copy()
                cv2.fillPoly(overlay, [pts], (0, 180, 255))
                out = cv2.addWeighted(overlay, 0.28, out, 0.72, 0)
    return out


def evaluate_videos(model: YOLO, videos: list[Path], out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    thumbs: list[Image.Image] = []
    for video in videos:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            rows.append({"video": str(video), "error": "open_failed"})
            continue
        frame_idx = 0
        processed = 0
        pred_frames = 0
        latencies: list[float] = []
        while processed < int(args.max_video_frames):
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if frame_idx % max(1, int(args.video_stride)) != 0:
                continue
            start = time.perf_counter()
            result = model.predict(frame, imgsz=int(args.imgsz), conf=float(args.conf), iou=float(args.iou), device=str(args.device), verbose=False)[0]
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            pred_count = prediction_count(result)
            latencies.append(elapsed_ms)
            processed += 1
            pred_frames += int(pred_count > 0)
            if pred_count > 0 and len(thumbs) < 12:
                vis = draw_masks(frame, result)
                rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                img.thumbnail((260, 170))
                thumbs.append(img.copy())
        cap.release()
        rows.append(
            {
                "video": str(video),
                "processed_frames": processed,
                "prediction_frames": pred_frames,
                "prediction_frame_rate": pred_frames / max(1, processed),
                "latency_ms_avg": mean(latencies) if latencies else 0.0,
                "latency_ms_p95": percentile(latencies, 0.95),
            }
        )

    if thumbs:
        sheet = Image.new("RGB", (260 * 3, 170 * int(np.ceil(len(thumbs) / 3))), "white")
        draw = ImageDraw.Draw(sheet)
        for i, thumb in enumerate(thumbs):
            x = (i % 3) * 260
            y = (i // 3) * 170
            sheet.paste(thumb, (x, y))
            draw.text((x + 4, y + 4), f"pred {i+1}", fill=(0, 0, 0))
        sheet.save(out_dir / "candidate_video_prediction_contact_sheet.jpg")
    return {"videos": rows, "contact_sheet": str(out_dir / "candidate_video_prediction_contact_sheet.jpg")}


def main() -> int:
    args = parse_args()
    model_path = Path(args.model)
    data_yaml = Path(args.data)
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    if not data_yaml.exists():
        raise FileNotFoundError(data_yaml)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_OUT / f"{model_path.stem}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = dataset_root_from_yaml(data_yaml)
    model = YOLO(str(model_path))

    val_result = model.val(data=str(data_yaml), imgsz=int(args.imgsz), device=str(args.device), split="val", project=str(out_dir), name="ultralytics_val", exist_ok=True)
    image_eval = evaluate_images(model, data_root, args)
    videos = [Path(v) for v in args.video] if args.video else latest_videos()
    video_eval = evaluate_videos(model, videos, out_dir, args)
    summary = {
        "created_at_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": str(model_path),
        "data": str(data_yaml),
        "out_dir": str(out_dir),
        "ultralytics_val": getattr(val_result, "results_dict", {}),
        "image_eval": image_eval,
        "video_eval": video_eval,
        "safety": {
            "shadow_only": True,
            "publishes_car_cmd_vel": False,
            "vehicle_command": None,
        },
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
