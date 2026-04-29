from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REVIEW = ROOT / "reid" / "data" / "obstacle_seg_yolo" / "obstacle_binary_v1" / "review_queue"
DEFAULT_OUT = ROOT / "reid" / "data" / "obstacle_seg_review" / "prelabel_candidates"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prelabel obstacle review queue with a trained segmentation candidate.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--review-queue", default=str(DEFAULT_REVIEW))
    parser.add_argument("--out-root", default=str(DEFAULT_OUT))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.60)
    parser.add_argument("--device", default="0")
    parser.add_argument("--max-images", type=int, default=300)
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def safe_clean(out_root: Path) -> None:
    allowed = (ROOT / "reid" / "data" / "obstacle_seg_review").resolve()
    out_root = out_root.resolve()
    if out_root.exists():
        if allowed not in out_root.parents:
            raise RuntimeError(f"Refusing to clean unsafe path: {out_root}")
        shutil.rmtree(out_root)


def read_manifest(review_queue: Path) -> list[dict[str, Any]]:
    manifest = review_queue / "review_manifest.json"
    if manifest.exists():
        return json.loads(manifest.read_text(encoding="utf-8", errors="replace"))
    rows = []
    for image in sorted((review_queue / "images").glob("*")):
        if image.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            rows.append({"review_image": str(image), "reason": "unmanifested"})
    return rows


def result_to_yolo_lines(result: Any) -> list[str]:
    masks = getattr(result, "masks", None)
    if masks is None or getattr(masks, "xyn", None) is None:
        return []
    lines: list[str] = []
    for polygon in masks.xyn:
        points = []
        for x, y in polygon:
            x = min(1.0, max(0.0, float(x)))
            y = min(1.0, max(0.0, float(y)))
            points.append(f"{x:.6f}")
            points.append(f"{y:.6f}")
        if len(points) >= 6:
            lines.append("0 " + " ".join(points))
    return lines


def main() -> int:
    args = parse_args()
    model_path = Path(args.model)
    review_queue = Path(args.review_queue)
    out_root = Path(args.out_root)
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    if not review_queue.exists():
        raise FileNotFoundError(review_queue)
    if args.clean:
        safe_clean(out_root)
    image_out = out_root / "images"
    label_out = out_root / "labels"
    image_out.mkdir(parents=True, exist_ok=True)
    label_out.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(model_path))
    rows = read_manifest(review_queue)[: max(1, int(args.max_images))]
    summary_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, 1):
        src = Path(str(row.get("review_image") or ""))
        if not src.exists():
            continue
        out_name = f"{idx:04d}_{src.name}"
        dst_img = image_out / out_name
        shutil.copy2(src, dst_img)
        result = model.predict(
            str(src),
            imgsz=int(args.imgsz),
            conf=float(args.conf),
            iou=float(args.iou),
            device=str(args.device),
            verbose=False,
        )[0]
        lines = result_to_yolo_lines(result)
        dst_label = label_out / f"{dst_img.stem}.txt"
        dst_label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        summary_rows.append(
            {
                "order": idx,
                "source_image": str(src),
                "prelabel_image": str(dst_img),
                "prelabel_label": str(dst_label),
                "predicted_objects": len(lines),
                "review_reason": row.get("reason"),
                "recommended_action": "inspect and correct before copying to manual_yolo; do not train unreviewed labels",
            }
        )

    summary = {
        "created_at_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": str(model_path),
        "review_queue": str(review_queue),
        "out_root": str(out_root),
        "images": len(summary_rows),
        "predicted_positive_images": sum(1 for r in summary_rows if int(r["predicted_objects"]) > 0),
        "manual_training_target": str(ROOT / "reid" / "data" / "obstacle_seg_review" / "manual_yolo"),
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "prelabel_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "prelabel_manifest.json").write_text(json.dumps(summary_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    if summary_rows:
        with (out_root / "prelabel_manifest.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
