from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

from detector_mainline_common import CURRENT_MAINLINE_MODEL, PROJECT_ROOT, assert_project_venv, ensure_dir

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> int:
    assert_project_venv()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src",
        default=str((PROJECT_ROOT / "raw" / "orchard_mining" / "frames_dense").resolve()),
    )
    parser.add_argument(
        "--dst-root",
        default=str((PROJECT_ROOT / "raw" / "orchard_mining" / "buckets_dense" / CURRENT_MAINLINE_MODEL.parents[1].name).resolve()),
    )
    parser.add_argument("--model", default=str(CURRENT_MAINLINE_MODEL))
    parser.add_argument("--imgsz", type=int, default=896)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--iou", type=float, default=0.60)
    parser.add_argument("--device", default="0")
    parser.add_argument("--force-reset-dst", action="store_true")
    args = parser.parse_args()

    src = Path(args.src).resolve()
    dst_root = Path(args.dst_root).resolve()
    if dst_root.exists() and any(dst_root.iterdir()) and not args.force_reset_dst:
        raise FileExistsError(
            f"Destination is not empty: {dst_root}. Pass --force-reset-dst to clear only this bucket output root."
        )
    if dst_root.exists() and args.force_reset_dst:
        shutil.rmtree(dst_root)

    bucket_dirs = {}
    for name in ["edge", "close", "crowd", "tiny", "empty", "normal"]:
        bucket_dirs[name] = ensure_dir(dst_root / name)

    model = YOLO(str(Path(args.model).resolve()))
    summary = {key: 0 for key in bucket_dirs}

    for image in sorted(src.iterdir()):
        if image.suffix.lower() not in IMG_EXTS:
            continue

        result = model.predict(
            source=str(image),
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            verbose=False,
            device=args.device,
        )[0]

        boxes = []
        if result.boxes is not None and len(result.boxes) > 0:
            for x, y, w, h in result.boxes.xywhn.cpu().numpy():
                boxes.append((float(x), float(y), float(w), float(h)))

        if not boxes:
            bucket = "empty"
        else:
            crowd = len(boxes) >= 2
            edge = any(
                x - w / 2 <= 0.05 or x + w / 2 >= 0.95 or y - h / 2 <= 0.05 or y + h / 2 >= 0.95
                for x, y, w, h in boxes
            )
            close = any(w * h >= 0.18 or w >= 0.45 or h >= 0.75 for x, y, w, h in boxes)
            tiny = any(w * h <= 0.02 for x, y, w, h in boxes)

            if crowd:
                bucket = "crowd"
            elif close:
                bucket = "close"
            elif edge:
                bucket = "edge"
            elif tiny:
                bucket = "tiny"
            else:
                bucket = "normal"

        shutil.copy2(image, bucket_dirs[bucket] / image.name)
        summary[bucket] += 1

    report = {
        "src": str(src),
        "dst_root": str(dst_root),
        "model": str(Path(args.model).resolve()),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "device": args.device,
        "summary": summary,
    }
    report_path = dst_root / "bucket_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
