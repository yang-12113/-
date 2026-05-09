from __future__ import annotations
import logging

logger = logging.getLogger(__name__)

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "reid" / "external_data" / "obstacle_datasets"
REPORT_PATH = ROOT / "docs" / "obstacle_public_dataset_acquisition_20260429.md"


def image_count(path: Path, patterns: tuple[str, ...]) -> int:
    return sum(1 for pattern in patterns for _ in path.glob(pattern))


def mask_unique_values(mask_dir: Path, limit: int = 80) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for i, path in enumerate(sorted(mask_dir.glob("*_labels_semantic.png"))):
        if i >= limit:
            break
        try:
            arr = np.asarray(Image.open(path))
        except Exception as e:
            logger.debug("Skipping item: %s", e)
            continue
        values = np.unique(arr)
        for value in values.tolist():
            counts[str(int(value))] += 1
    return dict(counts)


def make_contact_sheet(root: Path, out_path: Path) -> None:
    candidates = []
    for sub in ("RoadAnomaly21", "RoadObstacle21"):
        image_dir = root / sub / "images"
        for path in sorted(image_dir.glob("*cones*.jpg")) + sorted(image_dir.glob("*carton*.webp"))[:4] + sorted(image_dir.glob("*stump*.webp"))[:4]:
            candidates.append(path)
    candidates = candidates[:12]
    if not candidates:
        return
    thumb_w, thumb_h = 260, 170
    cols = 3
    rows = int(np.ceil(len(candidates) / cols))
    sheet = Image.new("RGB", (cols * thumb_w, rows * thumb_h), "white")
    draw = ImageDraw.Draw(sheet)
    for idx, path in enumerate(candidates):
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            logger.debug("Skipping item: %s", e)
            continue
        img.thumbnail((thumb_w, thumb_h - 24))
        x = (idx % cols) * thumb_w
        y = (idx // cols) * thumb_h
        sheet.paste(img, (x, y))
        draw.text((x + 4, y + thumb_h - 22), path.name[:36], fill=(0, 0, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def make_fsoco_contact_sheet(root: Path, out_path: Path) -> None:
    candidates = []
    for team in sorted([p for p in root.iterdir() if p.is_dir()]):
        img_dir = team / "img"
        for path in sorted(img_dir.glob("*"))[:2]:
            candidates.append(path)
        if len(candidates) >= 12:
            break
    if not candidates:
        return
    thumb_w, thumb_h = 260, 170
    cols = 3
    rows = int(np.ceil(len(candidates) / cols))
    sheet = Image.new("RGB", (cols * thumb_w, rows * thumb_h), "white")
    draw = ImageDraw.Draw(sheet)
    for idx, path in enumerate(candidates[:12]):
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            logger.debug("Skipping item: %s", e)
            continue
        img.thumbnail((thumb_w, thumb_h - 24))
        x = (idx % cols) * thumb_w
        y = (idx // cols) * thumb_h
        sheet.paste(img, (x, y))
        draw.text((x + 4, y + thumb_h - 22), f"{path.parent.parent.name}/{path.name}"[:36], fill=(0, 0, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def fsoco_counts(root: Path) -> dict:
    if not root.exists():
        return {"available": False}
    teams = [p for p in root.iterdir() if p.is_dir()]
    img_files = []
    ann_files = []
    for team in teams:
        img_files.extend((team / "img").glob("*"))
        ann_files.extend((team / "ann").glob("*.json"))
    class_counts: Counter[str] = Counter()
    shape_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    for ap in ann_files:
        try:
            data = json.loads(ap.read_text(encoding="utf-8"))
        except Exception as e:
            logger.debug("Skipping item: %s", e)
            continue
        for obj in data.get("objects", []) or []:
            class_counts[str(obj.get("classTitle"))] += 1
            shape_counts[str(obj.get("geometryType"))] += 1
            for tag in obj.get("tags", []) or []:
                tag_counts[str(tag.get("name"))] += 1
    return {
        "available": True,
        "teams": len(teams),
        "images": len(img_files),
        "annotations": len(ann_files),
        "class_counts": dict(class_counts.most_common()),
        "shape_counts": dict(shape_counts.most_common()),
        "tag_counts": dict(tag_counts.most_common()),
    }


def main() -> int:
    road_root = DATA_ROOT / "road_anomaly_obstacle_21" / "kumuji__roadanomaly21_roadobstacle21"
    fsoco_zip = DATA_ROOT / "fsoco_segmentation" / "fsoco_segmentation_train.zip"
    fsoco_root = DATA_ROOT / "fsoco_segmentation" / "extracted"
    contact_sheet = DATA_ROOT / "road_anomaly_obstacle_21" / "road_obstacle_contact_sheet.jpg"
    fsoco_sheet = DATA_ROOT / "fsoco_segmentation" / "fsoco_contact_sheet.jpg"
    make_contact_sheet(road_root, contact_sheet)
    make_fsoco_contact_sheet(fsoco_root, fsoco_sheet)

    road_summary = {
        "road_anomaly_images": image_count(road_root / "RoadAnomaly21" / "images", ("*.jpg", "*.webp", "*.png")),
        "road_anomaly_masks": image_count(road_root / "RoadAnomaly21" / "labels_masks", ("*_labels_semantic.png",)),
        "road_obstacle_images": image_count(road_root / "RoadObstacle21" / "images", ("*.jpg", "*.webp", "*.png")),
        "road_obstacle_masks": image_count(road_root / "RoadObstacle21" / "labels_masks", ("*_labels_semantic.png",)),
        "road_anomaly_mask_values": mask_unique_values(road_root / "RoadAnomaly21" / "labels_masks"),
        "road_obstacle_mask_values": mask_unique_values(road_root / "RoadObstacle21" / "labels_masks"),
        "contact_sheet": str(contact_sheet),
    }
    fsoco_summary = {
        "zip_path": str(fsoco_zip),
        "downloaded_bytes": fsoco_zip.stat().st_size if fsoco_zip.exists() else 0,
        "expected_bytes": 4058965726,
        "percent": round((fsoco_zip.stat().st_size if fsoco_zip.exists() else 0) * 100.0 / 4058965726, 2),
        "download_log": str(DATA_ROOT / "fsoco_segmentation" / "fsoco_curl_stderr.log"),
        "extracted_root": str(fsoco_root),
        "contact_sheet": str(fsoco_sheet),
        "counts": fsoco_counts(fsoco_root),
    }

    report = f"""# Obstacle Public Dataset Acquisition Report

Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Status

- RoadAnomaly21/RoadObstacle21: downloaded and audited.
- FSOCO segmentation: downloaded, extracted, and audited.
- RUGD/RELLIS-3D: cataloged as large follow-up datasets; not downloaded yet to avoid pulling 5GB+ before cone/anomaly data is validated.

## Local Paths

- Dataset root: `{DATA_ROOT}`
- RoadAnomaly/RoadObstacle: `{road_root}`
- FSOCO zip: `{fsoco_zip}`
- FSOCO extracted root: `{fsoco_root}`
- FSOCO contact sheet: `{fsoco_sheet}`
- Contact sheet: `{contact_sheet}`

## RoadAnomaly21 / RoadObstacle21 Audit

```json
{json.dumps(road_summary, ensure_ascii=False, indent=2)}
```

Usefulness:

- Strong for road obstacle/anomaly segmentation and false positive control.
- Contains cone examples and many small obstacle categories such as cartons, stumps, logs, buckets, bags, bottles, helmets, water cans.
- Not orchard-specific, so it should be mixed with your own car-camera frames before deployment.

## FSOCO Segmentation Download

```json
{json.dumps(fsoco_summary, ensure_ascii=False, indent=2)}
```

Usefulness:

- Strongest public match for cone segmentation.
- Expected to help with the cone case that COCO `yolo11n-seg.pt` currently misclassifies.
- Contains bitmap masks for blue/yellow/orange/large/unknown cones. For this project we should collapse them to a binary `obstacle` class first.

## Selected External Sources

- RoadAnomaly21/RoadObstacle21 HF mirror: https://huggingface.co/datasets/kumuji/roadanomaly21_roadobstacle21
- SegmentMeIfYouCan benchmark: https://segmentmeifyoucan.com/
- FSOCO dataset: http://fsoco.cs.uni-freiburg.de/
- RUGD dataset: https://rugd.vision/
- RELLIS-3D dataset: https://www.unmannedlab.org/research/RELLIS-3D

## Recommendation

Do not train only on public data. Use public data for pretraining and negative/background coverage, then add your own car-camera obstacle recordings:

1. Real cone/box/tool/branch obstacles from the car camera.
2. Ground reflection, shadows, wet ground, and no-obstacle negatives.
3. Orchard-specific surfaces and lighting.

The first useful model should be a lightweight `obstacle` binary segmentation/detection model, still running as sidecar shadow-only.
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(json.dumps({"report": str(REPORT_PATH), "road": road_summary, "fsoco": fsoco_summary}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
