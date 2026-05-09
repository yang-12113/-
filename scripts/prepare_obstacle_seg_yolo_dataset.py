from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import logging
import shutil
import zlib

logger = logging.getLogger(__name__)
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PUBLIC_ROOT = ROOT / "reid" / "external_data" / "obstacle_datasets"
DEFAULT_OUTPUT_ROOT = ROOT / "reid" / "data" / "obstacle_seg_yolo" / "obstacle_binary_v1"
DEFAULT_RESULTS_ROOT = ROOT / "reid" / "runtime" / "results"
DEFAULT_MANUAL_ROOT = ROOT / "reid" / "data" / "obstacle_seg_review" / "manual_yolo"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CLASS_ID = 0
CLASS_NAME = "obstacle"

# RUGD provides RGB semantic masks. This palette is the public RUGD ontology
# used for RGB annotations; classes are pooled into binary obstacle/not-obstacle.
RUGD_RGB_TO_CLASS = {
    (0, 0, 0): "void",
    (108, 64, 20): "dirt",
    (255, 229, 204): "sand",
    (0, 102, 0): "grass",
    (0, 255, 0): "tree",
    (0, 153, 153): "pole",
    (0, 128, 255): "water",
    (0, 0, 255): "sky",
    (255, 255, 0): "vehicle",
    (255, 0, 127): "container",
    (64, 64, 64): "asphalt",
    (255, 128, 0): "gravel",
    (255, 0, 0): "mulch",
    (153, 76, 0): "rock-bed",
    (102, 102, 0): "log",
    (0, 255, 128): "bicycle",
    (204, 153, 255): "person",
    (102, 0, 204): "fence",
    (255, 153, 204): "bush",
    (0, 102, 102): "sign",
    (153, 204, 255): "rock",
    (102, 255, 255): "bridge",
    (101, 101, 11): "concrete",
    (114, 85, 47): "picnic-table",
    (128, 0, 0): "building",
}

RUGD_DEFAULT_POSITIVE_CLASSES = {
    "rock",
    "log",
    "pole",
    "container",
    "fence",
    "sign",
    "vehicle",
    "bicycle",
    "picnic-table",
    "building",
    "bridge",
}

RUGD_TRAVERSABLE_OR_BACKGROUND_CLASSES = {
    "void",
    "dirt",
    "sand",
    "grass",
    "tree",
    "water",
    "sky",
    "asphalt",
    "gravel",
    "mulch",
    "rock-bed",
    "person",
    "bush",
    "concrete",
}


@dataclass(frozen=True)
class DatasetItem:
    source: str
    source_group: str
    original_id: str
    image_path: Path
    label_lines: tuple[str, ...]
    split: str
    note: str = ""


def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()


def split_bucket(key: str, train_pct: int = 80, val_pct: int = 10) -> str:
    value = int(sha1_text(key)[:8], 16) % 100
    if value < train_pct:
        return "train"
    if value < train_pct + val_pct:
        return "val"
    return "test"


def ensure_clean_output(output_root: Path, clean: bool) -> None:
    output_root = output_root.resolve()
    allowed_parent = (ROOT / "reid" / "data" / "obstacle_seg_yolo").resolve()
    if clean and output_root.exists():
        if allowed_parent not in output_root.parents:
            raise RuntimeError(f"Refusing to clean unsafe output path: {output_root}")
        shutil.rmtree(output_root)
    for split in ("train", "val", "test"):
        (output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    (output_root / "review_queue" / "images").mkdir(parents=True, exist_ok=True)


def decode_supervisely_bitmap(data: str) -> np.ndarray:
    raw = base64.b64decode(data)
    try:
        raw = zlib.decompress(raw)
    except zlib.error:
        pass
    img = Image.open(io.BytesIO(raw))
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[2] >= 4:
        mask = arr[:, :, 3] > 0
    elif arr.ndim == 3:
        mask = np.any(arr[:, :, :3] > 0, axis=2)
    else:
        mask = arr > 0
    return mask.astype(np.uint8)


def simplify_contour(contour: np.ndarray, max_points: int) -> np.ndarray:
    if len(contour) <= 2:
        return contour
    perimeter = cv2.arcLength(contour, True)
    epsilon = max(0.5, 0.0025 * perimeter)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    points = approx.reshape(-1, 2)
    if len(points) > max_points:
        idx = np.linspace(0, len(points) - 1, max_points, dtype=np.int32)
        points = points[idx]
    return points


def mask_to_yolo_lines(
    mask: np.ndarray,
    *,
    image_width: int,
    image_height: int,
    origin_x: int = 0,
    origin_y: int = 0,
    min_area_px: float = 18.0,
    max_points: int = 120,
) -> list[str]:
    if mask.size == 0:
        return []
    binary = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines: list[str] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < float(min_area_px):
            continue
        points = simplify_contour(contour, max_points=max_points)
        if len(points) < 3:
            continue
        coords: list[str] = []
        for x, y in points:
            xn = min(1.0, max(0.0, (float(x) + origin_x) / max(1.0, float(image_width))))
            yn = min(1.0, max(0.0, (float(y) + origin_y) / max(1.0, float(image_height))))
            coords.append(f"{xn:.6f}")
            coords.append(f"{yn:.6f}")
        if len(coords) >= 6:
            lines.append(f"{CLASS_ID} " + " ".join(coords))
    return lines


def fsoco_items(public_root: Path, min_area_px: float, max_points: int) -> list[DatasetItem]:
    fsoco_root = public_root / "fsoco_segmentation" / "extracted"
    if not fsoco_root.exists():
        return []
    teams = sorted([p for p in fsoco_root.iterdir() if p.is_dir()])
    team_split = {team.name: split_bucket(f"fsoco:{team.name}") for team in teams}
    items: list[DatasetItem] = []
    for team in teams:
        ann_dir = team / "ann"
        img_dir = team / "img"
        if not ann_dir.exists() or not img_dir.exists():
            continue
        for ann_path in sorted(ann_dir.glob("*.json")):
            try:
                data = json.loads(ann_path.read_text(encoding="utf-8"))
            except Exception as e:
                logger.debug("Skipping FSOCO annotation %s: %s", ann_path, e)
                continue
            image_name = ann_path.stem
            image_path = img_dir / image_name
            if not image_path.exists():
                continue
            size = data.get("size") or {}
            width = int(size.get("width") or 0)
            height = int(size.get("height") or 0)
            if width <= 0 or height <= 0:
                with Image.open(image_path) as im:
                    width, height = im.size
            lines: list[str] = []
            for obj in data.get("objects", []) or []:
                class_title = str(obj.get("classTitle") or "")
                if not class_title.startswith("seg_"):
                    continue
                bitmap = obj.get("bitmap") or {}
                bitmap_data = bitmap.get("data")
                origin = bitmap.get("origin") or [0, 0]
                if not bitmap_data:
                    continue
                try:
                    patch_mask = decode_supervisely_bitmap(str(bitmap_data))
                    ox = int(origin[0])
                    oy = int(origin[1])
                    lines.extend(
                        mask_to_yolo_lines(
                            patch_mask,
                            image_width=width,
                            image_height=height,
                            origin_x=ox,
                            origin_y=oy,
                            min_area_px=min_area_px,
                            max_points=max_points,
                        )
                    )
                except Exception as e:
                    logger.debug("Skipping FSOCO polygon %s: %s", ann_path, e)
                    continue
            if not lines:
                continue
            items.append(
                DatasetItem(
                    source="fsoco_segmentation",
                    source_group=f"fsoco:{team.name}",
                    original_id=f"{team.name}/{image_name}",
                    image_path=image_path,
                    label_lines=tuple(lines),
                    split=team_split[team.name],
                    note="all seg_* cone classes collapsed to obstacle",
                )
            )
    return items


def find_image_by_stem(image_dir: Path, stem: str) -> Path | None:
    for suffix in (".webp", ".jpg", ".jpeg", ".png", ".bmp"):
        p = image_dir / f"{stem}{suffix}"
        if p.exists():
            return p
    return None


def road_items(public_root: Path, min_area_px: float, max_points: int) -> list[DatasetItem]:
    road_root = public_root / "road_anomaly_obstacle_21" / "kumuji__roadanomaly21_roadobstacle21"
    items: list[DatasetItem] = []
    for subset in ("RoadObstacle21", "RoadAnomaly21"):
        image_dir = road_root / subset / "images"
        mask_dir = road_root / subset / "labels_masks"
        if not image_dir.exists() or not mask_dir.exists():
            continue
        for mask_path in sorted(mask_dir.glob("*_labels_semantic.png")):
            if mask_path.name.endswith("_color.png"):
                continue
            stem = mask_path.name.replace("_labels_semantic.png", "")
            image_path = find_image_by_stem(image_dir, stem)
            if image_path is None:
                continue
            arr = np.asarray(Image.open(mask_path))
            obstacle_mask = np.logical_and(arr != 0, arr != 255).astype(np.uint8)
            if int(obstacle_mask.sum()) <= 0:
                continue
            with Image.open(image_path) as im:
                width, height = im.size
            lines = mask_to_yolo_lines(
                obstacle_mask,
                image_width=width,
                image_height=height,
                min_area_px=max(40.0, min_area_px),
                max_points=max_points,
            )
            if not lines:
                continue
            items.append(
                DatasetItem(
                    source=subset.lower(),
                    source_group=f"road:{subset}:{stem}",
                    original_id=f"{subset}/{stem}",
                    image_path=image_path,
                    label_lines=tuple(lines),
                    split=split_bucket(f"road:{subset}:{stem}", train_pct=70, val_pct=15),
                    note="semantic obstacle/anomaly mask converted to instance-like polygon",
                )
            )
    return items


def _is_probable_rugd_mask(path: Path) -> bool:
    parts = {p.lower() for p in path.parts}
    name = path.name.lower()
    if any(token in parts for token in {"ann", "anns", "annotation", "annotations", "label", "labels", "mask", "masks"}):
        return True
    return any(token in name for token in ("annotation", "label", "mask", "gt"))


def _is_probable_rugd_image(path: Path) -> bool:
    return not _is_probable_rugd_mask(path)


def _normalize_rugd_stem(stem: str) -> str:
    out = stem.lower()
    for token in ("_labels_semantic", "_label", "_labels", "_annotation", "_annotations", "_mask", "_gt", "_color"):
        out = out.replace(token, "")
    return out


def _rugd_sequence_name(path: Path) -> str:
    parts = [p for p in path.parts]
    for i, part in enumerate(parts):
        low = part.lower()
        if low in {"img", "image", "images", "ann", "annotation", "annotations", "label", "labels", "mask", "masks"} and i > 0:
            return parts[i - 1]
    if len(parts) >= 2:
        return parts[-2]
    return "unknown"


def _rugd_label_lines(
    mask_path: Path,
    *,
    image_width: int,
    image_height: int,
    positive_classes: set[str],
    min_area_px: float,
    max_points: int,
) -> tuple[list[str], dict[str, int]]:
    arr = np.asarray(Image.open(mask_path).convert("RGB"))
    lines: list[str] = []
    class_pixels: Counter[str] = Counter()
    for rgb, class_name in RUGD_RGB_TO_CLASS.items():
        class_mask = np.all(arr == np.asarray(rgb, dtype=np.uint8), axis=2)
        pixels = int(class_mask.sum())
        if pixels <= 0:
            continue
        class_pixels[class_name] += pixels
        if class_name not in positive_classes:
            continue
        lines.extend(
            mask_to_yolo_lines(
                class_mask.astype(np.uint8),
                image_width=image_width,
                image_height=image_height,
                min_area_px=max(80.0, min_area_px),
                max_points=max_points,
            )
        )
    return lines, dict(class_pixels)


def rugd_items(
    public_root: Path,
    min_area_px: float,
    max_points: int,
    *,
    positive_classes: set[str],
    max_empty_per_group: int,
    max_items: int,
) -> list[DatasetItem]:
    rugd_root = public_root / "rugd"
    extracted = rugd_root / "extracted"
    search_roots = [p for p in (extracted / "frames", extracted / "annotations", extracted / "sample", extracted) if p.exists()]
    if not search_roots:
        return []

    all_images: list[Path] = []
    for root in search_roots:
        all_images.extend([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES])
    masks = sorted([p for p in all_images if _is_probable_rugd_mask(p)])
    natural_images = sorted([p for p in all_images if _is_probable_rugd_image(p)])
    if not masks or not natural_images:
        return []

    image_by_stem: dict[str, list[Path]] = defaultdict(list)
    for image_path in natural_images:
        image_by_stem[_normalize_rugd_stem(image_path.stem)].append(image_path)

    items: list[DatasetItem] = []
    empty_by_group: Counter[str] = Counter()
    for mask_path in masks:
        key = _normalize_rugd_stem(mask_path.stem)
        candidates = image_by_stem.get(key) or []
        if not candidates:
            continue
        image_path = min(candidates, key=lambda p: abs(len(str(p)) - len(str(mask_path))))
        try:
            with Image.open(image_path) as im:
                width, height = im.size
            lines, class_pixels = _rugd_label_lines(
                mask_path,
                image_width=width,
                image_height=height,
                positive_classes=positive_classes,
                min_area_px=min_area_px,
                max_points=max_points,
            )
        except Exception as e:
            logger.debug("Skipping RUGD mask %s: %s", mask_path, e)
            continue

        sequence = _rugd_sequence_name(mask_path)
        source_group = f"rugd:{sequence}"
        if not lines:
            if max_empty_per_group <= 0 or empty_by_group[source_group] >= max_empty_per_group:
                continue
            known_pixels = sum(class_pixels.values())
            if known_pixels <= 0:
                continue
            empty_by_group[source_group] += 1

        items.append(
            DatasetItem(
                source="rugd",
                source_group=source_group,
                original_id=f"{sequence}/{mask_path.stem}",
                image_path=image_path,
                label_lines=tuple(lines),
                split=split_bucket(source_group, train_pct=64, val_pct=10),
                note=(
                    "RUGD RGB semantic mask pooled to binary obstacle; "
                    f"positive_classes={','.join(sorted(positive_classes))}"
                ),
            )
        )
        if max_items > 0 and len(items) >= max_items:
            break
    return items


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def local_negative_items(results_root: Path, max_items: int) -> list[DatasetItem]:
    if max_items <= 0 or not results_root.exists():
        return []
    records: list[tuple[Path, dict[str, Any]]] = []
    for run_dir in sorted(results_root.glob("obstacle_review_frames_*"), key=lambda p: p.stat().st_mtime, reverse=True):
        manifest = run_dir / "manifest.json"
        if not manifest.exists():
            continue
        try:
            rows = read_json(manifest)
        except Exception as e:
            logger.debug("Skipping manifest %s: %s", manifest, e)
            continue
        for row in rows:
            image_path = Path(str(row.get("image_path") or ""))
            if (
                row.get("image_written") is True
                and str(row.get("reason")) == "background"
                and int(row.get("mask_count") or 0) == 0
                and not bool(row.get("risk_front"))
                and image_path.exists()
            ):
                records.append((run_dir, row))
    # Spread samples across runs and frames deterministically.
    records = sorted(records, key=lambda x: sha1_text(str(x[1].get("image_path"))))
    records = records[:max_items]
    items: list[DatasetItem] = []
    for run_dir, row in records:
        image_path = Path(str(row["image_path"]))
        original_id = f"{run_dir.name}/{image_path.name}"
        items.append(
            DatasetItem(
                source="local_background_negative",
                source_group=f"local:{run_dir.name}",
                original_id=original_id,
                image_path=image_path,
                label_lines=tuple(),
                split=split_bucket(f"local_negative:{run_dir.name}", train_pct=80, val_pct=10),
                note="empty label from local background review frame",
            )
        )
    return items


def manual_reviewed_items(manual_root: Path) -> list[DatasetItem]:
    if not manual_root.exists():
        return []
    items: list[DatasetItem] = []
    split_dirs = [p for p in ("train", "val", "test") if (manual_root / "images" / p).exists()]
    if split_dirs:
        for split in split_dirs:
            img_dir = manual_root / "images" / split
            lbl_dir = manual_root / "labels" / split
            for image_path in sorted([p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]):
                label_path = lbl_dir / f"{image_path.stem}.txt"
                lines = tuple(label_path.read_text(encoding="utf-8").splitlines()) if label_path.exists() else tuple()
                items.append(
                    DatasetItem(
                        source="manual_reviewed_local",
                        source_group=f"manual:{split}",
                        original_id=f"{split}/{image_path.name}",
                        image_path=image_path,
                        label_lines=lines,
                        split=split,
                        note="user-reviewed local YOLO segmentation label",
                    )
                )
        return items

    img_dir = manual_root / "images"
    lbl_dir = manual_root / "labels"
    if img_dir.exists():
        for image_path in sorted([p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]):
            label_path = lbl_dir / f"{image_path.stem}.txt"
            lines = tuple(label_path.read_text(encoding="utf-8").splitlines()) if label_path.exists() else tuple()
            split = split_bucket(f"manual:{image_path.name}", train_pct=80, val_pct=10)
            items.append(
                DatasetItem(
                    source="manual_reviewed_local",
                    source_group="manual:flat",
                    original_id=image_path.name,
                    image_path=image_path,
                    label_lines=lines,
                    split=split,
                    note="user-reviewed local YOLO segmentation label",
                )
            )
    return items


def copy_items(items: list[DatasetItem], output_root: Path) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    used_names: Counter[str] = Counter()
    for item in items:
        suffix = item.image_path.suffix.lower()
        base = f"{item.source}_{sha1_text(item.original_id)[:12]}_{item.image_path.stem}"
        used_names[base] += 1
        if used_names[base] > 1:
            base = f"{base}_{used_names[base]}"
        out_image = output_root / "images" / item.split / f"{base}{suffix}"
        out_label = output_root / "labels" / item.split / f"{base}.txt"
        out_image.parent.mkdir(parents=True, exist_ok=True)
        out_label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item.image_path, out_image)
        out_label.write_text("\n".join(item.label_lines) + ("\n" if item.label_lines else ""), encoding="utf-8")
        manifest.append(
            {
                "source": item.source,
                "source_group": item.source_group,
                "original_id": item.original_id,
                "split": item.split,
                "src_image": str(item.image_path),
                "image": str(out_image),
                "label": str(out_label),
                "objects": len(item.label_lines),
                "empty_label": len(item.label_lines) == 0,
                "note": item.note,
            }
        )
    return manifest


def build_review_queue(results_root: Path, output_root: Path, max_items: int) -> list[dict[str, Any]]:
    if max_items <= 0 or not results_root.exists():
        return []
    candidates: list[tuple[str, Path, dict[str, Any]]] = []
    for run_dir in sorted(results_root.glob("obstacle_review_frames_*"), key=lambda p: p.stat().st_mtime, reverse=True):
        manifest = run_dir / "manifest.json"
        if not manifest.exists():
            continue
        try:
            rows = read_json(manifest)
        except Exception as e:
            logger.debug("Skipping manifest %s: %s", manifest, e)
            continue
        for row in rows:
            reason = str(row.get("reason") or "")
            image_path = Path(str(row.get("image_path") or ""))
            if row.get("image_written") is True and image_path.exists() and reason != "background":
                priority = "1_mask_or_risk" if reason in {"mask", "risk"} else "2_filtered"
                candidates.append((priority, run_dir, row))
    candidates = sorted(candidates, key=lambda x: (x[0], sha1_text(str(x[2].get("image_path")))))[:max_items]
    out_img_dir = output_root / "review_queue" / "images"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    rows_out: list[dict[str, Any]] = []
    for order, (_priority, run_dir, row) in enumerate(candidates, 1):
        image_path = Path(str(row["image_path"]))
        out_name = f"{order:04d}_{run_dir.name}_{image_path.name}"
        out_path = out_img_dir / out_name
        shutil.copy2(image_path, out_path)
        rows_out.append(
            {
                "order": order,
                "review_image": str(out_path),
                "source_run": run_dir.name,
                "source_image": str(image_path),
                "reason": row.get("reason"),
                "frame_index": row.get("frame_index"),
                "mask_count": row.get("mask_count"),
                "risk_front": row.get("risk_front"),
                "classes": row.get("classes"),
                "reject_reasons": row.get("reject_reasons"),
                "recommended_action": "label obstacle polygon if real obstacle; leave empty if reflection/shadow/background",
            }
        )
    if rows_out:
        (output_root / "review_queue" / "review_manifest.json").write_text(
            json.dumps(rows_out, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with (output_root / "review_queue" / "review_manifest.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            writer.writeheader()
            writer.writerows(rows_out)
    instructions = """# Local Obstacle Review Queue

Copy reviewed images and YOLO segmentation labels into:

`D:\\orchard_farmer_group1\\reid\\data\\obstacle_seg_review\\manual_yolo`

Accepted layouts:

- `images/train|val|test` and `labels/train|val|test`
- or flat `images` and `labels`

Use class `0 obstacle`. Empty `.txt` files are valid negative/background labels.
Do not label uncertain reflections as obstacles; leave them empty to suppress false positives.
"""
    (output_root / "review_queue" / "README.md").write_text(instructions, encoding="utf-8")
    return rows_out


def sample_raw_video_review_frames(
    results_root: Path,
    output_root: Path,
    *,
    existing_count: int,
    max_total_items: int,
    max_videos: int = 8,
) -> list[dict[str, Any]]:
    remaining = max(0, int(max_total_items) - int(existing_count))
    if remaining <= 0 or not results_root.exists():
        return []
    videos: list[Path] = []
    for run_dir in sorted(results_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        raw = run_dir / "live_raw.mp4"
        if raw.exists() and raw.stat().st_size > 1024:
            videos.append(raw)
        if len(videos) >= max_videos:
            break
    if not videos:
        return []

    out_img_dir = output_root / "review_queue" / "images"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    rows_out: list[dict[str, Any]] = []
    per_video = max(1, int(np.ceil(remaining / max(1, len(videos)))))
    order_base = existing_count
    for video in videos:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            continue
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count <= 0:
            cap.release()
            continue
        # Avoid first/last seconds because stream startup/teardown frames are often not representative.
        start = max(0, int(frame_count * 0.08))
        end = max(start + 1, int(frame_count * 0.92))
        indices = np.linspace(start, end - 1, min(per_video, end - start), dtype=np.int32).tolist()
        for idx in indices:
            if len(rows_out) >= remaining:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            order = order_base + len(rows_out) + 1
            out_name = f"{order:04d}_{video.parent.name}_raw_frame{idx+1:06d}.jpg"
            out_path = out_img_dir / out_name
            cv2.imwrite(str(out_path), frame)
            rows_out.append(
                {
                    "order": order,
                    "review_image": str(out_path),
                    "source_run": video.parent.name,
                    "source_image": str(video),
                    "reason": "raw_video_sample",
                    "frame_index": int(idx + 1),
                    "mask_count": None,
                    "risk_front": None,
                    "classes": "",
                    "reject_reasons": "",
                    "recommended_action": "label obstacle polygon if physical obstacle is present; leave empty for clean ground/reflection/shadow",
                }
            )
        cap.release()
        if len(rows_out) >= remaining:
            break
    return rows_out


def validate_labels(output_root: Path, manifest: list[dict[str, Any]]) -> dict[str, Any]:
    missing_files: list[str] = []
    invalid_labels: list[dict[str, Any]] = []
    class_ids: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    positive_by_split: Counter[str] = Counter()
    empty_by_split: Counter[str] = Counter()
    source_original_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    group_splits: dict[str, set[str]] = defaultdict(set)

    image_hashes: dict[str, list[str]] = defaultdict(list)
    for row in manifest:
        split = str(row["split"])
        split_counts[split] += 1
        source_counts[str(row["source"])] += 1
        source_original_splits[(str(row["source"]), str(row["original_id"]))].add(split)
        group_splits[str(row["source_group"])].add(split)
        image_path = Path(str(row["image"]))
        label_path = Path(str(row["label"]))
        if not image_path.exists():
            missing_files.append(str(image_path))
        if not label_path.exists():
            missing_files.append(str(label_path))
        else:
            text = label_path.read_text(encoding="utf-8", errors="replace").strip()
            if not text:
                empty_by_split[split] += 1
            else:
                positive_by_split[split] += 1
            for line_no, line in enumerate(text.splitlines(), 1):
                tokens = line.strip().split()
                if not tokens:
                    continue
                class_ids[tokens[0]] += 1
                coords = tokens[1:]
                if tokens[0] != "0" or len(coords) < 6 or len(coords) % 2 != 0:
                    invalid_labels.append({"label": str(label_path), "line": line_no, "reason": "bad token count or class"})
                    continue
                try:
                    values = [float(v) for v in coords]
                except ValueError:
                    invalid_labels.append({"label": str(label_path), "line": line_no, "reason": "non-float coordinate"})
                    continue
                if any(v < -1e-6 or v > 1.000001 for v in values):
                    invalid_labels.append({"label": str(label_path), "line": line_no, "reason": "coordinate outside 0..1"})
        if image_path.exists():
            h = hashlib.sha256()
            with image_path.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            image_hashes[h.hexdigest()].append(f"{split}:{image_path.name}")

    source_original_overlap = [
        {"source": k[0], "original_id": k[1], "splits": sorted(v)}
        for k, v in source_original_splits.items()
        if len(v) > 1
    ]
    group_overlap = [
        {"source_group": k, "splits": sorted(v)}
        for k, v in group_splits.items()
        if (k.startswith("fsoco:") or k.startswith("rugd:")) and len(v) > 1
    ]
    image_hash_overlap = [{"sha256": k, "items": v} for k, v in image_hashes.items() if len({x.split(":", 1)[0] for x in v}) > 1]

    blocking_errors: list[str] = []
    if missing_files:
        blocking_errors.append(f"missing_files={len(missing_files)}")
    if invalid_labels:
        blocking_errors.append(f"invalid_labels={len(invalid_labels)}")
    if any(k != "0" for k in class_ids):
        blocking_errors.append(f"unexpected_class_ids={dict(class_ids)}")
    if source_original_overlap:
        blocking_errors.append(f"source_original_overlap={len(source_original_overlap)}")
    if group_overlap:
        blocking_errors.append(f"source_group_overlap={len(group_overlap)}")
    if image_hash_overlap:
        blocking_errors.append(f"image_hash_overlap={len(image_hash_overlap)}")
    if positive_by_split["train"] <= 0 or positive_by_split["val"] <= 0:
        blocking_errors.append("train_or_val_has_no_positive_labels")

    return {
        "ok_for_training": not blocking_errors,
        "blocking_errors": blocking_errors,
        "missing_files_count": len(missing_files),
        "missing_file_examples": missing_files[:10],
        "invalid_label_count": len(invalid_labels),
        "invalid_label_examples": invalid_labels[:10],
        "class_ids": dict(class_ids),
        "split_counts": dict(split_counts),
        "positive_by_split": dict(positive_by_split),
        "empty_by_split": dict(empty_by_split),
        "source_counts": dict(source_counts),
        "source_original_overlap_count": len(source_original_overlap),
        "source_original_overlap_examples": source_original_overlap[:10],
        "source_group_overlap_count": len(group_overlap),
        "source_group_overlap_examples": group_overlap[:10],
        "image_hash_overlap_count": len(image_hash_overlap),
        "image_hash_overlap_examples": image_hash_overlap[:10],
    }


def write_data_yaml(output_root: Path) -> None:
    text = f"""# Binary obstacle instance segmentation dataset.
path: {output_root.as_posix()}
train: images/train
val: images/val
test: images/test
names:
  0: {CLASS_NAME}
"""
    (output_root / "data.yaml").write_text(text, encoding="utf-8")


def write_reports(
    output_root: Path,
    manifest: list[dict[str, Any]],
    integrity: dict[str, Any],
    review_queue: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    (output_root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if manifest:
        with (output_root / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
            writer.writeheader()
            writer.writerows(manifest)
    (output_root / "manifest_integrity_report.json").write_text(json.dumps(integrity, ensure_ascii=False, indent=2), encoding="utf-8")

    split_by_source: dict[str, Counter[str]] = defaultdict(Counter)
    groups_by_source: dict[str, set[str]] = defaultdict(set)
    for row in manifest:
        split_by_source[str(row["source"])][str(row["split"])] += 1
        groups_by_source[str(row["source"])].add(str(row["source_group"]))
    source_split_report = {
        "created_at_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "output_root": str(output_root),
        "data_yaml": str(output_root / "data.yaml"),
        "args": vars(args),
        "sources": {
            source: {
                "splits": dict(counter),
                "source_groups": len(groups_by_source[source]),
            }
            for source, counter in sorted(split_by_source.items())
        },
        "review_queue_count": len(review_queue),
        "review_queue_manifest": str(output_root / "review_queue" / "review_manifest.csv"),
    }
    (output_root / "source_split_report.json").write_text(json.dumps(source_split_report, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare binary obstacle YOLO segmentation dataset.")
    parser.add_argument("--public-root", default=str(DEFAULT_PUBLIC_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--manual-yolo-root", default=str(DEFAULT_MANUAL_ROOT))
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--max-local-negatives", type=int, default=300)
    parser.add_argument("--max-review-queue", type=int, default=300)
    parser.add_argument("--max-raw-review-videos", type=int, default=8)
    parser.add_argument("--max-rugd-empty-per-group", type=int, default=80)
    parser.add_argument("--max-rugd-items", type=int, default=0, help="Debug cap for RUGD items; 0 means no cap.")
    parser.add_argument(
        "--rugd-positive-classes",
        default=",".join(sorted(RUGD_DEFAULT_POSITIVE_CLASSES)),
        help="Comma-separated RUGD semantic classes to pool as binary obstacle.",
    )
    parser.add_argument("--min-polygon-area-px", type=float, default=18.0)
    parser.add_argument("--max-polygon-points", type=int, default=120)
    parser.add_argument("--include-rugd", action="store_true")
    parser.add_argument("--skip-fsoco", action="store_true")
    parser.add_argument("--skip-road", action="store_true")
    parser.add_argument("--skip-local-negatives", action="store_true")
    parser.add_argument("--skip-manual-reviewed", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    public_root = Path(args.public_root)
    output_root = Path(args.output_root)
    results_root = Path(args.results_root)
    manual_root = Path(args.manual_yolo_root)
    ensure_clean_output(output_root, clean=bool(args.clean))

    items: list[DatasetItem] = []
    if not args.skip_fsoco:
        items.extend(fsoco_items(public_root, min_area_px=args.min_polygon_area_px, max_points=args.max_polygon_points))
    if not args.skip_road:
        items.extend(road_items(public_root, min_area_px=args.min_polygon_area_px, max_points=args.max_polygon_points))
    if args.include_rugd:
        positive_classes = {x.strip() for x in str(args.rugd_positive_classes).split(",") if x.strip()}
        unknown_classes = sorted(positive_classes - set(RUGD_RGB_TO_CLASS.values()))
        if unknown_classes:
            raise RuntimeError(f"Unknown RUGD positive classes: {unknown_classes}")
        items.extend(
            rugd_items(
                public_root,
                min_area_px=args.min_polygon_area_px,
                max_points=args.max_polygon_points,
                positive_classes=positive_classes,
                max_empty_per_group=int(args.max_rugd_empty_per_group),
                max_items=int(args.max_rugd_items),
            )
        )
    if not args.skip_local_negatives:
        items.extend(local_negative_items(results_root, max_items=int(args.max_local_negatives)))
    if not args.skip_manual_reviewed:
        items.extend(manual_reviewed_items(manual_root))

    if not items:
        raise RuntimeError("No dataset items found. Check public dataset paths.")

    manifest = copy_items(items, output_root)
    review_queue = build_review_queue(results_root, output_root, max_items=int(args.max_review_queue))
    raw_review = sample_raw_video_review_frames(
        results_root,
        output_root,
        existing_count=len(review_queue),
        max_total_items=int(args.max_review_queue),
        max_videos=int(args.max_raw_review_videos),
    )
    if raw_review:
        review_queue.extend(raw_review)
        (output_root / "review_queue" / "review_manifest.json").write_text(
            json.dumps(review_queue, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with (output_root / "review_queue" / "review_manifest.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(review_queue[0].keys()))
            writer.writeheader()
            writer.writerows(review_queue)
    write_data_yaml(output_root)
    integrity = validate_labels(output_root, manifest)
    write_reports(output_root, manifest, integrity, review_queue, args)

    print(json.dumps({
        "output_root": str(output_root),
        "data_yaml": str(output_root / "data.yaml"),
        "items": len(manifest),
        "review_queue": len(review_queue),
        "ok_for_training": integrity["ok_for_training"],
        "blocking_errors": integrity["blocking_errors"],
        "split_counts": integrity["split_counts"],
        "positive_by_split": integrity["positive_by_split"],
        "empty_by_split": integrity["empty_by_split"],
        "source_counts": integrity["source_counts"],
    }, ensure_ascii=False, indent=2))
    return 0 if integrity["ok_for_training"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
