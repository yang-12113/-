from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import shutil
from pathlib import Path

LOGGER = logging.getLogger("reid_make_crops")
VALID_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


class ImageBackendError(RuntimeError):
    pass


class PILBackend:
    def __init__(self) -> None:
        from PIL import Image
        self.Image = Image

    @property
    def name(self) -> str:
        return "Pillow"

    def size(self, image_path: Path) -> tuple[int, int]:
        with self.Image.open(image_path) as image:
            return image.size

    def crop_and_save(self, source_path: Path, target_path: Path, box: tuple[int, int, int, int]) -> tuple[int, int]:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with self.Image.open(source_path) as image:
            crop = image.crop(box)
            crop = crop.convert("RGB")
            width, height = crop.size
            crop.save(target_path, format="JPEG", quality=95)
            return width, height


class CV2Backend:
    def __init__(self) -> None:
        import cv2
        import numpy as np
        self.cv2 = cv2
        self.np = np

    @property
    def name(self) -> str:
        return "OpenCV"

    def _read(self, image_path: Path):
        data = self.np.fromfile(str(image_path), dtype=self.np.uint8)
        image = self.cv2.imdecode(data, self.cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Failed to decode image: {image_path}")
        return image

    def size(self, image_path: Path) -> tuple[int, int]:
        image = self._read(image_path)
        height, width = image.shape[:2]
        return width, height

    def crop_and_save(self, source_path: Path, target_path: Path, box: tuple[int, int, int, int]) -> tuple[int, int]:
        x1, y1, x2, y2 = box
        image = self._read(source_path)
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            raise ValueError(f"Empty crop produced for {source_path}")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        ok, buffer = self.cv2.imencode(".jpg", crop)
        if not ok:
            raise ValueError(f"Failed to encode crop for {source_path}")
        buffer.tofile(str(target_path))
        height, width = crop.shape[:2]
        return width, height


def build_image_backend():
    try:
        return PILBackend()
    except Exception:
        pass
    try:
        return CV2Backend()
    except Exception:
        pass
    raise ImageBackendError("Neither Pillow nor OpenCV is available in the current environment.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate ReID crops from YOLO txt labels.")
    parser.add_argument("--images-dir", required=True, help="Directory containing source images.")
    parser.add_argument("--labels-dir", required=True, help="Directory containing YOLO txt labels.")
    parser.add_argument("--output-dir", default=r"D:\orchard_farmer_group1\reid\data\raw_crops")
    parser.add_argument("--class-id", type=int, default=0, help="Only crop this class id. Default: 0 (person).")
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument(
        "--identity-mode",
        choices=["review_only", "image_stem"],
        default="review_only",
        help="review_only keeps detector crops for manual identity review. image_stem is blocked because it creates pseudo identities.",
    )
    parser.add_argument("--min-crop-size", type=int, default=8, help="Minimum width/height after clipping.")
    parser.add_argument("--max-images", type=int, default=0, help="Optional image limit for smoke tests. 0 means no limit.")
    parser.add_argument("--clean-output", action="store_true", help="Delete output dir before writing new crops.")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def find_images(images_dir: Path) -> list[Path]:
    items = [p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in VALID_IMAGE_SUFFIXES]
    items.sort(key=lambda p: p.as_posix().lower())
    return items


def sanitize_token(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", value).strip("_") or "item"


def infer_split_from_relpath(relative_path: Path) -> str:
    for part in relative_path.parts:
        part_lower = part.lower()
        if part_lower in {"train", "val", "test", "query", "gallery"}:
            return part_lower
    return "raw"


def matching_label_path(image_path: Path, images_dir: Path, labels_dir: Path) -> Path:
    relative_path = image_path.relative_to(images_dir)
    return labels_dir / relative_path.with_suffix(".txt")


def parse_yolo_row(line: str, line_number: int, label_path: Path) -> tuple[int, float, float, float, float]:
    parts = line.strip().split()
    if len(parts) < 5:
        raise ValueError(f"{label_path} line {line_number}: expected at least 5 fields, got {len(parts)}")
    class_id = int(float(parts[0]))
    x_center = float(parts[1])
    y_center = float(parts[2])
    width = float(parts[3])
    height = float(parts[4])
    return class_id, x_center, y_center, width, height


def xywhn_to_xyxy(x_center: float, y_center: float, width: float, height: float, image_width: int, image_height: int) -> tuple[float, float, float, float]:
    box_width = width * image_width
    box_height = height * image_height
    center_x = x_center * image_width
    center_y = y_center * image_height
    x1 = center_x - box_width / 2.0
    y1 = center_y - box_height / 2.0
    x2 = center_x + box_width / 2.0
    y2 = center_y + box_height / 2.0
    return x1, y1, x2, y2


def clip_box(x1: float, y1: float, x2: float, y2: float, image_width: int, image_height: int) -> tuple[int, int, int, int]:
    x1_i = int(math.floor(max(0.0, min(float(image_width), x1))))
    y1_i = int(math.floor(max(0.0, min(float(image_height), y1))))
    x2_i = int(math.ceil(max(0.0, min(float(image_width), x2))))
    y2_i = int(math.ceil(max(0.0, min(float(image_height), y2))))
    return x1_i, y1_i, x2_i, y2_i


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def main() -> int:
    args = parse_args()
    configure_logging(args.verbose)

    if args.identity_mode == "image_stem":
        LOGGER.error(
            "identity_mode=image_stem is disabled. It aliases every person box in one image into the same pid and corrupts ReID labels."
        )
        LOGGER.error(
            "Use --identity-mode review_only for crop review, then build a manifest only from manually reviewed identity groups."
        )
        return 2

    images_dir = Path(args.images_dir).resolve()
    labels_dir = Path(args.labels_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not images_dir.exists():
        LOGGER.error("Images dir not found: %s", images_dir)
        return 2
    if not labels_dir.exists():
        LOGGER.error("Labels dir not found: %s", labels_dir)
        return 2

    if args.clean_output and output_dir.exists():
        LOGGER.info("Cleaning output dir: %s", output_dir)
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        backend = build_image_backend()
    except ImageBackendError as exc:
        LOGGER.error(str(exc))
        return 2

    LOGGER.info("Image backend: %s", backend.name)
    LOGGER.info("Images dir   : %s", images_dir)
    LOGGER.info("Labels dir   : %s", labels_dir)
    LOGGER.info("Output dir   : %s", output_dir)

    image_paths = find_images(images_dir)
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]

    if not image_paths:
        LOGGER.warning("No source images found under: %s", images_dir)
        return 0

    stats = {
        "images_total": len(image_paths),
        "images_read_failed": 0,
        "labels_missing": 0,
        "labels_empty": 0,
        "images_with_valid_labels": 0,
        "label_rows_total": 0,
        "label_rows_invalid": 0,
        "label_rows_other_class": 0,
        "boxes_clipped": 0,
        "boxes_degenerate_after_clip": 0,
        "boxes_too_small_after_clip": 0,
        "crops_saved": 0,
        "crop_save_failed": 0,
    }

    next_review_pid = 0
    rows: list[dict[str, object]] = []

    for image_index, image_path in enumerate(image_paths, start=1):
        relative_image = image_path.relative_to(images_dir)
        relative_key = relative_image.with_suffix("").as_posix()
        split_name = infer_split_from_relpath(relative_image)

        try:
            image_width, image_height = backend.size(image_path)
        except Exception as exc:
            stats["images_read_failed"] += 1
            LOGGER.warning("Skip unreadable image: %s | %s", image_path, exc)
            continue

        label_path = matching_label_path(image_path, images_dir, labels_dir)
        if not label_path.exists():
            stats["labels_missing"] += 1
            LOGGER.debug("Missing label for image: %s", image_path)
            continue

        raw_lines = label_path.read_text(encoding="utf-8").splitlines()
        label_lines = [line.strip() for line in raw_lines if line.strip()]
        if not label_lines:
            stats["labels_empty"] += 1
            LOGGER.debug("Empty label file: %s", label_path)
            continue

        stats["images_with_valid_labels"] += 1
        for box_index, line in enumerate(label_lines):
            stats["label_rows_total"] += 1

            try:
                class_id, x_center, y_center, width, height = parse_yolo_row(line, box_index + 1, label_path)
            except Exception as exc:
                stats["label_rows_invalid"] += 1
                LOGGER.warning("Invalid label row | %s", exc)
                continue

            if class_id != args.class_id:
                stats["label_rows_other_class"] += 1
                continue

            x1f, y1f, x2f, y2f = xywhn_to_xyxy(x_center, y_center, width, height, image_width, image_height)
            x1, y1, x2, y2 = clip_box(x1f, y1f, x2f, y2f, image_width, image_height)

            crop_width = x2 - x1
            crop_height = y2 - y1

            if crop_width <= 0 or crop_height <= 0:
                stats["boxes_degenerate_after_clip"] += 1
                LOGGER.warning("Degenerate box after clip | image=%s line=%s box=%s", image_path.name, box_index + 1, (x1, y1, x2, y2))
                continue

            if crop_width < args.min_crop_size or crop_height < args.min_crop_size:
                stats["boxes_too_small_after_clip"] += 1
                LOGGER.debug("Too small crop skipped | image=%s line=%s size=%sx%s", image_path.name, box_index + 1, crop_width, crop_height)
                continue

            if x1 <= 0 or y1 <= 0 or x2 >= image_width or y2 >= image_height:
                stats["boxes_clipped"] += 1

            safe_key = sanitize_token(relative_key)
            person_id = next_review_pid
            next_review_pid += 1
            person_dir = output_dir / f"pid_{person_id:06d}"
            crop_name = f"{safe_key}__pid_{person_id:06d}__box_{box_index:03d}.jpg"
            crop_path = person_dir / crop_name

            try:
                saved_width, saved_height = backend.crop_and_save(image_path, crop_path, (x1, y1, x2, y2))
                stats["crops_saved"] += 1
            except Exception as exc:
                stats["crop_save_failed"] += 1
                LOGGER.warning("Crop save failed | image=%s line=%s error=%s", image_path, box_index + 1, exc)
                continue

            row = {
                "crop_path": str(crop_path),
                "crop_rel_path": str(crop_path.relative_to(output_dir)),
                "source_image": str(image_path),
                "source_rel_image": str(relative_image),
                "source_label": str(label_path),
                "source_rel_label": str(label_path.relative_to(labels_dir)),
                "person_id": person_id,
                "person_key": f"{relative_key}#box={box_index:03d}",
                "camera_id": args.camera_id,
                "real_camera_id": str(args.camera_id),
                "split": split_name,
                "source_clip": str(images_dir),
                "source_segment": f"{relative_key}#box={box_index:03d}",
                "box_index": box_index,
                "bbox_xyxy": f"{x1} {y1} {x2} {y2}",
                "bbox_xywhn": f"{x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}",
                "crop_width": saved_width,
                "crop_height": saved_height,
                "image_width": image_width,
                "image_height": image_height,
                "identity_verified": 0,
                "identity_source": "detector_crop_review",
                "note": "identity_unverified=detector_crop_review",
            }
            rows.append(row)

        if image_index % 100 == 0 or image_index == len(image_paths):
            LOGGER.info("Progress: %s/%s images processed | crops_saved=%s", image_index, len(image_paths), stats["crops_saved"])

    stats["unique_review_crop_ids"] = next_review_pid

    crop_index_csv = output_dir / "crop_index.csv"
    crop_index_jsonl = output_dir / "crop_index.jsonl"
    crop_stats_json = output_dir / "crop_stats.json"

    fieldnames = [
        "crop_path",
        "crop_rel_path",
        "source_image",
        "source_rel_image",
        "source_label",
        "source_rel_label",
        "person_id",
        "person_key",
        "camera_id",
        "real_camera_id",
        "split",
        "source_clip",
        "source_segment",
        "box_index",
        "bbox_xyxy",
        "bbox_xywhn",
        "crop_width",
        "crop_height",
        "image_width",
        "image_height",
        "identity_verified",
        "identity_source",
        "note",
    ]

    ensure_parent(crop_index_csv)
    with crop_index_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with crop_index_jsonl.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    crop_stats_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    LOGGER.info("Done. crops_saved=%s | unique_review_crop_ids=%s", stats["crops_saved"], stats["unique_review_crop_ids"])
    LOGGER.info("crop_index.csv  : %s", crop_index_csv)
    LOGGER.info("crop_index.jsonl: %s", crop_index_jsonl)
    LOGGER.info("crop_stats.json : %s", crop_stats_json)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
