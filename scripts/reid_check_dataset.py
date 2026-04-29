from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import Counter
from pathlib import Path

from reid_identity_tools import (
    collect_identity_stats,
    has_pseudo_identity_note,
    row_identity_verified,
    safe_int,
    serialize_identity_stats,
    summarize_identity_stats,
)


LOGGER = logging.getLogger("reid_check_dataset")
VALID_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


class ImageBackendError(RuntimeError):
    pass


class PILBackend:
    def __init__(self) -> None:
        from PIL import Image
        self.Image = Image

    def size(self, image_path: Path) -> tuple[int, int]:
        with self.Image.open(image_path) as image:
            return image.size


class CV2Backend:
    def __init__(self) -> None:
        import cv2
        import numpy as np
        self.cv2 = cv2
        self.np = np

    def size(self, image_path: Path) -> tuple[int, int]:
        data = self.np.fromfile(str(image_path), dtype=self.np.uint8)
        image = self.cv2.imdecode(data, self.cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Failed to decode image: {image_path}")
        h, w = image.shape[:2]
        return w, h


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
    parser = argparse.ArgumentParser(description="Validate ReID manifest and split CSVs.")
    parser.add_argument(
        "--manifest-csv",
        default=r"D:\orchard_farmer_group1\reid\data\manifests\reid_manifest.csv"
    )
    parser.add_argument(
        "--train-csv",
        default=r"D:\orchard_farmer_group1\reid\data\splits\train.csv"
    )
    parser.add_argument(
        "--val-csv",
        default=r"D:\orchard_farmer_group1\reid\data\splits\val.csv"
    )
    parser.add_argument(
        "--stats-json",
        default=r"D:\orchard_farmer_group1\reid\data\splits\dataset_check_stats.json"
    )
    parser.add_argument("--verify-images", action="store_true", default=True)
    parser.add_argument("--no-verify-images", dest="verify_images", action="store_false")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def load_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        return rows, list(reader.fieldnames or [])


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def collect_paths(rows: list[dict[str, str]]) -> list[str]:
    return [str(row.get("image_path", "")).strip() for row in rows if str(row.get("image_path", "")).strip()]


def collect_ids(rows: list[dict[str, str]]) -> list[int]:
    values = []
    for row in rows:
        pid = safe_int(row.get("person_id"), default=-1)
        if pid >= 0:
            values.append(pid)
    return values


def main() -> int:
    args = parse_args()
    configure_logging(args.verbose)

    manifest_csv = Path(args.manifest_csv).resolve()
    train_csv = Path(args.train_csv).resolve()
    val_csv = Path(args.val_csv).resolve()
    stats_json = Path(args.stats_json).resolve()

    manifest_rows, manifest_fields = load_csv(manifest_csv)
    train_rows, train_fields = load_csv(train_csv)
    val_rows, val_fields = load_csv(val_csv)

    required_columns = {"image_path", "person_id", "camera_id", "split"}
    missing_manifest_cols = sorted(required_columns - set(manifest_fields))
    missing_train_cols = sorted(required_columns - set(train_fields))
    missing_val_cols = sorted(required_columns - set(val_fields))

    stats = {
        "manifest_rows": len(manifest_rows),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "missing_manifest_columns": missing_manifest_cols,
        "missing_train_columns": missing_train_cols,
        "missing_val_columns": missing_val_cols,
        "manifest_duplicate_path_count": 0,
        "train_duplicate_path_count": 0,
        "val_duplicate_path_count": 0,
        "missing_image_files": 0,
        "invalid_person_id_rows": 0,
        "invalid_width_height_rows": 0,
        "image_verify_failed": 0,
        "train_val_id_overlap_count": 0,
        "train_val_path_overlap_count": 0,
        "unique_person_ids_manifest": 0,
        "unique_person_ids_train": 0,
        "unique_person_ids_val": 0,
        "singleton_person_ids_manifest": 0,
        "verify_images": args.verify_images,
        "pseudo_identity_rows_manifest": 0,
        "pseudo_identity_rows_train": 0,
        "pseudo_identity_rows_val": 0,
        "identity_verified_true_rows_manifest": 0,
        "identity_verified_false_rows_manifest": 0,
        "identity_verified_missing_rows_manifest": 0,
    }

    manifest_paths = collect_paths(manifest_rows)
    train_paths = collect_paths(train_rows)
    val_paths = collect_paths(val_rows)

    stats["manifest_duplicate_path_count"] = sum(count - 1 for count in Counter(manifest_paths).values() if count > 1)
    stats["train_duplicate_path_count"] = sum(count - 1 for count in Counter(train_paths).values() if count > 1)
    stats["val_duplicate_path_count"] = sum(count - 1 for count in Counter(val_paths).values() if count > 1)

    manifest_ids = collect_ids(manifest_rows)
    train_ids = collect_ids(train_rows)
    val_ids = collect_ids(val_rows)

    stats["unique_person_ids_manifest"] = len(set(manifest_ids))
    stats["unique_person_ids_train"] = len(set(train_ids))
    stats["unique_person_ids_val"] = len(set(val_ids))
    stats["singleton_person_ids_manifest"] = sum(1 for _, count in Counter(manifest_ids).items() if count == 1)
    stats["train_val_id_overlap_count"] = len(set(train_ids) & set(val_ids))
    stats["train_val_path_overlap_count"] = len(set(train_paths) & set(val_paths))

    for row in manifest_rows:
        if has_pseudo_identity_note(row):
            stats["pseudo_identity_rows_manifest"] += 1
        verified = row_identity_verified(row)
        if verified is True:
            stats["identity_verified_true_rows_manifest"] += 1
        elif verified is False:
            stats["identity_verified_false_rows_manifest"] += 1
        else:
            stats["identity_verified_missing_rows_manifest"] += 1

    stats["pseudo_identity_rows_train"] = sum(1 for row in train_rows if has_pseudo_identity_note(row))
    stats["pseudo_identity_rows_val"] = sum(1 for row in val_rows if has_pseudo_identity_note(row))

    backend = None
    if args.verify_images:
        try:
            backend = build_image_backend()
        except ImageBackendError as exc:
            LOGGER.warning(str(exc))
            backend = None

    for row in manifest_rows:
        image_path_text = str(row.get("image_path", "")).strip()
        if not image_path_text:
            stats["missing_image_files"] += 1
            continue

        image_path = Path(image_path_text)
        if not image_path.exists():
            stats["missing_image_files"] += 1
            continue

        pid = safe_int(row.get("person_id"), default=-1)
        width = safe_int(row.get("width"), default=-1)
        height = safe_int(row.get("height"), default=-1)

        if pid < 0:
            stats["invalid_person_id_rows"] += 1

        if width <= 0 or height <= 0:
            stats["invalid_width_height_rows"] += 1

        if backend is not None:
            try:
                real_w, real_h = backend.size(image_path)
                if width > 0 and height > 0 and (real_w != width or real_h != height):
                    LOGGER.warning(
                        "Size mismatch | path=%s csv=%sx%s actual=%sx%s",
                        image_path, width, height, real_w, real_h
                    )
            except Exception:
                stats["image_verify_failed"] += 1

    manifest_pid_stats = collect_identity_stats(manifest_rows)
    train_pid_stats = collect_identity_stats(train_rows)
    val_pid_stats = collect_identity_stats(val_rows)
    stats["manifest_identity_summary"] = summarize_identity_stats(manifest_pid_stats)
    stats["train_identity_summary"] = summarize_identity_stats(train_pid_stats)
    stats["val_identity_summary"] = summarize_identity_stats(val_pid_stats)

    train_single_source_ids = sorted(
        pid for pid, item in train_pid_stats.items()
        if item["identity_verified_true_rows"] > 0 and len(item["source_images"]) <= 1
    )
    val_single_source_ids = sorted(pid for pid, item in val_pid_stats.items() if len(item["source_images"]) <= 1)
    val_single_segment_ids = sorted(pid for pid, item in val_pid_stats.items() if len(item["source_segments"]) <= 1)
    val_single_camera_ids = sorted(pid for pid, item in val_pid_stats.items() if len(item["real_camera_ids"]) <= 1)

    stats["train_verified_single_source_ids"] = train_single_source_ids
    stats["val_single_source_ids"] = val_single_source_ids
    stats["val_single_source_segment_ids"] = val_single_segment_ids
    stats["val_single_real_camera_ids"] = val_single_camera_ids
    stats["person_id_examples_manifest"] = serialize_identity_stats(manifest_pid_stats, limit=20)

    severe_error_count = 0
    severe_error_count += len(missing_manifest_cols)
    severe_error_count += len(missing_train_cols)
    severe_error_count += len(missing_val_cols)
    severe_error_count += stats["missing_image_files"]
    severe_error_count += stats["train_val_id_overlap_count"]
    severe_error_count += stats["train_val_path_overlap_count"]
    severe_error_count += stats["pseudo_identity_rows_manifest"]
    severe_error_count += stats["identity_verified_false_rows_manifest"]
    severe_error_count += len(train_single_source_ids)
    severe_error_count += len(val_single_source_ids)
    severe_error_count += len(val_single_segment_ids)
    severe_error_count += len(val_single_camera_ids)

    ensure_parent(stats_json)
    stats_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    LOGGER.info("Dataset check done. severe_error_count=%s", severe_error_count)
    LOGGER.info("stats_json=%s", stats_json)
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    return 0 if severe_error_count == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
