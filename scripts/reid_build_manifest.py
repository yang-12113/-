from __future__ import annotations

import argparse
import csv
import json
import logging
import re
from collections import Counter
from pathlib import Path

from reid_identity_tools import has_pseudo_identity_note, row_identity_verified, safe_int

LOGGER = logging.getLogger("reid_build_manifest")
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
        height, width = image.shape[:2]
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
    parser = argparse.ArgumentParser(description="Build a ReID manifest from generated crops.")
    parser.add_argument("--crops-dir", default=r"D:\orchard_farmer_group1\reid\data\raw_crops")
    parser.add_argument("--index-csv", default="", help="Optional crop_index.csv path. Default: <crops-dir>/crop_index.csv")
    parser.add_argument("--output-csv", default=r"D:\orchard_farmer_group1\reid\data\manifests\reid_manifest.csv")
    parser.add_argument("--output-jsonl", default="", help="Optional JSONL output. Default: same stem as output-csv.")
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument("--split", default="raw")
    parser.add_argument("--verify-images", action="store_true", default=True)
    parser.add_argument("--no-verify-images", dest="verify_images", action="store_false")
    parser.add_argument("--allow-fallback-scan", action="store_true", help="Allow building a manifest without crop_index.csv metadata.")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def parse_person_id_from_path(image_path: Path) -> int | None:
    patterns = [image_path.parent.name, image_path.stem]
    for value in patterns:
        match = re.search(r"pid[_-]?(\d+)", value, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def iter_crop_images(crops_dir: Path) -> list[Path]:
    items = [p for p in crops_dir.rglob("*") if p.is_file() and p.suffix.lower() in VALID_IMAGE_SUFFIXES]
    items.sort(key=lambda p: p.as_posix().lower())
    return items


def main() -> int:
    args = parse_args()
    configure_logging(args.verbose)

    crops_dir = Path(args.crops_dir).resolve()
    if not crops_dir.exists():
        LOGGER.error("Crops dir not found: %s", crops_dir)
        return 2

    index_csv = Path(args.index_csv).resolve() if args.index_csv else (crops_dir / "crop_index.csv")
    output_csv = Path(args.output_csv).resolve()
    output_jsonl = Path(args.output_jsonl).resolve() if args.output_jsonl else output_csv.with_suffix(".jsonl")
    stats_json = output_csv.with_name(output_csv.stem + "_stats.json")

    try:
        backend = build_image_backend()
    except ImageBackendError as exc:
        LOGGER.error(str(exc))
        return 2

    LOGGER.info("Crops dir    : %s", crops_dir)
    LOGGER.info("Index CSV    : %s", index_csv if index_csv.exists() else "(not found; fallback to scan)")
    LOGGER.info("Output CSV   : %s", output_csv)
    LOGGER.info("Output JSONL : %s", output_jsonl)

    manifest_rows: list[dict[str, object]] = []
    seen_paths: set[str] = set()
    id_counter: Counter[int] = Counter()
    stats = {
        "records_input": 0,
        "records_output": 0,
        "missing_crop_files": 0,
        "duplicate_crop_paths": 0,
        "invalid_person_id": 0,
        "image_verify_failed": 0,
        "fallback_scan_used": False,
        "pseudo_identity_rows": 0,
        "identity_verified_true_rows": 0,
        "identity_verified_false_rows": 0,
        "identity_verified_missing_rows": 0,
    }

    def append_row(row: dict[str, object]) -> None:
        image_path = str(row["image_path"])
        if image_path in seen_paths:
            stats["duplicate_crop_paths"] += 1
            return
        seen_paths.add(image_path)
        manifest_rows.append(row)
        id_counter[int(row["person_id"])] += 1

    if index_csv.exists():
        with index_csv.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            for src_row in reader:
                stats["records_input"] += 1

                crop_path_text = src_row.get("crop_path") or ""
                if not crop_path_text:
                    LOGGER.warning("Row missing crop_path. Skip.")
                    continue

                crop_path = Path(crop_path_text)
                if not crop_path.is_absolute():
                    rel_text = src_row.get("crop_rel_path") or crop_path_text
                    crop_path = crops_dir / rel_text

                if not crop_path.exists():
                    stats["missing_crop_files"] += 1
                    LOGGER.warning("Missing crop file: %s", crop_path)
                    continue

                person_id = safe_int(src_row.get("person_id"), default=-1)
                if person_id < 0:
                    stats["invalid_person_id"] += 1
                    LOGGER.warning("Invalid person_id for crop: %s", crop_path)
                    continue

                width = safe_int(src_row.get("crop_width"), default=0)
                height = safe_int(src_row.get("crop_height"), default=0)

                if args.verify_images or width <= 0 or height <= 0:
                    try:
                        width, height = backend.size(crop_path)
                    except Exception as exc:
                        stats["image_verify_failed"] += 1
                        LOGGER.warning("Image verify failed: %s | %s", crop_path, exc)
                        continue

                note_parts = []
                if src_row.get("note"):
                    note_parts.append(str(src_row["note"]))
                if src_row.get("person_key"):
                    note_parts.append(f"person_key={src_row['person_key']}")
                if has_pseudo_identity_note(src_row):
                    stats["pseudo_identity_rows"] += 1

                verified = row_identity_verified(src_row)
                if verified is True:
                    stats["identity_verified_true_rows"] += 1
                elif verified is False:
                    stats["identity_verified_false_rows"] += 1
                else:
                    stats["identity_verified_missing_rows"] += 1

                row = {
                    "image_path": str(crop_path),
                    "person_id": person_id,
                    "camera_id": safe_int(src_row.get("camera_id"), default=args.camera_id),
                    "real_camera_id": src_row.get("real_camera_id") or src_row.get("camera_id") or args.camera_id,
                    "split": src_row.get("split") or args.split,
                    "source_image": src_row.get("source_image") or "",
                    "source_rel_image": src_row.get("source_rel_image") or "",
                    "source_label": src_row.get("source_label") or "",
                    "source_clip": src_row.get("source_clip") or "",
                    "source_segment": src_row.get("source_segment") or src_row.get("frame_index") or src_row.get("box_index") or "",
                    "frame_index": src_row.get("box_index") or "",
                    "bbox_xyxy": src_row.get("bbox_xyxy") or "",
                    "width": width,
                    "height": height,
                    "identity_verified": src_row.get("identity_verified") or "",
                    "identity_source": src_row.get("identity_source") or "",
                    "note": " | ".join(note_parts),
                }
                append_row(row)
    else:
        if not args.allow_fallback_scan:
            LOGGER.error("crop_index.csv is required. Refusing fallback scan because it drops identity metadata.")
            return 2
        stats["fallback_scan_used"] = True
        crop_images = iter_crop_images(crops_dir)
        stats["records_input"] = len(crop_images)

        for crop_path in crop_images:
            person_id = parse_person_id_from_path(crop_path)
            if person_id is None:
                stats["invalid_person_id"] += 1
                LOGGER.warning("Cannot infer person_id from path: %s", crop_path)
                continue

            try:
                width, height = backend.size(crop_path)
            except Exception as exc:
                stats["image_verify_failed"] += 1
                LOGGER.warning("Image verify failed: %s | %s", crop_path, exc)
                continue

            row = {
                "image_path": str(crop_path),
                "person_id": person_id,
                "camera_id": args.camera_id,
                "real_camera_id": args.camera_id,
                "split": args.split,
                "source_image": "",
                "source_rel_image": "",
                "source_label": "",
                "source_clip": "",
                "source_segment": "",
                "frame_index": "",
                "bbox_xyxy": "",
                "width": width,
                "height": height,
                "identity_verified": "",
                "identity_source": "",
                "note": "built_without_index_csv",
            }
            append_row(row)

    manifest_rows.sort(key=lambda row: (int(row["person_id"]), str(row["image_path"]).lower()))

    samples = list(id_counter.values())
    stats["records_output"] = len(manifest_rows)
    stats["unique_person_ids"] = len(id_counter)
    stats["samples_per_id_min"] = min(samples) if samples else 0
    stats["samples_per_id_max"] = max(samples) if samples else 0
    stats["samples_per_id_avg"] = round(sum(samples) / len(samples), 3) if samples else 0
    stats["ids_with_single_sample"] = sum(1 for value in samples if value == 1)
    stats["pseudo_identity_manifest_blocked"] = stats["pseudo_identity_rows"] > 0

    if stats["pseudo_identity_rows"] > 0:
        LOGGER.error("Manifest contains pseudo identity rows derived from image_stem. Refusing to publish a trainable ReID manifest.")
        ensure_parent(stats_json)
        stats_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return 2

    ensure_parent(output_csv)
    fieldnames = [
        "image_path",
        "person_id",
        "camera_id",
        "real_camera_id",
        "split",
        "source_image",
        "source_rel_image",
        "source_label",
        "source_clip",
        "source_segment",
        "frame_index",
        "bbox_xyxy",
        "width",
        "height",
        "identity_verified",
        "identity_source",
        "note",
    ]

    with output_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    with output_jsonl.open("w", encoding="utf-8", newline="\n") as file:
        for row in manifest_rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    LOGGER.info("Done. records_output=%s | unique_person_ids=%s", stats["records_output"], stats["unique_person_ids"])
    LOGGER.info("Manifest CSV   : %s", output_csv)
    LOGGER.info("Manifest JSONL : %s", output_jsonl)
    LOGGER.info("Stats JSON     : %s", stats_json)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
