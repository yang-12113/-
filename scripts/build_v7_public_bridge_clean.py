from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import yaml

from detector_mainline_common import DATASETS_ROOT, assert_project_venv, reset_output_dir

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"YAML is not a dict: {path}")
    return payload


def resolve_dataset_root(data_yaml: Path, cfg: dict) -> Path:
    raw = cfg.get("path")
    if raw:
        path = Path(str(raw))
        if not path.is_absolute():
            path = (data_yaml.parent / path).resolve()
        return path.resolve()
    return data_yaml.parent.resolve()


def resolve_split(root: Path, raw_value: str | list[str]) -> Path:
    value = raw_value[0] if isinstance(raw_value, list) else raw_value
    path = Path(str(value))
    if not path.is_absolute():
        path = (root / path).resolve()
    return path.resolve()


def collect_images(folder: Path) -> list[Path]:
    return sorted(path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in IMG_EXTS)


def img_to_label(path: Path) -> Path:
    parts = list(path.parts)
    if "images" in parts:
        parts[parts.index("images")] = "labels"
        return Path(*parts).with_suffix(".txt")
    return path.with_suffix(".txt")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_pair(img_src: Path, img_dst: Path) -> None:
    lbl_src = img_to_label(img_src)
    lbl_dst = img_to_label(img_dst)
    img_dst.parent.mkdir(parents=True, exist_ok=True)
    lbl_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(img_src, img_dst)
    if lbl_src.exists():
        shutil.copy2(lbl_src, lbl_dst)


def main() -> int:
    assert_project_venv()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src-data-yaml",
        default=r"D:\orchard_farmer_group1\datasets\orchard_person_v7_public_bridge\data.yaml",
    )
    parser.add_argument(
        "--dst-root",
        default=r"D:\orchard_farmer_group1\datasets\orchard_person_v7_public_bridge_clean",
    )
    parser.add_argument("--force-reset-dst", action="store_true")
    args = parser.parse_args()

    src_data_yaml = Path(args.src_data_yaml).resolve()
    cfg = read_yaml(src_data_yaml)
    src_root = resolve_dataset_root(src_data_yaml, cfg)
    dst_root = reset_output_dir(
        Path(args.dst_root).resolve(),
        allowed_root=DATASETS_ROOT,
        force=args.force_reset_dst,
        source_roots=[src_root],
    )
    train_dir = resolve_split(src_root, cfg["train"])
    val_dir = resolve_split(src_root, cfg["val"])

    train_images = collect_images(train_dir)
    val_images = collect_images(val_dir)

    val_hashes: dict[str, list[str]] = {}
    for image in val_images:
        digest = sha256_file(image)
        val_hashes.setdefault(digest, []).append(str(image))

    kept_train: list[Path] = []
    removed_train: list[dict[str, object]] = []
    for image in train_images:
        digest = sha256_file(image)
        if digest in val_hashes:
            removed_train.append(
                {
                    "train_image": str(image),
                    "sha256": digest,
                    "matched_val_images": val_hashes[digest],
                }
            )
        else:
            kept_train.append(image)

    for image in val_images:
        copy_pair(image, dst_root / image.relative_to(src_root))

    for image in kept_train:
        copy_pair(image, dst_root / image.relative_to(src_root))

    new_cfg = dict(cfg)
    new_cfg["path"] = str(dst_root).replace("\\", "/")
    data_yaml_dst = dst_root / "data.yaml"
    data_yaml_dst.parent.mkdir(parents=True, exist_ok=True)
    with data_yaml_dst.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(new_cfg, handle, sort_keys=False, allow_unicode=True)

    report = {
        "src_data_yaml": str(src_data_yaml),
        "src_root": str(src_root),
        "dst_root": str(dst_root),
        "force_reset_dst": bool(args.force_reset_dst),
        "src_train_count": len(train_images),
        "src_val_count": len(val_images),
        "removed_train_due_to_val_sha_overlap": len(removed_train),
        "kept_train_count": len(kept_train),
        "val_count": len(val_images),
        "removed_examples": removed_train[:20],
        "data_yaml_dst": str(data_yaml_dst),
    }

    report_path = dst_root / "clean_build_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
