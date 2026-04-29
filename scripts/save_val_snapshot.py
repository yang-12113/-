from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable

import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML 不是 dict: {path}")
    return data


def resolve_dataset_root(data_yaml_path: Path, data_cfg: dict) -> Path:
    path_value = data_cfg.get("path")
    if path_value:
        root = Path(path_value)
        if not root.is_absolute():
            root = (data_yaml_path.parent / root).resolve()
        return root.resolve()
    return data_yaml_path.parent.resolve()


def resolve_split_dir(root: Path, raw_value: str | list[str]) -> list[Path]:
    values = raw_value if isinstance(raw_value, list) else [raw_value]
    out: list[Path] = []
    for value in values:
        p = Path(value)
        if not p.is_absolute():
            p = (root / p).resolve()
        out.append(p.resolve())
    return out


def collect_images(folders: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for folder in folders:
        if not folder.exists():
            continue
        files.extend([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS])
    return sorted(set(files))


def to_label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    try:
        idx = parts.index("images")
        parts[idx] = "labels"
        return Path(*parts).with_suffix(".txt")
    except ValueError:
        return image_path.with_suffix(".txt")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel_stem(path: Path, root: Path) -> str:
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = path
    return str(rel.with_suffix("")).replace("\\", "/")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-yaml", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--check-sha256-overlap", action="store_true")
    args = ap.parse_args()

    data_yaml = Path(args.data_yaml).resolve()
    out_csv = Path(args.out_csv).resolve()
    out_json = Path(args.out_json).resolve()

    cfg = read_yaml(data_yaml)
    root = resolve_dataset_root(data_yaml, cfg)

    train_value = cfg.get("train")
    val_value = cfg.get("val")
    if not train_value:
        raise ValueError("data.yaml 中未找到 train 字段")
    if not val_value:
        raise ValueError("data.yaml 中未找到 val 字段")

    train_dirs = resolve_split_dir(root, train_value)
    val_dirs = resolve_split_dir(root, val_value)

    train_images = collect_images(train_dirs)
    val_images = collect_images(val_dirs)

    val_rows: list[dict] = []
    missing_labels = 0
    empty_labels = 0
    for img in val_images:
        label = to_label_path(img)
        label_exists = label.exists()
        label_lines = 0
        if label_exists:
            text = label.read_text(encoding="utf-8", errors="ignore").strip()
            label_lines = 0 if not text else len(text.splitlines())
            if label_lines == 0:
                empty_labels += 1
        else:
            missing_labels += 1

        val_rows.append(
            {
                "image_path": str(img),
                "label_path": str(label),
                "label_exists": int(label_exists),
                "label_line_count": label_lines,
                "image_name": img.name,
                "image_rel_stem": rel_stem(img, root),
            }
        )

    train_stems = {rel_stem(p, root) for p in train_images}
    val_stems = {rel_stem(p, root) for p in val_images}
    stem_overlap = sorted(train_stems & val_stems)

    sha_overlap = []
    if args.check_sha256_overlap:
        train_hashes: dict[str, list[str]] = {}
        for p in train_images:
            h = sha256_file(p)
            train_hashes.setdefault(h, []).append(str(p))
        for p in val_images:
            h = sha256_file(p)
            if h in train_hashes:
                sha_overlap.append(
                    {
                        "sha256": h,
                        "val_image": str(p),
                        "train_images": train_hashes[h],
                    }
                )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_path",
                "label_path",
                "label_exists",
                "label_line_count",
                "image_name",
                "image_rel_stem",
            ],
        )
        writer.writeheader()
        writer.writerows(val_rows)

    summary = {
        "data_yaml": str(data_yaml),
        "dataset_root": str(root),
        "train_dirs": [str(p) for p in train_dirs],
        "val_dirs": [str(p) for p in val_dirs],
        "train_image_count": len(train_images),
        "val_image_count": len(val_images),
        "val_missing_label_count": missing_labels,
        "val_empty_label_count": empty_labels,
        "class_names": cfg.get("names"),
        "train_val_stem_overlap_count": len(stem_overlap),
        "train_val_stem_overlap_examples": stem_overlap[:20],
        "train_val_sha256_overlap_count": len(sha_overlap),
        "train_val_sha256_overlap_examples": sha_overlap[:10],
        "sha256_check_enabled": bool(args.check_sha256_overlap),
    }

    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
