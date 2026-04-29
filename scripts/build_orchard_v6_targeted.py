from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import yaml

from detector_mainline_common import DATASETS_ROOT, assert_project_venv, reset_output_dir

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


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


def collect_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMG_EXTS)


def copy_split(src_root: Path, dst_root: Path, split: str) -> int:
    src_img = src_root / "images" / split
    src_lbl = src_root / "labels" / split
    dst_img = dst_root / "images" / split
    dst_lbl = dst_root / "labels" / split
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    count = 0
    for image in collect_images(src_img):
        shutil.copy2(image, dst_img / image.name)
        label = src_lbl / f"{image.stem}.txt"
        if label.exists():
            shutil.copy2(label, dst_lbl / label.name)
        else:
            (dst_lbl / f"{image.stem}.txt").write_text("", encoding="utf-8")
        count += 1
    return count


def parse_labels(txt_path: Path) -> list[tuple[int, float, float, float, float]]:
    boxes: list[tuple[int, float, float, float, float]] = []
    if not txt_path.exists():
        return boxes
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_raw, x_raw, y_raw, w_raw, h_raw = parts
        try:
            boxes.append((int(float(cls_raw)), float(x_raw), float(y_raw), float(w_raw), float(h_raw)))
        except ValueError:
            continue
    return boxes


def is_edge(boxes: list[tuple[int, float, float, float, float]]) -> bool:
    return any(
        x - w / 2 <= 0.04 or x + w / 2 >= 0.96 or y - h / 2 <= 0.04 or y + h / 2 >= 0.96
        for _, x, y, w, h in boxes
    )


def is_close(boxes: list[tuple[int, float, float, float, float]]) -> bool:
    return any(w * h >= 0.18 or w >= 0.45 or h >= 0.75 for _, _, _, w, h in boxes)


def is_tiny(boxes: list[tuple[int, float, float, float, float]]) -> bool:
    return any(w * h <= 0.02 for _, _, _, w, h in boxes)


def is_crowd(boxes: list[tuple[int, float, float, float, float]]) -> bool:
    return len(boxes) >= 2


def oversample_train(
    *,
    src_root: Path,
    dst_root: Path,
    seed: int,
    enable_duplicate_oversampling: bool,
) -> dict[str, int]:
    src_img = src_root / "images" / "train"
    src_lbl = src_root / "labels" / "train"
    dst_img = dst_root / "images" / "train"
    dst_lbl = dst_root / "labels" / "train"

    edge: list[Path] = []
    close: list[Path] = []
    crowd: list[Path] = []
    tiny: list[Path] = []

    for image in collect_images(src_img):
        boxes = parse_labels(src_lbl / f"{image.stem}.txt")
        if not boxes:
            continue
        if is_edge(boxes):
            edge.append(image)
        if is_close(boxes):
            close.append(image)
        if is_crowd(boxes):
            crowd.append(image)
        if is_tiny(boxes):
            tiny.append(image)

    groups = {
        "edge_": (edge, 180),
        "close_": (close, 160),
        "crowd_": (crowd, 180),
        "tiny_": (tiny, 160),
    }

    random.seed(seed)
    summary: dict[str, int] = {}
    if not enable_duplicate_oversampling:
        for prefix, (items, cap) in groups.items():
            summary[prefix] = min(len(items), cap)
        return summary

    for prefix, (items, cap) in groups.items():
        if len(items) > cap:
            items = random.sample(items, cap)
        summary[prefix] = len(items)
        for image in items:
            new_name = prefix + image.name
            shutil.copy2(image, dst_img / new_name)
            label = src_lbl / f"{image.stem}.txt"
            dst_label = dst_lbl / f"{Path(new_name).stem}.txt"
            if label.exists():
                shutil.copy2(label, dst_label)
            else:
                dst_label.write_text("", encoding="utf-8")
    return summary


def main() -> int:
    assert_project_venv()

    parser = argparse.ArgumentParser()
    parser.add_argument("--src-data-yaml", required=True)
    parser.add_argument(
        "--dst-root",
        default=r"D:\orchard_farmer_group1\datasets\orchard_person_v6_targeted",
    )
    parser.add_argument("--force-reset-dst", action="store_true")
    parser.add_argument(
        "--enable-duplicate-oversampling",
        action="store_true",
        help="Opt in to the historical duplicate-copy oversampling. Disabled by default to avoid reintroducing train duplication.",
    )
    parser.add_argument("--seed", type=int, default=42)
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

    copied_train = copy_split(src_root, dst_root, "train")
    copied_val = copy_split(src_root, dst_root, "val")
    oversample_summary = oversample_train(
        src_root=src_root,
        dst_root=dst_root,
        seed=args.seed,
        enable_duplicate_oversampling=args.enable_duplicate_oversampling,
    )

    new_cfg = dict(cfg)
    new_cfg["path"] = str(dst_root).replace("\\", "/")
    data_yaml_dst = dst_root / "data.yaml"
    with data_yaml_dst.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(new_cfg, handle, sort_keys=False, allow_unicode=True)

    report = {
        "src_data_yaml": str(src_data_yaml),
        "src_root": str(src_root),
        "dst_root": str(dst_root),
        "force_reset_dst": bool(args.force_reset_dst),
        "enable_duplicate_oversampling": bool(args.enable_duplicate_oversampling),
        "copied_train_count": copied_train,
        "copied_val_count": copied_val,
        "oversample_summary": oversample_summary,
        "data_yaml_dst": str(data_yaml_dst),
    }
    report_path = dst_root / "v6_targeted_build_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
