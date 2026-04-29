from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import yaml

from detector_mainline_common import DATASETS_ROOT, assert_project_venv, reset_output_dir

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_GROUPS = {
    "hc_fp_": (Path(r"D:\orchard_farmer_group1\hard_cases\false_positive_bg"), 120),
    "hc_fn_": (Path(r"D:\orchard_farmer_group1\hard_cases\possible_false_negative"), 120),
    "hc_mul_": (Path(r"D:\orchard_farmer_group1\hard_cases\multi_person"), 120),
}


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
    if not folder.exists():
        return []
    return sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMG_EXTS)


def img_to_label(path: Path) -> Path:
    parts = list(path.parts)
    if "images" in parts:
        parts[parts.index("images")] = "labels"
        return Path(*parts).with_suffix(".txt")
    return path.with_suffix(".txt")


def copy_dataset_split(src_root: Path, dst_root: Path, split: str) -> int:
    src_img_dir = src_root / "images" / split
    src_lbl_dir = src_root / "labels" / split
    dst_img_dir = dst_root / "images" / split
    dst_lbl_dir = dst_root / "labels" / split
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for image in collect_images(src_img_dir):
        shutil.copy2(image, dst_img_dir / image.name)
        label = src_lbl_dir / f"{image.stem}.txt"
        if label.exists():
            shutil.copy2(label, dst_lbl_dir / label.name)
        elif split == "train":
            (dst_lbl_dir / f"{image.stem}.txt").write_text("", encoding="utf-8")
        count += 1
    return count


def assert_allowed_label_dir(label_dir: Path, allow_val_label_source: bool) -> None:
    path_text = str(label_dir).replace("\\", "/").lower()
    if "/labels/val" in path_text and not allow_val_label_source:
        raise ValueError(
            "Refusing to import train labels from a val label directory. "
            "Pass --allow-val-label-source only if you are intentionally reproducing the historical leak."
        )


def import_hard_cases(
    *,
    dst_root: Path,
    hard_case_label_dir: Path,
    allow_val_label_source: bool,
    seed: int,
) -> dict[str, int]:
    assert_allowed_label_dir(hard_case_label_dir, allow_val_label_source)
    random.seed(seed)

    dst_img_dir = dst_root / "images" / "train"
    dst_lbl_dir = dst_root / "labels" / "train"
    summary: dict[str, int] = {}

    for prefix, (src_dir, cap) in DEFAULT_GROUPS.items():
        images = collect_images(src_dir)
        if len(images) > cap:
            images = random.sample(images, cap)
        summary[prefix] = len(images)

        for image in images:
            new_name = prefix + image.name
            shutil.copy2(image, dst_img_dir / new_name)

            src_label = hard_case_label_dir / f"{image.stem}.txt"
            dst_label = dst_lbl_dir / f"{Path(new_name).stem}.txt"
            if src_label.exists():
                shutil.copy2(src_label, dst_label)
            elif prefix == "hc_fp_":
                dst_label.write_text("", encoding="utf-8")
            else:
                raise FileNotFoundError(
                    f"Missing hard-case label for {image.name} in {hard_case_label_dir}. "
                    "Supply the correct label directory or skip hard-case import."
                )

    return summary


def main() -> int:
    assert_project_venv()

    parser = argparse.ArgumentParser()
    parser.add_argument("--base-data-yaml", required=True)
    parser.add_argument(
        "--dst-root",
        default=r"D:\orchard_farmer_group1\datasets\orchard_person_v5_focus",
    )
    parser.add_argument("--hard-case-label-dir")
    parser.add_argument("--allow-val-label-source", action="store_true")
    parser.add_argument("--force-reset-dst", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    base_data_yaml = Path(args.base_data_yaml).resolve()
    if args.hard_case_label_dir:
        assert_allowed_label_dir(Path(args.hard_case_label_dir).resolve(), args.allow_val_label_source)

    cfg = read_yaml(base_data_yaml)
    base_root = resolve_dataset_root(base_data_yaml, cfg)
    dst_root = reset_output_dir(
        Path(args.dst_root).resolve(),
        allowed_root=DATASETS_ROOT,
        force=args.force_reset_dst,
        source_roots=[base_root],
    )

    train_count = copy_dataset_split(base_root, dst_root, "train")
    val_count = copy_dataset_split(base_root, dst_root, "val")

    hard_case_summary: dict[str, int] = {}
    if args.hard_case_label_dir:
        hard_case_summary = import_hard_cases(
            dst_root=dst_root,
            hard_case_label_dir=Path(args.hard_case_label_dir).resolve(),
            allow_val_label_source=args.allow_val_label_source,
            seed=args.seed,
        )

    new_cfg = dict(cfg)
    new_cfg["path"] = str(dst_root).replace("\\", "/")
    data_yaml_dst = dst_root / "data.yaml"
    with data_yaml_dst.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(new_cfg, handle, sort_keys=False, allow_unicode=True)

    report = {
        "base_data_yaml": str(base_data_yaml),
        "base_root": str(base_root),
        "dst_root": str(dst_root),
        "force_reset_dst": bool(args.force_reset_dst),
        "hard_case_label_dir": str(Path(args.hard_case_label_dir).resolve()) if args.hard_case_label_dir else None,
        "allow_val_label_source": bool(args.allow_val_label_source),
        "copied_base_train_count": train_count,
        "copied_base_val_count": val_count,
        "hard_case_import_summary": hard_case_summary,
        "data_yaml_dst": str(data_yaml_dst),
    }
    report_path = dst_root / "v5_focus_build_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
