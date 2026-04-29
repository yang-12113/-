from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from detector_mainline_common import PROJECT_ROOT, assert_project_venv, ensure_dir

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return len([line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])


def main() -> int:
    assert_project_venv()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--val-img-dir",
        default=str((PROJECT_ROOT / "datasets" / "orchard_person_v6_targeted" / "images" / "val").resolve()),
    )
    parser.add_argument(
        "--val-label-dir",
        default=str((PROJECT_ROOT / "datasets" / "orchard_person_v6_targeted" / "labels" / "val").resolve()),
    )
    parser.add_argument("--pred-label-dir", required=True)
    parser.add_argument(
        "--out-root",
        default=str((PROJECT_ROOT / "hard_cases" / "mined").resolve()),
    )
    parser.add_argument("--force-reset-out-root", action="store_true")
    args = parser.parse_args()

    val_img_dir = Path(args.val_img_dir).resolve()
    val_label_dir = Path(args.val_label_dir).resolve()
    pred_label_dir = Path(args.pred_label_dir).resolve()
    out_root = Path(args.out_root).resolve()

    if not pred_label_dir.exists():
        raise FileNotFoundError(f"Prediction label directory does not exist: {pred_label_dir}")
    if out_root.exists() and any(out_root.iterdir()) and not args.force_reset_out_root:
        raise FileExistsError(
            f"Output root is not empty: {out_root}. Pass --force-reset-out-root to clear only this hard-case output root."
        )
    if out_root.exists() and args.force_reset_out_root:
        shutil.rmtree(out_root)

    out_fp = ensure_dir(out_root / "false_positive_bg")
    out_fn = ensure_dir(out_root / "possible_false_negative")
    out_multi = ensure_dir(out_root / "multi_person")

    summary = {"false_positive_bg": 0, "possible_false_negative": 0, "multi_person": 0}
    for image in sorted(val_img_dir.iterdir()):
        if image.suffix.lower() not in IMG_EXTS:
            continue
        gt_label = val_label_dir / f"{image.stem}.txt"
        pred_label = pred_label_dir / f"{image.stem}.txt"

        gt_count = count_lines(gt_label)
        pred_count = count_lines(pred_label)

        if gt_count == 0 and pred_count > 0:
            shutil.copy2(image, out_fp / image.name)
            summary["false_positive_bg"] += 1
        if gt_count > 0 and pred_count == 0:
            shutil.copy2(image, out_fn / image.name)
            summary["possible_false_negative"] += 1
        if gt_count >= 2:
            shutil.copy2(image, out_multi / image.name)
            summary["multi_person"] += 1

    report = {
        "val_img_dir": str(val_img_dir),
        "val_label_dir": str(val_label_dir),
        "pred_label_dir": str(pred_label_dir),
        "out_root": str(out_root),
        "summary": summary,
    }
    (out_root / "mine_hard_cases_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
