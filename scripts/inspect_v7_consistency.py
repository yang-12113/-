from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from detector_mainline_common import (
    CURRENT_MAINLINE_RUN,
    assert_project_venv,
    candidate_root_for_run,
    docs_report_path,
)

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


def resolve_split_dir(root: Path, raw_value: Any) -> Path:
    value = raw_value[0] if isinstance(raw_value, list) else raw_value
    path = Path(str(value))
    if not path.is_absolute():
        path = (root / path).resolve()
    return path.resolve()


def collect_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in IMG_EXTS)


def rel_stem(path: Path, root: Path) -> str:
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = path
    return str(rel.with_suffix("")).replace("\\", "/")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def to_float(value: Any) -> float | None:
    try:
        if value in (None, ""):
            return None
        return float(value)
    except Exception:
        return None


def read_results_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    output = []
    for row in rows:
        normalized = {}
        for key, value in row.items():
            numeric = to_float(value)
            normalized[key] = numeric if numeric is not None else value
        output.append(normalized)
    return output


def metric_subset(row: dict) -> dict:
    keys = [
        "epoch",
        "fitness",
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
    ]
    return {key: row.get(key) for key in keys if key in row}


def absdiff(a: Any, b: Any) -> float | None:
    a_num = to_float(a)
    b_num = to_float(b)
    if a_num is None or b_num is None:
        return None
    return abs(a_num - b_num)


def main() -> int:
    assert_project_venv()

    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=r"D:\orchard_farmer_group1")
    parser.add_argument("--run-name", default=CURRENT_MAINLINE_RUN)
    parser.add_argument("--candidate-root")
    parser.add_argument("--data-yaml")
    parser.add_argument("--metric-compare-json")
    parser.add_argument("--out-json")
    parser.add_argument("--out-md")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    run_dir = project_root / "runs" / args.run_name
    candidate_root = Path(args.candidate_root).resolve() if args.candidate_root else candidate_root_for_run(args.run_name)

    results_csv = run_dir / "results.csv"
    data_yaml = Path(args.data_yaml).resolve() if args.data_yaml else candidate_root / "train_artifacts" / "data.yaml"
    metric_compare_json = (
        Path(args.metric_compare_json).resolve()
        if args.metric_compare_json
        else candidate_root / "manifest" / "metric_compare.json"
    )
    out_json = Path(args.out_json).resolve() if args.out_json else docs_report_path("metric_audit", args.run_name, ".json")
    out_md = Path(args.out_md).resolve() if args.out_md else docs_report_path("metric_audit", args.run_name, ".md")

    if not results_csv.exists():
        raise FileNotFoundError(results_csv)
    if not data_yaml.exists():
        raise FileNotFoundError(data_yaml)
    if not metric_compare_json.exists():
        raise FileNotFoundError(metric_compare_json)

    rows = read_results_csv(results_csv)
    if not rows:
        raise RuntimeError("results.csv is empty")

    last_row = rows[-1]
    if "fitness" in last_row and isinstance(last_row.get("fitness"), float):
        best_row = max(rows, key=lambda row: row.get("fitness", float("-inf")))
        best_by = "fitness"
    else:
        best_row = max(rows, key=lambda row: row.get("metrics/mAP50-95(B)", float("-inf")))
        best_by = "metrics/mAP50-95(B)"

    metric_compare = json.loads(metric_compare_json.read_text(encoding="utf-8"))
    actual = metric_compare["actual"]
    expected = metric_compare["expected"]

    compare_with_last = {
        "precision": absdiff(actual["precision"], last_row.get("metrics/precision(B)")),
        "recall": absdiff(actual["recall"], last_row.get("metrics/recall(B)")),
        "map50": absdiff(actual["map50"], last_row.get("metrics/mAP50(B)")),
        "map50_95": absdiff(actual["map50_95"], last_row.get("metrics/mAP50-95(B)")),
    }
    compare_with_best = {
        "precision": absdiff(actual["precision"], best_row.get("metrics/precision(B)")),
        "recall": absdiff(actual["recall"], best_row.get("metrics/recall(B)")),
        "map50": absdiff(actual["map50"], best_row.get("metrics/mAP50(B)")),
        "map50_95": absdiff(actual["map50_95"], best_row.get("metrics/mAP50-95(B)")),
    }

    cfg = read_yaml(data_yaml)
    root = resolve_dataset_root(data_yaml, cfg)
    train_dir = resolve_split_dir(root, cfg["train"])
    val_dir = resolve_split_dir(root, cfg["val"])
    train_images = collect_images(train_dir)
    val_images = collect_images(val_dir)

    train_stems = {rel_stem(path, root): str(path) for path in train_images}
    val_stems = {rel_stem(path, root): str(path) for path in val_images}
    stem_overlap = sorted(set(train_stems) & set(val_stems))

    train_hashes: dict[str, list[str]] = {}
    for image in train_images:
        digest = sha256_file(image)
        train_hashes.setdefault(digest, []).append(str(image))

    sha_overlap = []
    for image in val_images:
        digest = sha256_file(image)
        if digest in train_hashes:
            sha_overlap.append(
                {
                    "sha256": digest,
                    "val_image": str(image),
                    "train_images": train_hashes[digest],
                }
            )

    conclusion = {
        "actual_matches_last_row_better": sum(value or 999 for value in compare_with_last.values())
        <= sum(value or 999 for value in compare_with_best.values()),
        "expected_recall_near_last_row": absdiff(expected["recall"], last_row.get("metrics/recall(B)")),
        "expected_recall_near_best_row": absdiff(expected["recall"], best_row.get("metrics/recall(B)")),
        "train_val_stem_overlap_count": len(stem_overlap),
        "train_val_sha256_overlap_count": len(sha_overlap),
    }

    report = {
        "run_name": args.run_name,
        "results_csv": str(results_csv),
        "data_yaml": str(data_yaml),
        "metric_compare_json": str(metric_compare_json),
        "results_last_row": metric_subset(last_row),
        "results_best_row": {"selected_by": best_by, **metric_subset(best_row)},
        "actual_vs_results_last_absdiff": compare_with_last,
        "actual_vs_results_best_absdiff": compare_with_best,
        "dataset_check": {
            "dataset_root": str(root),
            "train_dir": str(train_dir),
            "val_dir": str(val_dir),
            "train_count": len(train_images),
            "val_count": len(val_images),
            "train_val_stem_overlap_count": len(stem_overlap),
            "train_val_stem_overlap_examples": stem_overlap[:20],
            "train_val_sha256_overlap_count": len(sha_overlap),
            "train_val_sha256_overlap_examples": sha_overlap[:10],
        },
        "conclusion": conclusion,
        "outputs": {"json": str(out_json), "md": str(out_md)},
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# Detector Metric Audit",
        "",
        f"- run_name: `{args.run_name}`",
        f"- candidate_root: `{candidate_root}`",
        "",
        "## Metric compare",
        f"- expected recall: {expected['recall']}",
        f"- actual recall: {actual['recall']}",
        f"- delta recall: {metric_compare['delta']['recall']}",
        "",
        "## results.csv last row",
    ]
    for key, value in metric_subset(last_row).items():
        md_lines.append(f"- {key}: {value}")
    md_lines.extend(["", "## results.csv best row", f"- selected_by: {best_by}"])
    for key, value in metric_subset(best_row).items():
        md_lines.append(f"- {key}: {value}")
    md_lines.extend(
        [
            "",
            "## dataset leakage check",
            f"- train_count: {len(train_images)}",
            f"- val_count: {len(val_images)}",
            f"- stem_overlap_count: {len(stem_overlap)}",
            f"- sha256_overlap_count: {len(sha_overlap)}",
            "",
            "## conclusion",
        ]
    )
    for key, value in conclusion.items():
        md_lines.append(f"- {key}: {value}")
    out_md.write_text("\n".join(md_lines), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nREPORT_JSON={out_json}")
    print(f"REPORT_MD={out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
