from __future__ import annotations

import argparse
import shutil
from pathlib import Path

PROJECT_ROOT = Path(r"D:\orchard_farmer_group1")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        ensure_dir(dst.parent)
        shutil.copy2(src, dst)


def newest_match(root: Path, pattern: str) -> Path | None:
    matches = [p for p in root.rglob(pattern) if p.is_file()]
    if not matches:
        return None
    return sorted(matches, key=lambda p: p.stat().st_mtime, reverse=True)[0]


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8-sig")


def main() -> int:
    ap = argparse.ArgumentParser(description="Assemble the current group1 detector delivery from the latest canonical artifacts.")
    ap.add_argument("--project-root", default=str(PROJECT_ROOT))
    ap.add_argument("--run-name", default="orchard_person_v7_clean_dedup_industrial_ft35_8963")
    ap.add_argument("--delivery-dir", default=None)
    args = ap.parse_args()

    root = Path(args.project_root)
    run = args.run_name
    delivery_dir = Path(args.delivery_dir) if args.delivery_dir else root / "handoff" / "deliveries" / "group1_detector_2026-04-21"

    docs = root / "docs"
    runs = root / "runs"
    wb = root / "handoff" / "working_baselines" / run
    predict_root = docs / "predict_pack" / "current_candidate_conf030"
    delivery_docs = ensure_dir(delivery_dir / "docs")
    delivery_predict = ensure_dir(delivery_dir / "predict_pack")
    delivery_snapshot = ensure_dir(delivery_dir / "snapshot")
    delivery_weights = ensure_dir(delivery_dir / "weights")
    delivery_reg = ensure_dir(delivery_dir / "regression")

    # Root artifacts
    copy_if_exists(runs / run / "args.yaml", delivery_dir / "args.yaml")
    copy_if_exists(runs / run / "results.csv", delivery_dir / "results.csv")
    copy_if_exists(wb / "best.pt", delivery_weights / "best.pt")

    # Canonical docs
    mapping = {
        docs / f"official_val__{run}.json": delivery_docs / "official_val.json",
        docs / "detector_candidate_vs_baseline_strict_compare.json": delivery_docs / "strict_compare.json",
        docs / "detector_candidate_predict_index.json": delivery_docs / "detector_candidate_predict_index.json",
        docs / "detector_handoff_entry.json": delivery_docs / "detector_handoff_entry.json",
        docs / "current_detector_runtime_entry.json": delivery_docs / "current_detector_runtime_entry.json",
        docs / "delivery" / "detection_schema.md": delivery_docs / "detection_schema.md",
        docs / "delivery" / "sample_detection_output.json": delivery_docs / "sample_detection_output.json",
        docs / "delivery" / "speed_smoke_pt.json": delivery_docs / "speed_smoke_pt.json",
        docs / "delivery" / "speed_smoke_pt.md": delivery_docs / "speed_smoke_pt.md",
        docs / "delivery" / "onnx_smoke.md": delivery_docs / "onnx_smoke.md",
        docs / "delivery" / "val_compare_hashes.csv": delivery_docs / "val_compare_hashes.csv",
        docs / "delivery" / "val_compare_status.json": delivery_docs / "val_compare_status.json",
    }
    latest_entry_audit = newest_match(docs, "detector_entry_audit*.md")
    if latest_entry_audit:
        mapping[latest_entry_audit] = delivery_docs / "detector_entry_audit.md"
    for src, dst in mapping.items():
        copy_if_exists(src, dst)

    # Snapshot from latest working baseline
    copy_if_exists(wb / "snapshot_manifest.json", delivery_snapshot / "snapshot_manifest.json")
    copy_if_exists(wb / "snapshot_hashes.csv", delivery_snapshot / "snapshot_hashes.csv")

    # Predict pack
    copy_if_exists(predict_root / "orchard_video" / "video_detection.json", delivery_predict / "orchard_video" / "video_detection.json")
    copy_if_exists(predict_root / "car_video" / "video_detection.json", delivery_predict / "car_video" / "video_detection.json")
    copy_if_exists(predict_root / "frames_dense" / "bucket_report.json", delivery_predict / "frames_dense" / "bucket_report.json")

    # Regression pack
    latest_regression = newest_match(root, "orchard_regression_manifest.csv")
    if latest_regression:
        copy_if_exists(latest_regression, delivery_reg / "orchard_regression_manifest.csv")

    # Top-level notes regenerated in ASCII-safe wording.
    write_text(
        delivery_dir / "delivery_readme.md",
        "# delivery readme\n\n"
        "## scope\n"
        "This package contains the group1 detector closure artifacts only.\n\n"
        "## included\n"
        "- frozen detector baseline\n"
        "- official val evidence\n"
        "- strict compare evidence\n"
        "- detector entry audit\n"
        "- conf030 predict pack\n"
        "- orchard regression manifest\n"
        "- detector schema\n"
        "- sample detection json\n"
        "- pt speed smoke\n"
        "- snapshot manifest and hashes\n\n"
        "## not included as mainline scope\n"
        "- reid\n"
        "- tracking runtime\n"
        "- ros bridge\n"
        "- vehicle-side integration\n"
        "- deep deployment optimization\n\n"
        "## default rule\n"
        "All detector actions must explicitly use the latest model absolute path, not CURRENT_MAINLINE_MODEL.\n",
    )
    write_text(
        delivery_dir / "freeze_note.md",
        f"# freeze note\n\n"
        f"- detector run: {run}\n"
        "- status: working baseline frozen for detector delivery\n"
        "- model: weights/best.pt\n"
        "- note: this delivery is detector-only\n"
        "- note: current main validation path is .pt\n"
        "- note: onnx, if present, is smoke only and not deployment ready\n",
    )

    print(f"DELIVERY_DIR={delivery_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
