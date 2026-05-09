from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(r"D:\orchard_farmer_group1")
RUN_NAME = "orchard_person_v7_clean_dedup_industrial_ft35_8963"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8-sig")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fix_strict_compare(root: Path, run: str) -> None:
    docs = root / "docs"
    compare_json = docs / "detector_candidate_vs_baseline_strict_compare.json"
    if not compare_json.exists():
        return
    payload = read_json(compare_json)
    payload["recommended_next"] = (
        f"Freeze the current winner {run} as the working detector baseline, keep conf030 predict artifacts, and treat ONNX only as smoke-level evidence."
    )
    write_text(compare_json, json.dumps(payload, ensure_ascii=False, indent=2))

    compare_md = docs / "detector_candidate_vs_baseline_strict_compare.md"
    delta = payload.get("delta_candidate_minus_baseline") or {}
    lines = [
        "# Detector candidate vs baseline strict compare",
        "",
        f"- candidate_run: `{payload.get('candidate_run')}`",
        f"- baseline_run: `{payload.get('baseline_run')}`",
        f"- winner_by_map50_95: `{payload.get('winner_by_map50_95')}`",
        f"- delta_precision: {delta.get('precision')}",
        f"- delta_recall: {delta.get('recall')}",
        f"- delta_map50: {delta.get('map50')}",
        f"- delta_map50_95: {delta.get('map50_95')}",
        "",
        f"- recommended_next: {payload['recommended_next']}",
    ]
    write_text(compare_md, "\n".join(lines))


def refresh_predict_index(root: Path, run: str) -> None:
    docs = root / "docs"
    runs = root / "runs"
    runtime_entry = docs / "current_detector_runtime_entry.json"
    runtime_payload = read_json(runtime_entry) if runtime_entry.exists() else {}
    candidate_model = runtime_payload.get("current_detector_model") or str((runs / run / "weights" / "best.pt").resolve())
    paths = {
        "candidate_run": run,
        "candidate_model": str(Path(candidate_model).resolve()),
        "conf025_dir": str(runs / f"{run}_conf025"),
        "conf030_dir": str(runs / f"{run}_conf030"),
        "conf036_dir": str(runs / f"{run}_conf036"),
        "orchard_video_conf030_dir": str(runs / f"{run}_orchard_video_conf030"),
        "frames_dense_conf030_dir": str(runs / f"{run}_frames_dense_conf030"),
        "car_video_conf030_dir": str(runs / f"{run}_car_video_conf030"),
    }
    status = {k: Path(v).exists() for k, v in paths.items() if k != "candidate_run"}
    payload = {
        "candidate_run": run,
        "predict_validation_paths": paths,
        "predict_validation_status": status,
        "all_predict_targets_ready": all(status.values()),
        "source_runtime_entry": str(runtime_entry),
        "note": "This file is the normalized predict-validation index for the current detector candidate.",
    }
    write_text(docs / "detector_candidate_predict_index.json", json.dumps(payload, ensure_ascii=False, indent=2))


def refresh_handoff(root: Path) -> None:
    script = root / "scripts" / "finalize_detector_handoff_entry.py"
    subprocess.run([sys.executable, str(script)], check=True, timeout=300)


def refresh_runtime(root: Path) -> None:
    script = root / "scripts" / "build_current_detector_runtime_entry.py"
    subprocess.run([sys.executable, str(script)], check=True, timeout=300)


def refresh_working_baseline(root: Path, run: str) -> None:
    docs = root / "docs"
    runs = root / "runs"
    wb = root / "handoff" / "working_baselines" / run
    wb.mkdir(parents=True, exist_ok=True)

    sources = {
        "best_pt": runs / run / "weights" / "best.pt",
        "last_pt": runs / run / "weights" / "last.pt",
        "args_yaml": runs / run / "args.yaml",
        "results_csv": runs / run / "results.csv",
        "official_val_json": docs / f"official_val__{run}.json",
        "strict_compare_json": docs / "detector_candidate_vs_baseline_strict_compare.json",
        "runtime_entry_json": docs / "current_detector_runtime_entry.json",
        "handoff_entry_json": docs / "detector_handoff_entry.json",
        "predict_index_json": docs / "detector_candidate_predict_index.json",
        "freeze_manifest_json": root / "handoff" / "candidates" / run / "manifest" / "freeze_manifest.json",
    }
    names = {
        "best_pt": "best.pt",
        "last_pt": "last.pt",
        "args_yaml": "args.yaml",
        "results_csv": "results.csv",
        "official_val_json": f"official_val__{run}.json",
        "strict_compare_json": "detector_candidate_vs_baseline_strict_compare.json",
        "runtime_entry_json": "current_detector_runtime_entry.json",
        "handoff_entry_json": "detector_handoff_entry.json",
        "predict_index_json": "detector_candidate_predict_index.json",
        "freeze_manifest_json": "freeze_manifest.json",
    }

    rows = []
    manifest_files = []
    for key, src in sources.items():
        if not src.exists():
            continue
        dst = wb / names[key]
        shutil.copy2(src, dst)
        rows.append({
            "key": key,
            "source_path": str(src),
            "snapshot_path": str(dst),
            "action": "copied",
            "size_bytes": dst.stat().st_size,
            "source_sha256": sha256_file(src),
            "snapshot_sha256": sha256_file(dst),
            "previous_sha256": "",
            "stale_backup_path": "",
        })
        manifest_files.append({
            "key": key,
            "source_path": str(src),
            "snapshot_path": str(dst),
            "action": "copied",
            "size_bytes": dst.stat().st_size,
            "source_sha256": sha256_file(src),
            "snapshot_sha256": sha256_file(dst),
        })

    hashes = wb / "snapshot_hashes.csv"
    with hashes.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["key", "source_path", "snapshot_path", "action", "size_bytes", "source_sha256", "snapshot_sha256", "previous_sha256", "stale_backup_path"])
        writer.writeheader()
        writer.writerows(rows)

    manifest = {
        "run_name": run,
        "snapshot_dir": str(wb),
        "file_count": len(manifest_files),
        "files": manifest_files,
        "generated_files": {
            "snapshot_hashes_csv": str(hashes),
            "snapshot_manifest_json": str(wb / "snapshot_manifest.json"),
        },
        "note": "Working baseline snapshot refreshed from latest canonical detector artifacts.",
    }
    write_text(wb / "snapshot_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))


def refresh_exports(root: Path, run: str) -> None:
    export_dir = root / "exports" / "current_baseline"
    export_dir.mkdir(parents=True, exist_ok=True)
    onnx_srcs = [
        root / "handoff" / "candidates" / run / "weights" / "best.onnx",
        root / "handoff" / "weights" / "best.onnx",
    ]
    for src in onnx_srcs:
        if src.exists():
            shutil.copy2(src, export_dir / "best.onnx")
            break
    readme = (
        "current_baseline export\n"
        "- best.onnx, if present, is copied here for canonical export lookup.\n"
        "- This remains smoke-level export evidence only, not deployment-ready proof.\n"
    )
    write_text(export_dir / "README.txt", readme)


def assemble_delivery(root: Path, run: str) -> None:
    script = root / "scripts" / "assemble_group1_detector_delivery.py"
    subprocess.run([sys.executable, str(script), "--project-root", str(root), "--run-name", run], check=True, timeout=300)


def main() -> int:
    ap = argparse.ArgumentParser(description="Repair the current detector closure chain: compare text, predict index, handoff, runtime entry, working baseline, exports, and delivery package.")
    ap.add_argument("--project-root", default=str(PROJECT_ROOT))
    ap.add_argument("--run-name", default=RUN_NAME)
    args = ap.parse_args()

    root = Path(args.project_root)
    run = args.run_name

    fix_strict_compare(root, run)
    refresh_predict_index(root, run)
    refresh_handoff(root)
    refresh_runtime(root)
    refresh_working_baseline(root, run)
    refresh_exports(root, run)
    assemble_delivery(root, run)

    summary = {
        "project_root": str(root),
        "run_name": run,
        "fixed": [
            "strict_compare recommended_next mojibake replaced with stable English text",
            "detector_candidate_predict_index.json refreshed from current directories",
            "detector_handoff_entry.json and detector_handoff_entry.md re-finalized",
            "current_detector_runtime_entry.json regenerated with working baseline fields",
            "working baseline snapshot refreshed from latest canonical artifacts",
            "exports/current_baseline canonicalized",
            "group1 detector delivery reassembled from latest canonical sources",
        ],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
