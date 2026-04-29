from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_status(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    return {
        "path": str(resolved),
        "exists": resolved.exists(),
        "kind": "dir" if resolved.is_dir() else "file" if resolved.is_file() else "missing",
        "size_bytes": resolved.stat().st_size if resolved.is_file() else None,
    }


def audit_working_baseline(root: Path, run_name: str) -> dict[str, Any]:
    snapshot_dir = root / "handoff" / "working_baselines" / run_name
    manifest_path = snapshot_dir / "snapshot_manifest.json"
    hashes_path = snapshot_dir / "snapshot_hashes.csv"
    required = [
        "best.pt",
        "last.pt",
        "args.yaml",
        "results.csv",
        f"official_val__{run_name}.json",
        "detector_candidate_vs_baseline_strict_compare.json",
        "current_detector_runtime_entry.json",
        "detector_handoff_entry.json",
        "detector_candidate_predict_index.json",
        "freeze_manifest.json",
        "snapshot_manifest.json",
        "snapshot_hashes.csv",
    ]
    checks = {name: file_status(snapshot_dir / name) for name in required}
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    hash_rows: list[dict[str, str]] = []
    if hashes_path.exists():
        with hashes_path.open("r", encoding="utf-8-sig", newline="") as handle:
            hash_rows = list(csv.DictReader(handle))

    stale_records = []
    for row in manifest.get("files", []):
        if row.get("action") == "replaced":
            backup = row.get("stale_backup_path")
            stale_records.append(
                {
                    "key": row.get("key"),
                    "stale_backup_path": backup,
                    "stale_backup_exists": bool(backup and Path(backup).exists()),
                }
            )
    for row in manifest.get("generated_replacements", []):
        backup = row.get("stale_backup_path")
        stale_records.append(
            {
                "key": Path(row.get("path", "generated")).name,
                "stale_backup_path": backup,
                "stale_backup_exists": bool(backup and Path(backup).exists()),
            }
        )

    return {
        "snapshot_dir": str(snapshot_dir.resolve()),
        "all_required_snapshot_assets_exist": all(item["exists"] for item in checks.values()),
        "manifest_parse_ok": bool(manifest),
        "hashes_parse_ok": bool(hash_rows),
        "checks": checks,
        "manifest_file_count": manifest.get("file_count"),
        "hash_row_count": len(hash_rows),
        "stale_records": stale_records,
        "stale_records_ok": all(item["stale_backup_exists"] for item in stale_records),
    }


def audit_runtime_working_pointer(root: Path, runtime_entry: dict[str, Any], run_name: str) -> dict[str, Any]:
    snapshot_dir = (root / "handoff" / "working_baselines" / run_name).resolve()
    expected = {
        "working_baseline_dir": snapshot_dir,
        "working_baseline_model": snapshot_dir / "best.pt",
        "working_baseline_snapshot_manifest": snapshot_dir / "snapshot_manifest.json",
        "working_baseline_hashes_csv": snapshot_dir / "snapshot_hashes.csv",
    }
    checks = {}
    for key, expected_path in expected.items():
        raw = runtime_entry.get(key)
        actual = Path(raw).resolve() if raw else None
        checks[key] = {
            "present": raw is not None,
            "path": str(actual) if actual else None,
            "expected": str(expected_path),
            "matches_expected": actual == expected_path if actual else False,
            "exists": actual.exists() if actual else False,
        }
    return {
        "all_pointer_fields_present": all(item["present"] for item in checks.values()),
        "all_pointer_fields_match_expected": all(item["matches_expected"] for item in checks.values()),
        "all_pointer_paths_exist": all(item["exists"] for item in checks.values()),
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit current detector winner assets without training or prediction.")
    parser.add_argument("--project-root", default=r"D:\orchard_farmer_group1")
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--include-working-baseline", action="store_true")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    docs = root / "docs"
    runtime_entry_path = docs / "current_detector_runtime_entry.json"
    handoff_entry_path = docs / "detector_handoff_entry.json"
    predict_index_path = docs / "detector_candidate_predict_index.json"
    strict_compare_path = docs / "detector_candidate_vs_baseline_strict_compare.json"

    runtime_entry = read_json(runtime_entry_path)
    run_name = runtime_entry.get("current_detector_run")
    model_path = Path(runtime_entry.get("current_detector_model", "")).resolve()
    if not run_name:
        raise RuntimeError(f"Missing current_detector_run in {runtime_entry_path}")
    if runtime_entry.get("winner_by_map50_95") and runtime_entry["winner_by_map50_95"] != run_name:
        raise RuntimeError(
            f"Detector runtime entry is split: current={run_name} winner={runtime_entry['winner_by_map50_95']}"
        )

    run_dir = root / "runs" / run_name
    freeze_manifest = root / "handoff" / "candidates" / run_name / "manifest" / "freeze_manifest.json"
    official_val = docs / f"official_val__{run_name}.json"

    checks = {
        "best_pt": file_status(run_dir / "weights" / "best.pt"),
        "last_pt": file_status(run_dir / "weights" / "last.pt"),
        "args_yaml": file_status(run_dir / "args.yaml"),
        "results_csv": file_status(run_dir / "results.csv"),
        "official_val_json": file_status(official_val),
        "strict_compare_json": file_status(strict_compare_path),
        "runtime_entry_json": file_status(runtime_entry_path),
        "handoff_entry_json": file_status(handoff_entry_path),
        "predict_index_json": file_status(predict_index_path),
        "freeze_manifest_json": file_status(freeze_manifest),
    }

    model_consistent = model_path == (run_dir / "weights" / "best.pt").resolve()
    all_required_exist = all(item["exists"] for item in checks.values())
    payload = {
        "project_root": str(root),
        "current_detector_run": run_name,
        "current_detector_model": str(model_path),
        "model_path_matches_run_best_pt": model_consistent,
        "all_required_assets_exist": all_required_exist,
        "checks": checks,
        "working_baseline_pointer": audit_runtime_working_pointer(root, runtime_entry, run_name),
        "note": "Read-only detector asset audit. This does not train, predict, freeze, or export.",
    }
    if args.include_working_baseline:
        payload["working_baseline"] = audit_working_baseline(root, run_name)

    pointer = payload["working_baseline_pointer"]
    ok = (
        all_required_exist
        and model_consistent
        and pointer["all_pointer_fields_present"]
        and pointer["all_pointer_fields_match_expected"]
        and pointer["all_pointer_paths_exist"]
    )
    if args.include_working_baseline:
        wb = payload["working_baseline"]
        ok = ok and wb["all_required_snapshot_assets_exist"] and wb["manifest_parse_ok"] and wb["hashes_parse_ok"] and wb["stale_records_ok"]

    if args.out_json:
        out_json = Path(args.out_json).resolve()
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
