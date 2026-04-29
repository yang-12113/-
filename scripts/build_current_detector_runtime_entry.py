from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(r"D:\orchard_farmer_group1")
DOCS_DIR = PROJECT_ROOT / "docs"
WORKING_BASELINES_DIR = PROJECT_ROOT / "handoff" / "working_baselines"

handoff_entry_path = DOCS_DIR / "detector_handoff_entry.json"


def read_json_auto(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


if not handoff_entry_path.exists():
    raise FileNotFoundError(f"缺少 handoff 入口文件: {handoff_entry_path}")

handoff = read_json_auto(handoff_entry_path)

current = handoff.get("current_detector_candidate") or {}
previous = handoff.get("previous_trusted_baseline") or {}
strict_compare = handoff.get("strict_compare") or {}
freeze_manifest_path = handoff.get("freeze_manifest_path")

current_run = current.get("run")
working_baseline_dir = (WORKING_BASELINES_DIR / current_run).resolve() if current_run else None

runtime_entry = {
    "current_detector_run": current_run,
    "current_detector_model": current.get("model"),
    "previous_trusted_baseline_run": previous.get("run"),
    "previous_trusted_baseline_model": previous.get("model"),
    "strict_compare_json": str((DOCS_DIR / "detector_candidate_vs_baseline_strict_compare.json").resolve()),
    "handoff_entry_json": str(handoff_entry_path.resolve()),
    "freeze_manifest_json": freeze_manifest_path,
    "working_baseline_dir": str(working_baseline_dir) if working_baseline_dir else None,
    "working_baseline_model": str((working_baseline_dir / "best.pt").resolve()) if working_baseline_dir else None,
    "working_baseline_snapshot_manifest": str((working_baseline_dir / "snapshot_manifest.json").resolve()) if working_baseline_dir else None,
    "working_baseline_hashes_csv": str((working_baseline_dir / "snapshot_hashes.csv").resolve()) if working_baseline_dir else None,
    "winner_by_map50_95": strict_compare.get("winner_by_map50_95"),
    "ready_for_default_use": bool(handoff.get("all_required_records_ready", False)),
    "note": "Use working_baseline_model for handoff/repro snapshots. Use current_detector_model for live local runs only when ready_for_default_use is true."
}

out_json = DOCS_DIR / "current_detector_runtime_entry.json"
out_json.write_text(json.dumps(runtime_entry, ensure_ascii=False, indent=2), encoding="utf-8")

print(json.dumps(runtime_entry, ensure_ascii=False, indent=2))
print(f"RUNTIME_ENTRY_JSON={out_json}")
