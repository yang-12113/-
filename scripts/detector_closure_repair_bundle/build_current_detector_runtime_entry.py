from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(r"D:\orchard_farmer_group1")
DOCS_DIR = PROJECT_ROOT / "docs"
HANDOFF_DIR = PROJECT_ROOT / "handoff"


def read_json_auto(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8-sig")


def main() -> int:
    handoff_entry_path = DOCS_DIR / "detector_handoff_entry.json"
    if not handoff_entry_path.exists():
        raise FileNotFoundError(f"Missing handoff entry: {handoff_entry_path}")

    handoff = read_json_auto(handoff_entry_path)
    current = handoff.get("current_detector_candidate") or {}
    previous = handoff.get("previous_trusted_baseline") or {}
    strict_compare = handoff.get("strict_compare") or {}
    freeze_manifest_path = handoff.get("freeze_manifest_path")

    run_name = current.get("run")
    working_baseline_dir = None
    working_baseline_model = None
    working_baseline_snapshot_manifest = None
    working_baseline_hashes_csv = None
    if run_name:
        wb = HANDOFF_DIR / "working_baselines" / run_name
        working_baseline_dir = str(wb)
        working_baseline_model = str(wb / "best.pt")
        working_baseline_snapshot_manifest = str(wb / "snapshot_manifest.json")
        working_baseline_hashes_csv = str(wb / "snapshot_hashes.csv")

    runtime_entry = {
        "current_detector_run": current.get("run"),
        "current_detector_model": current.get("model"),
        "previous_trusted_baseline_run": previous.get("run"),
        "previous_trusted_baseline_model": previous.get("model"),
        "strict_compare_json": str(DOCS_DIR / "detector_candidate_vs_baseline_strict_compare.json"),
        "handoff_entry_json": str(handoff_entry_path),
        "freeze_manifest_json": freeze_manifest_path,
        "working_baseline_dir": working_baseline_dir,
        "working_baseline_model": working_baseline_model,
        "working_baseline_snapshot_manifest": working_baseline_snapshot_manifest,
        "working_baseline_hashes_csv": working_baseline_hashes_csv,
        "winner_by_map50_95": strict_compare.get("winner_by_map50_95"),
        "ready_for_default_use": bool(handoff.get("all_required_records_ready", False)),
        "note": "Use working_baseline_model for handoff and reproducible snapshots. Use current_detector_model for live local runs only when ready_for_default_use is true.",
    }

    out_json = DOCS_DIR / "current_detector_runtime_entry.json"
    write_text(out_json, json.dumps(runtime_entry, ensure_ascii=False, indent=2))
    print(json.dumps(runtime_entry, ensure_ascii=False, indent=2))
    print(f"RUNTIME_ENTRY_JSON={out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
