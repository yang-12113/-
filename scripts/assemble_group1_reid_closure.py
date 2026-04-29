from __future__ import annotations
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"D:\orchard_farmer_group1")
HANDOFF = ROOT / "docs" / "handoff"

FILES = {
    "formal_entry": ROOT / "reid" / "runtime" / "run_case01_runtime_entry.py",
    "runtime_entry_lock_md": HANDOFF / "reid_runtime_entry_lock_2026-04-22.md",
    "default_verify_json": HANDOFF / "reid_case01_default_runtime_verify_2026-04-22.json",
    "default_verify_md": HANDOFF / "reid_case01_default_runtime_verify_2026-04-22.md",
    "runtime_regression_last_json": HANDOFF / "reid_case01_runtime_regression_last.json",
    "latest_target_state_json": ROOT / "reid" / "runtime" / "results" / "case01_reentry_real" / "latest_target_state.json",
    "variant_suite_json": HANDOFF / "reid_case01_variant_suite_repro_2026-04-22.json",
    "variant_suite_md": HANDOFF / "reid_case01_variant_suite_repro_2026-04-22.md",
    "round2_evidence_lock_json": HANDOFF / "reid_round2_evidence_lock_2026-04-22.json",
    "round2_evidence_lock_md": HANDOFF / "reid_round2_evidence_lock_2026-04-22.md",
    "round2_crop_registry_csv": HANDOFF / "reid_round2_crop_registry_2026-04-22.csv",
    "round2_minireg_manifest_csv": HANDOFF / "reid_round2_minireg_manifest_2026-04-22.csv",
    "round2_minireg_pack_json": HANDOFF / "reid_round2_minireg_pack_2026-04-22.json",
    "round2_minireg_pack_md": HANDOFF / "reid_round2_minireg_pack_2026-04-22.md",
}

OUT_JSON = HANDOFF / "reid_group1_closure_status_2026-04-22.json"
OUT_MD = HANDOFF / "reid_group1_closure_status_2026-04-22.md"
OUT_CSV = HANDOFF / "reid_group1_closure_manifest_2026-04-22.csv"

def read_text(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except Exception:
            pass
    return path.read_text(encoding="utf-8", errors="ignore")

def read_json(path: Path):
    return json.loads(read_text(path))

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def csv_row_count(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)
    return max(0, len(rows) - 1)

def main() -> int:
    manifest_rows = []
    missing = []

    for name, path in FILES.items():
        exists = path.exists()
        if not exists:
            missing.append(str(path))
            manifest_rows.append({
                "name": name,
                "path": str(path),
                "exists": False,
                "sha256": "",
                "size_bytes": "",
            })
            continue

        st = path.stat()
        manifest_rows.append({
            "name": name,
            "path": str(path),
            "exists": True,
            "sha256": sha256_file(path),
            "size_bytes": st.st_size,
        })

    default_verify = read_json(FILES["default_verify_json"]) if FILES["default_verify_json"].exists() else {}
    regression_last = read_json(FILES["runtime_regression_last_json"]) if FILES["runtime_regression_last_json"].exists() else {}
    latest_target = read_json(FILES["latest_target_state_json"]) if FILES["latest_target_state_json"].exists() else {}
    variant_suite = read_json(FILES["variant_suite_json"]) if FILES["variant_suite_json"].exists() else {}
    round2_lock = read_json(FILES["round2_evidence_lock_json"]) if FILES["round2_evidence_lock_json"].exists() else {}
    minireg = read_json(FILES["round2_minireg_pack_json"]) if FILES["round2_minireg_pack_json"].exists() else {}

    checks = {
        "all_required_files_exist": len(missing) == 0,
        "default_verify_decision_ok": default_verify.get("decision") == "current_default_runtime_is_consistent_with_or_better_than_old_marswarmup",
        "runtime_regression_passed": bool(regression_last.get("passed", False)),
        "latest_target_state_export_exists": FILES["latest_target_state_json"].exists(),
        "latest_target_state_locked": (latest_target.get("latest_target_state", {}) or {}).get("target_locked") is True,
        "variant_suite_succeeded": variant_suite.get("failed") is False,
        "round2_evidence_locked": round2_lock.get("round2_crop_registry_rows") == 170,
        "round2_minireg_ready": (minireg.get("summary", {}) or {}).get("manifest_rows") == 29,
    }

    passed = all(bool(v) for v in checks.values())

    payload = {
        "date": "2026-04-22",
        "stage_label": "group1_reid_locked_offline_case01_plus_variant_suite_plus_round2_minireg",
        "current_mainline": {
            "formal_entry": r"D:\orchard_farmer_group1\reid\runtime\run_case01_runtime_entry.py",
            "runtime_model_name": default_verify.get("runtime_model_name"),
            "runtime_checkpoint_path": default_verify.get("runtime_checkpoint_path"),
            "tracking_mode": default_verify.get("tracking_mode"),
            "case_id": "case01_reentry_real",
        },
        "checks": checks,
        "passed": passed,
        "missing_files": missing,
        "key_metrics": {
            "default_case01_visible": (default_verify.get("current_case01_summary", {}) or {}).get("num_visible_frames"),
            "default_case01_lost": (default_verify.get("current_case01_summary", {}) or {}).get("num_lost_frames"),
            "default_case01_final_visibility_state": ((default_verify.get("current_case01_summary", {}) or {}).get("final_state", {}) or {}).get("visibility_state"),
            "variant_suite_count": len(variant_suite.get("variants", []) or []),
            "round2_registry_rows": round2_lock.get("round2_crop_registry_rows"),
            "round2_minireg_rows": (minireg.get("summary", {}) or {}).get("manifest_rows"),
        },
        "boundaries": [
            "Current runtime is fixed-case case01 entry, not generic multi-case CLI.",
            "Current tracking remains naive_iou, not ByteTrack landed.",
            "Round2 assets are locked as evidence and minireg pack only; generator scripts are not confirmed.",
            "This closure does not imply online bridge output or vehicle-side integration is finished.",
        ],
        "note": "This file is the closure status for current Group1 ReID offline mainline only."
    }

    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = []
    md.append("# 第一组 ReID 收口状态（2026-04-22）")
    md.append("")
    md.append("## 当前主线")
    md.append(f"- formal entry: {payload['current_mainline']['formal_entry']}")
    md.append(f"- runtime model: {payload['current_mainline']['runtime_model_name']}")
    md.append(f"- runtime checkpoint: {payload['current_mainline']['runtime_checkpoint_path']}")
    md.append(f"- tracking: {payload['current_mainline']['tracking_mode']}")
    md.append(f"- case: {payload['current_mainline']['case_id']}")
    md.append("")
    md.append("## 核验结果")
    for k, v in checks.items():
        md.append(f"- {k}: {str(v).lower()}")
    md.append(f"- passed: {str(passed).lower()}")
    md.append("")
    md.append("## 关键指标")
    km = payload["key_metrics"]
    md.append(f"- default_case01_visible: {km['default_case01_visible']}")
    md.append(f"- default_case01_lost: {km['default_case01_lost']}")
    md.append(f"- default_case01_final_visibility_state: {km['default_case01_final_visibility_state']}")
    md.append(f"- variant_suite_count: {km['variant_suite_count']}")
    md.append(f"- round2_registry_rows: {km['round2_registry_rows']}")
    md.append(f"- round2_minireg_rows: {km['round2_minireg_rows']}")
    md.append("")
    md.append("## 边界")
    for line in payload["boundaries"]:
        md.append(f"- {line}")

    OUT_MD.write_text("\n".join(md), encoding="utf-8")

    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "path", "exists", "sha256", "size_bytes"])
        writer.writeheader()
        for r in manifest_rows:
            writer.writerow(r)

    print("closure_json =", str(OUT_JSON))
    print("closure_md =", str(OUT_MD))
    print("closure_manifest_csv =", str(OUT_CSV))
    print()
    print("== closure json ==")
    print(OUT_JSON.read_text(encoding="utf-8"))
    print()
    print("== closure md ==")
    print(OUT_MD.read_text(encoding="utf-8"))
    return 0 if passed else 2

if __name__ == "__main__":
    raise SystemExit(main())