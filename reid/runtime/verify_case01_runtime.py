from __future__ import annotations

import json
import sys
from pathlib import Path

from track_adapter import TRACKING_MODE
from verify_runtime_common import compare_optional_summary, read_json, verify_identity_keyframes


sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
CASE_DIR = ROOT / "reid" / "runtime" / "cases" / "case01_reentry_real"
RESULT_DIR = ROOT / "reid" / "runtime" / "results" / "case01_reentry_real"
CFG = ROOT / "reid" / "runtime" / "runtime_checkpoint_config.json"
OUT = ROOT / "docs" / "handoff" / "reid_case01_runtime_regression_last.json"


def main() -> int:
    for path in [CASE_DIR / "expected_identity_keyframes.json", RESULT_DIR / "run_summary.json", RESULT_DIR / "target_state.jsonl", CFG]:
        if not path.exists():
            raise FileNotFoundError(f"缺少文件: {path}")

    cfg = read_json(CFG)
    expected_summary = read_json(CASE_DIR / "expected_run_summary.json") if (CASE_DIR / "expected_run_summary.json").exists() else {}
    current_summary = read_json(RESULT_DIR / "run_summary.json")
    summary_checks = compare_optional_summary(expected_summary, current_summary)
    keyframe_checks, target_identity_consistency, keyframe_passed = verify_identity_keyframes(CASE_DIR / "expected_identity_keyframes.json", RESULT_DIR / "target_state.jsonl")
    passed = (all(summary_checks.values()) if summary_checks else True) and keyframe_passed

    payload = {
        "date": "2026-04-23",
        "case_id": "case01_reentry_real",
        "formal_entry": str(ROOT / "reid" / "runtime" / "run_case01_runtime_entry.py"),
        "runtime_model_name": cfg.get("reid_model_name"),
        "runtime_checkpoint_path": cfg.get("reid_checkpoint_path"),
        "tracking_mode": TRACKING_MODE,
        "summary_checks": summary_checks,
        "identity_keyframe_checks": keyframe_checks,
        "target_identity_consistency": target_identity_consistency,
        "passed": passed,
        "current_summary": current_summary,
        "expected_summary": expected_summary,
        "note": "Case01 runtime regression now validates identity keyframes instead of frozen final track ids.",
    }

    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("verify_out =", str(OUT))
    print("verify_passed =", passed)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
