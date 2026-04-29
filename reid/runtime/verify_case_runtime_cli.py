from __future__ import annotations

import argparse
from pathlib import Path

from verify_runtime_common import compare_optional_summary, read_json, verify_identity_keyframes, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--result-dir", required=True)
    args = parser.parse_args()

    case_dir = Path(args.case_dir).resolve()
    result_dir = Path(args.result_dir).resolve()

    expected_summary_path = case_dir / "expected_run_summary.json"
    expected_identity_path = case_dir / "expected_identity_keyframes.json"
    current_summary_path = result_dir / "run_summary.json"
    target_state_path = result_dir / "target_state.jsonl"

    if not current_summary_path.exists():
        raise FileNotFoundError(f"缺少文件: {current_summary_path}")

    exp_summary = read_json(expected_summary_path) if expected_summary_path.exists() else {}
    cur_summary = read_json(current_summary_path)

    summary_checks = compare_optional_summary(exp_summary, cur_summary)
    identity_keyframe_checks, target_identity_consistency, identity_keyframes_passed = verify_identity_keyframes(expected_identity_path, target_state_path)
    passed = all(summary_checks.values()) if summary_checks else True
    passed = passed and identity_keyframes_passed

    payload = {
        "case_dir": str(case_dir),
        "result_dir": str(result_dir),
        "expected_summary_path": str(expected_summary_path) if expected_summary_path.exists() else None,
        "expected_identity_path": str(expected_identity_path) if expected_identity_path.exists() else None,
        "current_summary_path": str(current_summary_path),
        "target_state_path": str(target_state_path) if target_state_path.exists() else None,
        "summary_checks": summary_checks,
        "identity_keyframe_checks": identity_keyframe_checks,
        "target_identity_consistency": target_identity_consistency,
        "passed": passed,
        "expected_summary": exp_summary,
        "current_summary": cur_summary,
    }

    out = result_dir / "runtime_regression.json"
    write_json(out, payload)

    print("verify_out =", out)
    print("passed =", passed)
    print(payload)

    raise SystemExit(0 if passed else 2)


if __name__ == "__main__":
    main()
