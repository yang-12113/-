from __future__ import annotations

import argparse
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

from run_crosscase_identity_probe import PROJECT_ROOT, ROUND2_PROBES, prepare_round2_case


RUNTIME_DIR = Path(__file__).resolve().parent
DEFAULT_RUNTIME_CONFIG = RUNTIME_DIR / "runtime_checkpoint_config.json"
DEFAULT_CALIBRATION_CONFIG = RUNTIME_DIR / "reid_runtime_calibration.json"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def calibration_variant(base_payload: dict[str, Any], name: str, edits: dict[str, float]) -> dict[str, Any]:
    payload = deepcopy(base_payload)
    payload["profile_name"] = f"{base_payload.get('profile_name', 'calibration')}_{name}"
    payload["robustness_variant"] = name
    payload["robustness_edits"] = edits
    recommended = dict(payload.get("recommended", {}))
    for key, delta in edits.items():
        if key in recommended:
            recommended[key] = clamp(float(recommended[key]) + float(delta))
    payload["recommended"] = recommended
    return payload


def build_variants(base_payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"name": "baseline", "payload": calibration_variant(base_payload, "baseline", {}), "sanitizer_score_gap": 0.18},
        {
            "name": "hold_minus_003",
            "payload": calibration_variant(base_payload, "hold_minus_003", {"hold_thresh": -0.03}),
            "sanitizer_score_gap": 0.18,
        },
        {
            "name": "hold_plus_003",
            "payload": calibration_variant(base_payload, "hold_plus_003", {"hold_thresh": 0.03}),
            "sanitizer_score_gap": 0.18,
        },
        {
            "name": "rebind_minus_004",
            "payload": calibration_variant(
                base_payload,
                "rebind_minus_004",
                {"rebind_confirm_thresh": -0.04, "recent_rebind_confirm_thresh": -0.04},
            ),
            "sanitizer_score_gap": 0.18,
        },
        {
            "name": "rebind_plus_004",
            "payload": calibration_variant(
                base_payload,
                "rebind_plus_004",
                {"rebind_confirm_thresh": 0.04, "recent_rebind_confirm_thresh": 0.04},
            ),
            "sanitizer_score_gap": 0.18,
        },
        {
            "name": "sanitizer_score_gap_minus_003",
            "payload": calibration_variant(base_payload, "sanitizer_score_gap_minus_003", {}),
            "sanitizer_score_gap": 0.15,
        },
        {
            "name": "sanitizer_score_gap_plus_003",
            "payload": calibration_variant(base_payload, "sanitizer_score_gap_plus_003", {}),
            "sanitizer_score_gap": 0.21,
        },
    ]


def run_command(cmd: list[str]) -> dict[str, Any]:
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=300)
    return {
        "cmd": cmd,
        "returncode": int(proc.returncode),
        "stdout_tail": proc.stdout[-2500:],
        "stderr_tail": proc.stderr[-2500:],
    }


def build_cases(out_root: Path, include_round2: bool) -> list[dict[str, Any]]:
    cases = [
        {
            "case_id": "case01_reentry_real",
            "case_dir": RUNTIME_DIR / "cases" / "case01_reentry_real",
            "not_ground_truth": False,
        }
    ]
    if include_round2:
        generated_root = out_root / "_cases"
        for case_id, paths in ROUND2_PROBES.items():
            case_dir = prepare_round2_case(
                generated_root,
                case_id,
                Path(paths["video_path"]),
                Path(paths["detection_json_path"]),
            )
            cases.append({"case_id": case_id, "case_dir": case_dir, "not_ground_truth": True})
    return cases


def run_variant_case(
    *,
    variant_name: str,
    case: dict[str, Any],
    result_dir: Path,
    runtime_config: Path,
    calibration_config: Path,
    sanitizer_score_gap: float,
    allow_cross_case_calibration: bool,
) -> dict[str, Any]:
    result_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(RUNTIME_DIR / "run_case_offline.py"),
        "--project-root",
        str(PROJECT_ROOT),
        "--case-dir",
        str(Path(case["case_dir"]).resolve()),
        "--result-dir",
        str(result_dir),
        "--runtime-config",
        str(runtime_config),
        "--calibration-config",
        str(calibration_config),
        "--sanitizer-score-gap-thresh",
        str(float(sanitizer_score_gap)),
    ]
    if allow_cross_case_calibration:
        cmd.append("--allow-cross-case-calibration")
    stages = {"runtime": run_command(cmd)}
    stages["export_latest"] = run_command(
        [
            sys.executable,
            str(RUNTIME_DIR / "export_case_latest_target_state_cli.py"),
            "--result-dir",
            str(result_dir),
            "--runtime-config",
            str(runtime_config),
        ]
    )
    stages["artifact_check"] = run_command(
        [
            sys.executable,
            str(RUNTIME_DIR / "check_case_result_artifacts.py"),
            "--result-dir",
            str(result_dir),
            "--out-json",
            str(result_dir / "artifact_check.json"),
        ]
    )
    stages["runtime_audit"] = run_command(
        [
            sys.executable,
            str(RUNTIME_DIR / "audit_runtime_generalization.py"),
            "--result-dir",
            str(result_dir),
            "--out-json",
            str(result_dir / "runtime_generalization_audit.json"),
        ]
    )
    audit_payload = None
    audit_path = result_dir / "runtime_generalization_audit.json"
    if audit_path.exists():
        audit_payload = read_json(audit_path)
    return {
        "variant": variant_name,
        "case_id": case["case_id"],
        "not_ground_truth": bool(case["not_ground_truth"]),
        "result_dir": str(result_dir),
        "ok": all(stage["returncode"] == 0 for stage in stages.values()),
        "audit_summary": {
            "ok": audit_payload.get("ok") if isinstance(audit_payload, dict) else None,
            "generic_suspicious_ratio": (
                audit_payload.get("event_quality_stats", {}).get("generic_track_merged_suspicious_ratio")
                if isinstance(audit_payload, dict)
                else None
            ),
            "target_refined_events": (
                audit_payload.get("event_quality_stats", {}).get("target_bbox_refined_events")
                if isinstance(audit_payload, dict)
                else None
            ),
        },
        "stages": stages,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local threshold perturbation audit without tuning for the best profile.")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--runtime-config", default=str(DEFAULT_RUNTIME_CONFIG))
    parser.add_argument("--calibration-config", default=str(DEFAULT_CALIBRATION_CONFIG))
    parser.add_argument("--include-round2-probes", action="store_true")
    parser.add_argument("--allow-cross-case-calibration", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    runtime_config = Path(args.runtime_config).resolve()
    base_calibration_config = Path(args.calibration_config).resolve()
    base_payload = read_json(base_calibration_config)
    variants = build_variants(base_payload)
    cases = build_cases(out_root, bool(args.include_round2_probes))

    results = []
    for variant in variants:
        variant_dir = out_root / variant["name"]
        variant_calibration = variant_dir / "calibration.json"
        write_json(variant_calibration, variant["payload"])
        for case in cases:
            result_dir = variant_dir / str(case["case_id"])
            results.append(
                run_variant_case(
                    variant_name=variant["name"],
                    case=case,
                    result_dir=result_dir,
                    runtime_config=runtime_config,
                    calibration_config=variant_calibration,
                    sanitizer_score_gap=float(variant["sanitizer_score_gap"]),
                    allow_cross_case_calibration=bool(args.allow_cross_case_calibration),
                )
            )

    by_variant = {}
    for row in results:
        by_variant.setdefault(row["variant"], []).append(row)
    payload = {
        "ok": all(row["ok"] for row in results),
        "out_root": str(out_root),
        "runtime_config": str(runtime_config),
        "base_calibration_config": str(base_calibration_config),
        "include_round2_probes": bool(args.include_round2_probes),
        "allow_cross_case_calibration": bool(args.allow_cross_case_calibration),
        "variant_count": len(variants),
        "case_count": len(cases),
        "results": results,
        "by_variant_ok": {name: all(row["ok"] for row in rows) for name, rows in by_variant.items()},
        "interpretation": "This audit perturbs nearby thresholds to detect brittleness. It must not be used to pick a best threshold by search.",
    }
    write_json(out_root / "threshold_robustness_summary.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
