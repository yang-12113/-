from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


RUNTIME_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = RUNTIME_DIR.parents[1]
DEFAULT_RUNTIME_CONFIG = RUNTIME_DIR / "runtime_checkpoint_config.json"
DEFAULT_CALIBRATION_CONFIG = RUNTIME_DIR / "reid_runtime_calibration.json"


ROUND2_PROBES = {
    "round2_orchard_video_probe": {
        "video_path": PROJECT_ROOT / "samples" / "orchard_video.mp4",
        "detection_json_path": PROJECT_ROOT / "docs" / "video_detection_json" / "round2_orchard_video.json",
    },
    "round2_car_video_probe": {
        "video_path": PROJECT_ROOT / "raw" / "orchard_videos_from_car" / "root" / "yolo_test" / "output.avi",
        "detection_json_path": PROJECT_ROOT / "docs" / "video_detection_json" / "round2_car_video.json",
    },
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def select_probe_binding(detection_json: Path) -> dict[str, Any]:
    frames = read_json(detection_json)
    best = None
    for frame in frames:
        frame_index = int(frame.get("frame_index", 0))
        for det in frame.get("detections", []):
            if det.get("class_name") != "person" and det.get("class_id") != 0:
                continue
            score = float(det.get("score", 0.0))
            if best is None or score > best["score"]:
                best = {
                    "init_frame_index": frame_index,
                    "selected_bbox_xyxy": list(det["bbox_xyxy"]),
                    "score": score,
                }
    if best is None:
        raise RuntimeError(f"No person detection found for probe binding: {detection_json}")
    return best


def prepare_round2_case(case_root: Path, case_id: str, video_path: Path, detection_json: Path) -> Path:
    case_dir = case_root / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    binding = select_probe_binding(detection_json)
    write_json(
        case_dir / "case_meta.json",
        {
            "case_id": case_id,
            "video_path": str(video_path.resolve()),
            "detection_json_path": str(detection_json.resolve()),
            "not_ground_truth": True,
            "probe_note": "Auto-selected highest-confidence person box. This is a cross-video smoke target, not human identity ground truth.",
        },
    )
    write_json(
        case_dir / "target_binding_init.json",
        {
            "init_frame_index": int(binding["init_frame_index"]),
            "selected_bbox_xyxy": list(binding["selected_bbox_xyxy"]),
            "not_ground_truth": True,
            "selection_score": float(binding["score"]),
        },
    )
    return case_dir


def run_command(cmd: list[str], cwd: Path) -> dict[str, Any]:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=300)
    return {
        "cmd": cmd,
        "returncode": int(proc.returncode),
        "stdout_tail": proc.stdout[-4000:],
        "stderr_tail": proc.stderr[-4000:],
    }


def build_case_matrix(out_root: Path, only: set[str] | None, skip_case01: bool) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    if not skip_case01:
        cases.append(
            {
                "case_id": "case01_reentry_real",
                "case_dir": RUNTIME_DIR / "cases" / "case01_reentry_real",
                "result_dir": out_root / "case01_reentry_real",
                "not_ground_truth": False,
            }
        )
    generated_case_root = out_root / "_cases"
    for case_id, paths in ROUND2_PROBES.items():
        case_dir = prepare_round2_case(
            generated_case_root,
            case_id,
            Path(paths["video_path"]),
            Path(paths["detection_json_path"]),
        )
        cases.append(
            {
                "case_id": case_id,
                "case_dir": case_dir,
                "result_dir": out_root / case_id,
                "not_ground_truth": True,
            }
        )
    if only:
        cases = [case for case in cases if str(case["case_id"]) in only]
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description="Run cross-case ReID identity probe without claiming round2 identity ground truth.")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--runtime-config", default=str(DEFAULT_RUNTIME_CONFIG))
    parser.add_argument("--calibration-config", default=str(DEFAULT_CALIBRATION_CONFIG))
    parser.add_argument("--allow-cross-case-calibration", action="store_true")
    parser.add_argument("--skip-case01", action="store_true")
    parser.add_argument("--only", action="append", default=[], help="Limit to one or more case ids.")
    args = parser.parse_args()

    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    runtime_config = Path(args.runtime_config).resolve()
    calibration_config = Path(args.calibration_config).resolve()
    only = set(args.only) if args.only else None

    cases = build_case_matrix(out_root, only, bool(args.skip_case01))
    results = []
    for case in cases:
        result_dir = Path(case["result_dir"]).resolve()
        result_dir.mkdir(parents=True, exist_ok=True)
        run_cmd = [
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
        ]
        if args.allow_cross_case_calibration:
            run_cmd.append("--allow-cross-case-calibration")
        stages = {"runtime": run_command(run_cmd, PROJECT_ROOT)}

        export_cmd = [
            sys.executable,
            str(RUNTIME_DIR / "export_case_latest_target_state_cli.py"),
            "--result-dir",
            str(result_dir),
            "--runtime-config",
            str(runtime_config),
        ]
        stages["export_latest"] = run_command(export_cmd, PROJECT_ROOT)

        artifact_cmd = [
            sys.executable,
            str(RUNTIME_DIR / "check_case_result_artifacts.py"),
            "--result-dir",
            str(result_dir),
            "--out-json",
            str(result_dir / "artifact_check.json"),
        ]
        stages["artifact_check"] = run_command(artifact_cmd, PROJECT_ROOT)

        audit_cmd = [
            sys.executable,
            str(RUNTIME_DIR / "audit_runtime_generalization.py"),
            "--result-dir",
            str(result_dir),
            "--out-json",
            str(result_dir / "runtime_generalization_audit.json"),
        ]
        stages["runtime_audit"] = run_command(audit_cmd, PROJECT_ROOT)

        verify_path = Path(case["case_dir"]) / "expected_identity_keyframes.json"
        if verify_path.exists():
            verify_cmd = [
                sys.executable,
                str(RUNTIME_DIR / "verify_case_runtime_cli.py"),
                "--case-dir",
                str(Path(case["case_dir"]).resolve()),
                "--result-dir",
                str(result_dir),
            ]
            stages["case_regression"] = run_command(verify_cmd, PROJECT_ROOT)

        results.append(
            {
                "case_id": case["case_id"],
                "case_dir": str(Path(case["case_dir"]).resolve()),
                "result_dir": str(result_dir),
                "not_ground_truth": bool(case["not_ground_truth"]),
                "ok": all(stage["returncode"] == 0 for stage in stages.values()),
                "stages": stages,
            }
        )

    payload = {
        "ok": all(row["ok"] for row in results),
        "out_root": str(out_root),
        "runtime_config": str(runtime_config),
        "calibration_config": str(calibration_config),
        "allow_cross_case_calibration": bool(args.allow_cross_case_calibration),
        "results": results,
        "interpretation": "Round2 probes are runtime stability smoke tests only; auto-selected targets are not identity ground truth.",
    }
    write_json(out_root / "crosscase_identity_probe_summary.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
