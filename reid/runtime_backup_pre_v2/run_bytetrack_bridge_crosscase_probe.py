from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any


RUNTIME_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = RUNTIME_DIR.parents[1]
DEFAULT_BYTETRACK_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
DEFAULT_REID_PYTHON = PROJECT_ROOT / ".venv_reid" / "Scripts" / "python.exe"
DEFAULT_RUNTIME_CONFIG = RUNTIME_DIR / "runtime_checkpoint_config.json"
DEFAULT_CALIBRATION_CONFIG = RUNTIME_DIR / "reid_runtime_calibration.json"


CASE_MATRIX = {
    "mp4_detector_test_case": {
        "case_dir": RUNTIME_DIR / "cases" / "mp4_detector_test_case",
        "video_path": None,  # must be provided via --video-path argument
        "detection_json_path": PROJECT_ROOT / "docs" / "delivery" / "mp4_detector_test.json",
        "not_ground_truth": False,
    },
    "round2_orchard_video_probe": {
        "video_path": PROJECT_ROOT / "samples" / "orchard_video.mp4",
        "detection_json_path": PROJECT_ROOT / "docs" / "video_detection_json" / "round2_orchard_video.json",
        "not_ground_truth": True,
    },
    "round2_car_video_probe": {
        "video_path": PROJECT_ROOT / "raw" / "orchard_videos_from_car" / "root" / "yolo_test" / "output.avi",
        "detection_json_path": PROJECT_ROOT / "docs" / "video_detection_json" / "round2_car_video.json",
        "not_ground_truth": True,
    },
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def select_probe_binding(detection_json: Path) -> dict[str, Any]:
    frames = read_json(detection_json)
    best: dict[str, Any] | None = None
    for frame in frames:
        frame_index = int(frame.get("frame_index", 0))
        for det in frame.get("detections", []) or []:
            if det.get("class_name") != "person" and det.get("class_id") != 0:
                continue
            bbox = det.get("bbox_xyxy")
            if not (isinstance(bbox, list) and len(bbox) == 4):
                continue
            score = float(det.get("score", 0.0))
            if best is None or score > float(best["score"]):
                best = {
                    "init_frame_index": int(frame_index),
                    "selected_bbox_xyxy": [float(v) for v in bbox],
                    "score": score,
                }
    if best is None:
        raise RuntimeError(f"No person detection found for probe binding: {detection_json}")
    return best


def prepare_probe_case(case_root: Path, case_id: str, video_path: Path, detection_json: Path) -> Path:
    case_dir = case_root / case_id
    binding = select_probe_binding(detection_json)
    write_json(
        case_dir / "case_meta.json",
        {
            "case_id": case_id,
            "video_path": str(video_path.resolve()),
            "detection_json_path": str(detection_json.resolve()),
            "not_ground_truth": True,
            "probe_note": "Auto-selected highest-confidence person. This validates runtime stability, not identity correctness.",
        },
    )
    write_json(
        case_dir / "target_binding_init.json",
        {
            "init_frame_index": int(binding["init_frame_index"]),
            "selected_bbox_xyxy": list(binding["selected_bbox_xyxy"]),
            "selection_score": float(binding["score"]),
            "not_ground_truth": True,
        },
    )
    return case_dir


def run_command(cmd: list[str], cwd: Path) -> dict[str, Any]:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=300)
    return {
        "cmd": cmd,
        "returncode": int(proc.returncode),
        "stdout_tail": proc.stdout[-5000:],
        "stderr_tail": proc.stderr[-5000:],
    }


def summarize_result(result_dir: Path) -> dict[str, Any]:
    summary_path = result_dir / "run_summary.json"
    audit_path = result_dir / "runtime_generalization_audit.json"
    artifact_path = result_dir / "artifact_check.json"
    payload: dict[str, Any] = {
        "result_dir": str(result_dir),
        "run_summary_exists": summary_path.exists(),
        "artifact_check_exists": artifact_path.exists(),
        "runtime_audit_exists": audit_path.exists(),
    }
    if summary_path.exists():
        summary = read_json(summary_path)
        payload["counts"] = {
            "tracker_mode": summary.get("tracker_mode"),
            "num_frames": summary.get("num_frames"),
            "num_tracks_records": summary.get("num_tracks_records"),
            "num_visible_frames": summary.get("num_visible_frames"),
            "num_uncertain_frames": summary.get("num_uncertain_frames"),
            "num_lost_frames": summary.get("num_lost_frames"),
            "num_prediction_frames": summary.get("num_prediction_frames"),
            "num_target_candidate_suspicious": summary.get("num_target_candidate_suspicious"),
            "num_generic_quality_suspicious": summary.get("num_generic_quality_suspicious"),
        }
        payload["target_identity_id"] = summary.get("target_identity_id")
        payload["tracks_jsonl_path"] = summary.get("tracks_jsonl_path")
    if audit_path.exists():
        audit = read_json(audit_path)
        payload["audit_ok"] = audit.get("ok")
        payload["strict_failures"] = audit.get("strict_failures")
        payload["target_check"] = audit.get("target_check")
        payload["event_quality_stats"] = audit.get("event_quality_stats")
    return payload


def build_cases(out_root: Path, only: set[str] | None) -> list[dict[str, Any]]:
    generated_root = out_root / "_cases"
    cases: list[dict[str, Any]] = []
    for case_id, item in CASE_MATRIX.items():
        if only and case_id not in only:
            continue
        video_path = Path(item["video_path"]).resolve()
        detection_json = Path(item["detection_json_path"]).resolve()
        if bool(item["not_ground_truth"]):
            case_dir = prepare_probe_case(generated_root, case_id, video_path, detection_json)
        else:
            case_dir = Path(item["case_dir"]).resolve()
        cases.append(
            {
                "case_id": case_id,
                "case_dir": case_dir,
                "video_path": video_path,
                "detection_json_path": detection_json,
                "not_ground_truth": bool(item["not_ground_truth"]),
                "result_dir": out_root / case_id,
                "tracks_dir": out_root / "_tracks" / case_id,
            }
        )
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ByteTrack tracks -> formal ReID runtime cross-case probe.")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--bytetrack-python", default=str(DEFAULT_BYTETRACK_PYTHON))
    parser.add_argument("--reid-python", default=str(DEFAULT_REID_PYTHON))
    parser.add_argument("--runtime-config", default=str(DEFAULT_RUNTIME_CONFIG))
    parser.add_argument("--calibration-config", default=str(DEFAULT_CALIBRATION_CONFIG))
    parser.add_argument("--allow-cross-case-calibration", action="store_true")
    parser.add_argument("--only", action="append", default=[], help="Limit to one or more case ids.")
    parser.add_argument("--skip-render", action="store_true", help="Skip rendering per-case videos.")
    args = parser.parse_args()

    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    bytetrack_python = Path(args.bytetrack_python).resolve()
    reid_python = Path(args.reid_python).resolve()
    runtime_config = Path(args.runtime_config).resolve()
    calibration_config = Path(args.calibration_config).resolve()
    only = set(args.only) if args.only else None

    results = []
    for case in build_cases(out_root, only):
        case_id = str(case["case_id"])
        result_dir = Path(case["result_dir"]).resolve()
        tracks_dir = Path(case["tracks_dir"]).resolve()
        tracks_jsonl = tracks_dir / "tracks_bytetrack.jsonl"
        tracks_metadata = tracks_dir / "tracks_bytetrack_metadata.json"
        result_dir.mkdir(parents=True, exist_ok=True)
        tracks_dir.mkdir(parents=True, exist_ok=True)

        stages: dict[str, Any] = {}
        stages["export_bytetrack_tracks"] = run_command(
            [
                str(bytetrack_python),
                str(RUNTIME_DIR / "export_bytetrack_tracks_jsonl.py"),
                "--detection-json",
                str(case["detection_json_path"]),
                "--video-path",
                str(case["video_path"]),
                "--out-jsonl",
                str(tracks_jsonl),
                "--out-metadata-json",
                str(tracks_metadata),
            ],
            PROJECT_ROOT,
        )
        if stages["export_bytetrack_tracks"]["returncode"] == 0:
            runtime_cmd = [
                str(reid_python),
                str(RUNTIME_DIR / "run_case_runtime_cli.py"),
                "--case-dir",
                str(Path(case["case_dir"]).resolve()),
                "--result-dir",
                str(result_dir),
                "--detector-json",
                str(case["detection_json_path"]),
                "--video-path",
                str(case["video_path"]),
                "--runtime-config",
                str(runtime_config),
                "--calibration-config",
                str(calibration_config),
                "--tracks-jsonl",
                str(tracks_jsonl),
                "--disable-detection-sanitizer",
            ]
            if args.allow_cross_case_calibration:
                runtime_cmd.append("--allow-cross-case-calibration")
            stages["runtime"] = run_command(runtime_cmd, PROJECT_ROOT)

        if stages.get("runtime", {}).get("returncode") == 0:
            stages["export_latest"] = run_command(
                [
                    str(reid_python),
                    str(RUNTIME_DIR / "export_case_latest_target_state_cli.py"),
                    "--result-dir",
                    str(result_dir),
                    "--runtime-config",
                    str(runtime_config),
                ],
                PROJECT_ROOT,
            )
            stages["artifact_check"] = run_command(
                [
                    str(reid_python),
                    str(RUNTIME_DIR / "check_case_result_artifacts.py"),
                    "--result-dir",
                    str(result_dir),
                    "--out-json",
                    str(result_dir / "artifact_check.json"),
                ],
                PROJECT_ROOT,
            )
            audit_cmd = [
                str(reid_python),
                str(RUNTIME_DIR / "audit_runtime_generalization.py"),
                "--result-dir",
                str(result_dir),
                "--out-json",
                str(result_dir / "runtime_generalization_audit.json"),
            ]
            if not bool(case["not_ground_truth"]):
                audit_cmd.append("--strict")
            stages["runtime_audit"] = run_command(audit_cmd, PROJECT_ROOT)
            if not args.skip_render:
                stages["render"] = run_command(
                    [
                        str(reid_python),
                        str(RUNTIME_DIR / "render_case_result_video.py"),
                        "--case-dir",
                        str(Path(case["case_dir"]).resolve()),
                        "--result-dir",
                        str(result_dir),
                        "--video-path",
                        str(case["video_path"]),
                        "--out-video",
                        str(result_dir / f"{case_id}_bytetrack_bridge.mp4"),
                        "--out-summary-json",
                        str(result_dir / f"{case_id}_render_summary.json"),
                        "--draw-all-tracks",
                        "--draw-prediction-box",
                    ],
                    PROJECT_ROOT,
                )

        row = {
            "case_id": case_id,
            "case_dir": str(Path(case["case_dir"]).resolve()),
            "video_path": str(case["video_path"]),
            "detection_json_path": str(case["detection_json_path"]),
            "not_ground_truth": bool(case["not_ground_truth"]),
            "tracks_jsonl": str(tracks_jsonl),
            "tracks_metadata": str(tracks_metadata),
            "result_dir": str(result_dir),
            "ok": all(stage["returncode"] == 0 for stage in stages.values()) if stages else False,
            "stages": stages,
            "result_summary": summarize_result(result_dir),
        }
        results.append(row)

    payload = {
        "ok": all(row["ok"] for row in results),
        "out_root": str(out_root),
        "bytetrack_python": str(bytetrack_python),
        "reid_python": str(reid_python),
        "runtime_config": str(runtime_config),
        "calibration_config": str(calibration_config),
        "allow_cross_case_calibration": bool(args.allow_cross_case_calibration),
        "results": results,
        "interpretation": "Round2 cases are smoke probes with auto-selected targets, not identity correctness ground truth.",
    }
    write_json(out_root / "bytetrack_bridge_crosscase_summary.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
