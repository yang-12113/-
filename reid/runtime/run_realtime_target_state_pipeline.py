from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DIR = Path(__file__).resolve().parent
DOCS_RUNTIME_DIR = PROJECT_ROOT / "docs" / "prebridge_runtime_runs"
DEFAULT_MODEL = PROJECT_ROOT / "runs" / "orchard_person_v7_clean_dedup_industrial_ft35_8963" / "weights" / "best.pt"
DEFAULT_RUNTIME_CONFIG = RUNTIME_DIR / "runtime_checkpoint_config.json"
DEFAULT_DETECTOR_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
DEFAULT_REID_PYTHON = PROJECT_ROOT / ".venv_reid" / "Scripts" / "python.exe"


def _run(cmd: list[str], *, cwd: Path, log_path: Path) -> dict:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now()
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=300)
    finished = datetime.now()
    log_payload = {
        "cmd": cmd,
        "cwd": str(cwd),
        "started_at_local": started.isoformat(sep=" ", timespec="seconds"),
        "finished_at_local": finished.isoformat(sep=" ", timespec="seconds"),
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }
    log_path.write_text(json.dumps(log_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with code {proc.returncode}; log={log_path}")
    return log_payload


def _resolve(path_like: str | None) -> Path | None:
    return Path(path_like).resolve() if path_like else None


# ---------------------------------------------------------------------------
# Sub-functions extracted from main()
# ---------------------------------------------------------------------------


def _resolve_pipeline_paths(args: argparse.Namespace) -> dict:
    """Validate source mode, resolve all paths, and build derived path constants."""
    if args.source != "video":
        raise SystemExit(
            "Only --source video is enabled in this no-control pre-bridge runner. "
            "For camera/RTSP, first record a bounded video clip or implement a reviewed live-source recorder."
        )
    tracker_type = "botsort" if args.tracker == "botsort_ab" else "bytetrack"

    video_path = Path(args.video_path).resolve()
    case_dir = Path(args.case_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    model_path = Path(args.model).resolve()
    runtime_config = Path(args.runtime_config).resolve()
    detector_python = Path(args.detector_python).resolve()
    reid_python = Path(args.reid_python).resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Missing video: {video_path}")
    for label, path in {
        "case_dir": case_dir,
        "model": model_path,
        "runtime_config": runtime_config,
        "detector_python": detector_python,
        "reid_python": reid_python,
    }.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing {label}: {path}")

    run_name = out_dir.name
    docs_run_dir = DOCS_RUNTIME_DIR / run_name
    result_dir = out_dir / "runtime_result"
    logs_dir = out_dir / "logs"
    tracks_jsonl = out_dir / f"tracks_{tracker_type}.jsonl"
    tracks_metadata = out_dir / f"tracks_{tracker_type}_metadata.json"
    artifact_check = out_dir / "artifact_check.json"
    runtime_audit = out_dir / "runtime_generalization_audit.json"
    render_video = out_dir / "target_state_overlay.mp4"
    render_summary = out_dir / "render_summary.json"
    shadow_jsonl = out_dir / "target_state_shadow.jsonl"
    shadow_summary = out_dir / "target_state_shadow_summary.json"
    pipeline_summary = out_dir / "pipeline_summary.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    return {
        "tracker_type": tracker_type,
        "video_path": video_path,
        "case_dir": case_dir,
        "out_dir": out_dir,
        "model_path": model_path,
        "runtime_config": runtime_config,
        "detector_python": detector_python,
        "reid_python": reid_python,
        "run_name": run_name,
        "docs_run_dir": docs_run_dir,
        "result_dir": result_dir,
        "logs_dir": logs_dir,
        "tracks_jsonl": tracks_jsonl,
        "tracks_metadata": tracks_metadata,
        "artifact_check": artifact_check,
        "runtime_audit": runtime_audit,
        "render_video": render_video,
        "render_summary": render_summary,
        "shadow_jsonl": shadow_jsonl,
        "shadow_summary": shadow_summary,
        "pipeline_summary": pipeline_summary,
    }


def _run_detection_step(paths: dict, args: argparse.Namespace) -> tuple[Path, dict]:
    """Run or skip YOLO detection; return (detector_json_path, detection_step_dict)."""
    logs_dir = paths["logs_dir"]
    if args.detector_json:
        detector_json = Path(args.detector_json).resolve()
        if not detector_json.exists():
            raise FileNotFoundError(f"Missing detector JSON: {detector_json}")
        detection_step = {"skipped": True, "detector_json": str(detector_json), "reason": "explicit --detector-json"}
    else:
        paths["docs_run_dir"].mkdir(parents=True, exist_ok=True)
        detector_json = paths["docs_run_dir"] / "video_detection.json"
        if args.skip_existing_detection and detector_json.exists():
            detection_step = {"skipped": True, "detector_json": str(detector_json), "reason": "--skip-existing-detection"}
        else:
            detection_cmd = [
                str(paths["detector_python"]),
                "scripts/export_video_detection_json.py",
                "--video",
                str(paths["video_path"]),
                "--model",
                str(paths["model_path"]),
                "--out-json",
                str(detector_json),
                "--imgsz",
                str(args.imgsz),
                "--conf",
                str(args.conf),
                "--iou",
                str(args.iou),
                "--device",
                str(args.device),
            ]
            detection_step = _run(detection_cmd, cwd=PROJECT_ROOT, log_path=logs_dir / "01_yolo_detection.json")
    return detector_json, detection_step


def _run_tracking_and_runtime_steps(
    paths: dict, args: argparse.Namespace, detector_json: Path,
) -> tuple[Path, Path, dict]:
    """Run ByteTrack tracking and ReID runtime; return (tracks_jsonl, tracks_metadata, runtime_step_dict)."""
    logs_dir = paths["logs_dir"]
    tracks_jsonl = paths["tracks_jsonl"]
    tracks_metadata = paths["tracks_metadata"]
    tracker_type = paths["tracker_type"]

    tracks_cmd = [
        str(paths["detector_python"]),
        "reid/runtime/realtime_bytetrack_adapter.py",
        "--tracker-type",
        tracker_type,
        "--detection-json",
        str(detector_json),
        "--video-path",
        str(paths["video_path"]),
        "--out-jsonl",
        str(tracks_jsonl),
        "--out-metadata-json",
        str(tracks_metadata),
        "--track-high-thresh",
        str(args.track_high_thresh),
        "--track-low-thresh",
        str(args.track_low_thresh),
        "--new-track-thresh",
        str(args.new_track_thresh),
        "--match-thresh",
        str(args.match_thresh),
        "--track-buffer",
        str(args.track_buffer),
    ]
    _run(tracks_cmd, cwd=PROJECT_ROOT, log_path=logs_dir / "02_bytetrack_tracks.json")

    runtime_cmd = [
        str(paths["reid_python"]),
        "reid/runtime/run_case_runtime_cli.py",
        "--case-dir",
        str(paths["case_dir"]),
        "--result-dir",
        str(paths["result_dir"]),
        "--detector-json",
        str(detector_json),
        "--video-path",
        str(paths["video_path"]),
        "--runtime-config",
        str(paths["runtime_config"]),
        "--tracks-jsonl",
        str(tracks_jsonl),
    ]
    if args.allow_cross_case_calibration:
        runtime_cmd.append("--allow-cross-case-calibration")
    if args.disable_detection_sanitizer:
        runtime_cmd.append("--disable-detection-sanitizer")
    runtime_step = _run(runtime_cmd, cwd=PROJECT_ROOT, log_path=logs_dir / "03_reid_runtime.json")

    return tracks_jsonl, tracks_metadata, runtime_step


def _run_export_and_audit_steps(paths: dict, args: argparse.Namespace) -> tuple[dict, dict, dict]:
    """Run export, artifact check, and runtime audit; return (export_step, artifact_step, audit_step)."""
    logs_dir = paths["logs_dir"]
    result_dir = paths["result_dir"]
    runtime_config = paths["runtime_config"]
    reid_python = paths["reid_python"]

    export_step = _run(
        [
            str(reid_python),
            "reid/runtime/export_case_latest_target_state_cli.py",
            "--result-dir",
            str(result_dir),
            "--runtime-config",
            str(runtime_config),
        ],
        cwd=PROJECT_ROOT,
        log_path=logs_dir / "04_latest_target_state.json",
    )
    artifact_step = _run(
        [
            str(reid_python),
            "reid/runtime/check_case_result_artifacts.py",
            "--result-dir",
            str(result_dir),
            "--out-json",
            str(paths["artifact_check"]),
        ],
        cwd=PROJECT_ROOT,
        log_path=logs_dir / "05_artifact_check.json",
    )
    audit_step = _run(
        [
            str(reid_python),
            "reid/runtime/audit_runtime_generalization.py",
            "--result-dir",
            str(result_dir),
            "--out-json",
            str(paths["runtime_audit"]),
        ],
        cwd=PROJECT_ROOT,
        log_path=logs_dir / "06_runtime_audit.json",
    )

    return export_step, artifact_step, audit_step


def _run_optional_render_and_bridge(
    paths: dict, args: argparse.Namespace,
) -> tuple[dict | None, dict | None]:
    """Run optional render and shadow bridge steps; return (render_step, shadow_step)."""
    logs_dir = paths["logs_dir"]
    reid_python = paths["reid_python"]

    render_step = None
    if args.write_video:
        render_step = _run(
            [
                str(reid_python),
                "reid/runtime/render_case_result_video.py",
                "--case-dir",
                str(paths["case_dir"]),
                "--result-dir",
                str(paths["result_dir"]),
                "--video-path",
                str(paths["video_path"]),
                "--out-video",
                str(paths["render_video"]),
                "--out-summary-json",
                str(paths["render_summary"]),
                "--draw-all-tracks",
                "--draw-prediction-box",
            ],
            cwd=PROJECT_ROOT,
            log_path=logs_dir / "07_render.json",
        )

    shadow_step = None
    if not args.no_shadow:
        shadow_cmd = [
            str(reid_python),
            "reid/runtime/run_target_state_shadow_bridge.py",
            "--target-state",
            str(paths["result_dir"] / "target_state.jsonl"),
            "--out-jsonl",
            str(paths["shadow_jsonl"]),
            "--summary-json",
            str(paths["shadow_summary"]),
            "--no-sleep",
        ]
        if args.udp_shadow_host and args.udp_shadow_port:
            shadow_cmd.extend(["--udp-host", str(args.udp_shadow_host), "--udp-port", str(args.udp_shadow_port)])
        shadow_step = _run(shadow_cmd, cwd=PROJECT_ROOT, log_path=logs_dir / "08_shadow_bridge.json")

    return render_step, shadow_step


def _write_pipeline_summary(paths: dict, results: dict) -> None:
    """Build and write the pipeline summary JSON, then print it."""
    args = results["args"]
    logs_dir = paths["logs_dir"]
    detection_step = results["detection_step"]
    summary = {
        "ok": True,
        "mode": "prebridge_video_pipeline_no_control",
        "started_at_local": datetime.now().isoformat(sep=" ", timespec="seconds"),
        "source": args.source,
        "video_path": str(paths["video_path"]),
        "case_dir": str(paths["case_dir"]),
        "out_dir": str(paths["out_dir"]),
        "detector_json": str(results["detector_json"]),
        "tracks_jsonl": str(paths["tracks_jsonl"]),
        "result_dir": str(paths["result_dir"]),
        "render_video": str(paths["render_video"]) if args.write_video else None,
        "shadow_jsonl": str(paths["shadow_jsonl"]) if not args.no_shadow else None,
        "tracker": args.tracker,
        "control_action": "NO_CONTROL_SHADOW_ONLY",
        "steps": {
            "detection": {"skipped": bool(detection_step.get("skipped", False)), "log": str(logs_dir / "01_yolo_detection.json")},
            "tracks": {"log": str(logs_dir / "02_bytetrack_tracks.json")},
            "runtime": {"log": str(logs_dir / "03_reid_runtime.json")},
            "artifact_check": {"log": str(logs_dir / "05_artifact_check.json"), "out_json": str(paths["artifact_check"])},
            "runtime_audit": {"log": str(logs_dir / "06_runtime_audit.json"), "out_json": str(paths["runtime_audit"])},
            "render": {"enabled": bool(args.write_video), "log": str(logs_dir / "07_render.json") if args.write_video else None},
            "shadow": {"enabled": not args.no_shadow, "log": str(logs_dir / "08_shadow_bridge.json") if not args.no_shadow else None},
        },
        "note": "This runner prepares target_state for bridge shadow/precheck only. It never sends vehicle velocity commands.",
    }
    paths["pipeline_summary"].write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Pre-bridge target_state pipeline for video files. It orchestrates YOLO detection, "
            "ByteTrack TrackRecord export, formal ReID runtime, render, artifact checks, and shadow bridge."
        )
    )
    parser.add_argument("--source", choices=["video", "camera", "rtsp"], default="video")
    parser.add_argument("--video-path", required=True, help="Video file path for the current pre-bridge implementation.")
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--runtime-config", default=str(DEFAULT_RUNTIME_CONFIG))
    parser.add_argument("--detector-json", default=None, help="Optional precomputed raw detector JSON. If omitted, YOLO predict is run.")
    parser.add_argument("--detector-python", default=str(DEFAULT_DETECTOR_PYTHON))
    parser.add_argument("--reid-python", default=str(DEFAULT_REID_PYTHON))
    parser.add_argument("--tracker", choices=["bytetrack", "botsort_ab"], default="bytetrack")
    parser.add_argument("--imgsz", type=int, default=896)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.60)
    parser.add_argument("--device", default="0")
    parser.add_argument("--track-high-thresh", type=float, default=0.50)
    parser.add_argument("--track-low-thresh", type=float, default=0.10)
    parser.add_argument("--new-track-thresh", type=float, default=0.60)
    parser.add_argument("--match-thresh", type=float, default=0.80)
    parser.add_argument("--track-buffer", type=int, default=30)
    parser.add_argument("--write-video", action="store_true")
    parser.add_argument("--no-shadow", action="store_true")
    parser.add_argument("--udp-shadow-host", default=None)
    parser.add_argument("--udp-shadow-port", type=int, default=None)
    parser.add_argument("--allow-cross-case-calibration", action="store_true")
    parser.add_argument("--disable-detection-sanitizer", action="store_true")
    parser.add_argument("--skip-existing-detection", action="store_true")
    args = parser.parse_args()

    paths = _resolve_pipeline_paths(args)
    detector_json, detection_step = _run_detection_step(paths, args)
    _run_tracking_and_runtime_steps(paths, args, detector_json)
    _run_export_and_audit_steps(paths, args)
    _run_optional_render_and_bridge(paths, args)

    _write_pipeline_summary(paths, {
        "args": args,
        "detector_json": detector_json,
        "detection_step": detection_step,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
