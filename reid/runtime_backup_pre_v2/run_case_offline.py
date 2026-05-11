from __future__ import annotations

import argparse
import json
from pathlib import Path

from run_case_runtime_cli import DEFAULT_RUNTIME_CONFIG, run_case


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(root: Path, raw: str | None, default: Path) -> Path:
    path = Path(raw) if raw else default
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not a file: {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Minimal parameterized offline ReID case runner.")
    parser.add_argument("--project-root", default=str(DEFAULT_PROJECT_ROOT))
    parser.add_argument("--case-dir", default=None)
    parser.add_argument("--result-dir", default=None)
    parser.add_argument("--runtime-config", default=None)
    parser.add_argument("--detector-json", default=None)
    parser.add_argument("--video-path", default=None)
    parser.add_argument("--calibration-config", default=None)
    parser.add_argument("--allow-cross-case-calibration", action="store_true")
    parser.add_argument("--disable-detection-sanitizer", action="store_true")
    parser.add_argument("--sanitizer-containment-overlap-thresh", type=float, default=0.90)
    parser.add_argument("--sanitizer-score-gap-thresh", type=float, default=0.18)
    parser.add_argument("--check-only", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = Path(args.project_root).resolve()
    runtime_dir = root / "reid" / "runtime"
    case_dir = resolve_path(root, args.case_dir, runtime_dir / "cases" / "case01_reentry_real")
    result_dir = resolve_path(root, args.result_dir, runtime_dir / "results" / "case01_reentry_real")
    runtime_cfg = resolve_path(root, args.runtime_config, DEFAULT_RUNTIME_CONFIG)

    case_meta_path = case_dir / "case_meta.json"
    binding_path = case_dir / "target_binding_init.json"
    require_file(case_meta_path, "case_meta.json")
    require_file(binding_path, "target_binding_init.json")
    require_file(runtime_cfg, "runtime checkpoint config")

    case_meta = read_json(case_meta_path)
    runtime_config = read_json(runtime_cfg)
    video_path = resolve_path(root, args.video_path, Path(case_meta["video_path"]))
    detector_json = resolve_path(root, args.detector_json, Path(case_meta["detection_json_path"]))
    checkpoint_path = resolve_path(root, None, Path(runtime_config["reid_checkpoint_path"]))
    calibration_config = resolve_path(root, args.calibration_config, runtime_dir / "reid_runtime_calibration.json")

    require_file(video_path, "case video")
    require_file(detector_json, "case detection json")
    require_file(checkpoint_path, "ReID checkpoint")
    require_file(calibration_config, "ReID calibration config")

    payload = {
        "case_dir": str(case_dir),
        "result_dir": str(result_dir),
        "runtime_config": str(runtime_cfg),
        "video_path": str(video_path),
        "detector_json": str(detector_json),
        "checkpoint": str(checkpoint_path),
        "calibration_config": str(calibration_config),
        "allow_cross_case_calibration": bool(args.allow_cross_case_calibration),
        "detection_sanitizer_enabled": not bool(args.disable_detection_sanitizer),
        "tracking_note": "Runtime uses the current motion_buffered_iou / naive-IoU transition tracker; this wrapper does not introduce ByteTrack.",
        "mode": "check_only" if args.check_only else "run",
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    if args.check_only:
        return 0

    run_case(
        case_dir=case_dir,
        result_dir=result_dir,
        runtime_cfg_path=runtime_cfg,
        video_path_override=video_path if args.video_path else None,
        detection_json_path_override=detector_json if args.detector_json else None,
        calibration_config_path_override=calibration_config,
        allow_cross_case_calibration=bool(args.allow_cross_case_calibration),
        disable_detection_sanitizer=bool(args.disable_detection_sanitizer),
        sanitizer_containment_overlap_thresh=float(args.sanitizer_containment_overlap_thresh),
        sanitizer_score_gap_thresh=float(args.sanitizer_score_gap_thresh),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
