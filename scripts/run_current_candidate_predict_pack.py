from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def ensure_empty_or_new_dir(path: Path, force_reset: bool) -> None:
    if path.exists():
        has_content = any(path.iterdir())
        if has_content and not force_reset:
            raise FileExistsError(f"Output dir already exists and is not empty: {path}")
        if force_reset:
            shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def run_cmd(cmd: list[str], log_lines: list[str]) -> None:
    log_lines.append(f"\n===== RUN {' '.join(cmd)} =====")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.stdout:
        log_lines.append(proc.stdout)
    if proc.stderr:
        log_lines.append(proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--imgsz", type=int, default=896)
    ap.add_argument("--iou", type=float, default=0.60)
    ap.add_argument("--device", default="0")
    ap.add_argument("--orchard-video", required=True)
    ap.add_argument("--frames-dense", required=True)
    ap.add_argument("--car-video", required=True)
    ap.add_argument("--force-reset", action="store_true")
    args = ap.parse_args()

    root = Path(args.project_root).resolve()
    model = Path(args.model).resolve()
    if not model.exists():
        raise FileNotFoundError(f"model not found: {model}")

    run_name = model.parents[1].name

    export_py = root / "scripts" / "export_video_detection_json.py"
    bucket_py = root / "scripts" / "bucket_orchard_frames_dense.py"
    finalize_py = root / "scripts" / "finalize_detector_predict_index.py"

    orchard_video = Path(args.orchard_video).resolve()
    frames_dense = Path(args.frames_dense).resolve()
    car_video = Path(args.car_video).resolve()

    for p in [export_py, bucket_py, finalize_py, orchard_video, frames_dense, car_video]:
        if not p.exists():
            raise FileNotFoundError(f"required path missing: {p}")

    runs_root = root / "runs"
    docs_predict_root = root / "docs" / "predict_pack" / "current_candidate_conf030"
    logs_root = root / "logs"
    logs_root.mkdir(parents=True, exist_ok=True)

    conf030_dir = runs_root / f"{run_name}_conf030"
    orchard_run_dir = runs_root / f"{run_name}_orchard_video_conf030"
    frames_run_dir = runs_root / f"{run_name}_frames_dense_conf030"
    car_run_dir = runs_root / f"{run_name}_car_video_conf030"

    orchard_docs_dir = docs_predict_root / "orchard_video"
    frames_docs_dir = docs_predict_root / "frames_dense"
    car_docs_dir = docs_predict_root / "car_video"

    output_dirs = [
        conf030_dir,
        orchard_run_dir,
        frames_run_dir,
        car_run_dir,
        orchard_docs_dir,
        frames_docs_dir,
        car_docs_dir,
    ]

    for d in output_dirs:
        ensure_empty_or_new_dir(d, args.force_reset)

    orchard_json = orchard_run_dir / "video_detection.json"
    car_json = car_run_dir / "video_detection.json"

    log_lines: list[str] = []
    log_lines.append(f"started_at={datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log_lines.append(f"run_name={run_name}")
    log_lines.append(f"model={model}")
    log_lines.append(f"conf={args.conf}")
    log_lines.append(f"imgsz={args.imgsz}")
    log_lines.append(f"iou={args.iou}")
    log_lines.append(f"device={args.device}")

    py = sys.executable

    run_cmd(
        [
            py, str(export_py),
            "--video", str(orchard_video),
            "--model", str(model),
            "--out-json", str(orchard_json),
            "--imgsz", str(args.imgsz),
            "--conf", str(args.conf),
            "--iou", str(args.iou),
            "--device", str(args.device),
        ],
        log_lines,
    )

    run_cmd(
        [
            py, str(export_py),
            "--video", str(car_video),
            "--model", str(model),
            "--out-json", str(car_json),
            "--imgsz", str(args.imgsz),
            "--conf", str(args.conf),
            "--iou", str(args.iou),
            "--device", str(args.device),
        ],
        log_lines,
    )

    bucket_cmd = [
        py, str(bucket_py),
        "--src", str(frames_dense),
        "--dst-root", str(frames_run_dir),
        "--model", str(model),
        "--imgsz", str(args.imgsz),
        "--conf", str(args.conf),
        "--iou", str(args.iou),
        "--device", str(args.device),
    ]
    if args.force_reset:
        bucket_cmd.append("--force-reset-dst")
    run_cmd(bucket_cmd, log_lines)

    copy_if_exists(orchard_json, orchard_docs_dir / "video_detection.json")
    copy_if_exists(car_json, car_docs_dir / "video_detection.json")
    copy_if_exists(frames_run_dir / "bucket_report.json", frames_docs_dir / "bucket_report.json")

    manifest = {
        "run_name": run_name,
        "model": str(model),
        "conf": args.conf,
        "imgsz": args.imgsz,
        "iou": args.iou,
        "device": args.device,
        "outputs": {
            "orchard_video_run_dir": str(orchard_run_dir),
            "frames_dense_run_dir": str(frames_run_dir),
            "car_video_run_dir": str(car_run_dir),
            "docs_predict_root": str(docs_predict_root),
        },
        "sources": {
            "orchard_video": str(orchard_video),
            "frames_dense": str(frames_dense),
            "car_video": str(car_video),
        },
        "note": "conf030 three-route predict pack generated with explicit latest model path; no CURRENT_MAINLINE_MODEL dependency."
    }

    (conf030_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (docs_predict_root / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    run_cmd([py, str(finalize_py)], log_lines)

    index_json = root / "docs" / "detector_candidate_predict_index.json"
    conf030_status = {}
    if index_json.exists():
        payload = json.loads(index_json.read_text(encoding="utf-8"))
        status = payload.get("predict_validation_status", {})
        conf030_status = {
            "conf030_dir": bool(status.get("conf030_dir", False)),
            "orchard_video_conf030_dir": bool(status.get("orchard_video_conf030_dir", False)),
            "frames_dense_conf030_dir": bool(status.get("frames_dense_conf030_dir", False)),
            "car_video_conf030_dir": bool(status.get("car_video_conf030_dir", False)),
            "conf030_required_ready": all([
                bool(status.get("conf030_dir", False)),
                bool(status.get("orchard_video_conf030_dir", False)),
                bool(status.get("frames_dense_conf030_dir", False)),
                bool(status.get("car_video_conf030_dir", False)),
            ]),
            "legacy_all_predict_targets_ready": bool(payload.get("all_predict_targets_ready", False)),
        }
        (docs_predict_root / "conf030_status.json").write_text(
            json.dumps(conf030_status, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    log_path = logs_root / "run_current_candidate_predict_pack_conf030.log"
    log_lines.append("\n===== CONF030 STATUS =====")
    log_lines.append(json.dumps(conf030_status, ensure_ascii=False, indent=2))
    log_path.write_text("\n".join(log_lines), encoding="utf-8")

    print(f"CONF030_LOG={log_path}")
    print(f"CONF030_DOCS_ROOT={docs_predict_root}")
    print(f"CONF030_RUN_ROOT={conf030_dir}")
    print(f"PREDICT_INDEX={index_json}")
    if conf030_status:
        print(json.dumps(conf030_status, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
