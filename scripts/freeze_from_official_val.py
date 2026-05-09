from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from ultralytics import YOLO

from detector_mainline_common import (
    CURRENT_MAINLINE_RUN,
    DOCS_ROOT,
    HANDOFF_ROOT,
    PROJECT_ROOT,
    assert_project_venv,
    candidate_root_for_run,
    docs_report_path,
    ensure_dir,
    reset_output_dir,
)


def read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"YAML is not a dict: {path}")
    return payload


def read_results_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            row: dict[str, Any] = {}
            for key, value in raw.items():
                row[key] = float(value) if value not in (None, "") and _is_float(value) else value
            rows.append(row)
    return rows


def _is_float(value: str) -> bool:
    try:
        float(value)
        return True
    except Exception:
        return False


def resolve_data_yaml(args_yaml: Path, project_root: Path) -> Path:
    cfg = read_yaml(args_yaml)
    raw = cfg.get("data")
    if not raw:
        raise ValueError("args.yaml has no data field")

    candidates = []
    path = Path(str(raw))
    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.append((args_yaml.parent / path).resolve())
        candidates.append((project_root / path).resolve())

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Unable to resolve data.yaml from {args_yaml}: {candidates}")


def derive_expected_metrics(results_csv: Path, source: str) -> dict[str, float]:
    rows = read_results_csv(results_csv)
    if not rows:
        raise RuntimeError(f"results.csv is missing or empty: {results_csv}")
    if source == "last":
        row = rows[-1]
    else:
        row = max(rows, key=lambda item: item.get("metrics/mAP50(B)", float("-inf")))
    return {
        "precision": float(row["metrics/precision(B)"]),
        "recall": float(row["metrics/recall(B)"]),
        "map50": float(row["metrics/mAP50(B)"]),
        "map50_95": float(row["metrics/mAP50-95(B)"]),
        "source": source,
        "epoch": int(float(row["epoch"])),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)
    return True


def run_python_script(python_exe: Path, script: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    command = [str(python_exe), str(script), *args]
    return subprocess.run(command, check=True, text=True, capture_output=True, timeout=300)


def env_versions() -> dict[str, Any]:
    payload: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "python_executable": str(Path(sys.executable).resolve()),
    }
    try:
        import torch

        payload["torch"] = {
            "version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "torch_cuda": getattr(torch.version, "cuda", None),
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        }
    except Exception as exc:
        payload["torch"] = {"error": repr(exc)}

    try:
        import ultralytics

        payload["ultralytics"] = {"version": ultralytics.__version__}
    except Exception as exc:
        payload["ultralytics"] = {"error": repr(exc)}

    try:
        import onnx

        payload["onnx"] = {"version": onnx.__version__}
    except Exception as exc:
        payload["onnx"] = {"error": repr(exc)}

    try:
        import onnxruntime as ort

        payload["onnxruntime"] = {
            "version": ort.__version__,
            "available_providers": ort.get_available_providers(),
        }
    except Exception as exc:
        payload["onnxruntime"] = {"error": repr(exc)}
    return payload


def export_onnx(best_pt: Path, imgsz: int) -> Path:
    model = YOLO(str(best_pt))
    output = model.export(format="onnx", imgsz=imgsz, dynamic=False, simplify=True, batch=1, device="cpu")
    candidates: list[Path] = []
    if isinstance(output, (str, Path)):
        candidates.append(Path(output))
    elif isinstance(output, (list, tuple)):
        candidates.extend(Path(str(item)) for item in output)
    candidates.extend([best_pt.parent / "best.onnx", best_pt.with_suffix(".onnx")])
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not find exported ONNX for {best_pt}")


def metric_compare(expected: dict[str, float], actual: dict[str, float], tolerance: float) -> dict[str, Any]:
    delta = {
        "precision": actual["precision"] - expected["precision"],
        "recall": actual["recall"] - expected["recall"],
        "map50": actual["map50"] - expected["map50"],
        "map50_95": actual["map50_95"] - expected["map50_95"],
    }
    within = {key: abs(value) <= tolerance for key, value in delta.items()}
    return {
        "expected": expected,
        "actual": actual,
        "delta": delta,
        "tolerance": tolerance,
        "within_tolerance": within,
        "all_within_tolerance": all(within.values()),
    }


def main() -> int:
    python_exe = assert_project_venv()

    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--run-name", default=CURRENT_MAINLINE_RUN)
    parser.add_argument("--candidate-root")
    parser.add_argument("--force-reset-candidate", action="store_true")
    parser.add_argument("--data-yaml")
    parser.add_argument("--expected-source", choices=["best", "last"], default="best")
    parser.add_argument("--expected-p", type=float)
    parser.add_argument("--expected-r", type=float)
    parser.add_argument("--expected-map50", type=float)
    parser.add_argument("--expected-map5095", type=float)
    parser.add_argument("--metric-tolerance", type=float, default=0.005)
    parser.add_argument("--val-imgsz", type=int, default=896)
    parser.add_argument("--val-batch", type=int, default=4)
    parser.add_argument("--val-device", default="0")
    parser.add_argument("--export-imgsz", type=int, default=896)
    parser.add_argument("--skip-onnx-export", action="store_true")
    parser.add_argument("--skip-ort-smoke", action="store_true")
    parser.add_argument("--strict-metric-check", action="store_true")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    run_dir = project_root / "runs" / args.run_name
    weights_dir = run_dir / "weights"
    best_pt = weights_dir / "best.pt"
    last_pt = weights_dir / "last.pt"
    args_yaml = run_dir / "args.yaml"
    results_csv = run_dir / "results.csv"

    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
    if not best_pt.exists():
        raise FileNotFoundError(f"best.pt does not exist: {best_pt}")
    if not args_yaml.exists():
        raise FileNotFoundError(f"args.yaml does not exist: {args_yaml}")

    candidate_root = (
        Path(args.candidate_root).resolve() if args.candidate_root else candidate_root_for_run(args.run_name)
    )
    candidate_root = reset_output_dir(
        candidate_root,
        allowed_root=HANDOFF_ROOT,
        force=args.force_reset_candidate,
    )
    candidate_weights = ensure_dir(candidate_root / "weights")
    candidate_artifacts = ensure_dir(candidate_root / "train_artifacts")
    candidate_manifest = ensure_dir(candidate_root / "manifest")
    candidate_docs = ensure_dir(candidate_root / "docs")
    candidate_val = ensure_dir(candidate_root / "val_runs")

    copy_if_exists(best_pt, candidate_weights / "best.pt")
    copy_if_exists(last_pt, candidate_weights / "last.pt")
    copy_if_exists(args_yaml, candidate_artifacts / "args.yaml")
    copy_if_exists(results_csv, candidate_artifacts / "results.csv")

    data_yaml = Path(args.data_yaml).resolve() if args.data_yaml else resolve_data_yaml(args_yaml, project_root)
    copy_if_exists(data_yaml, candidate_artifacts / "data.yaml")

    expected = derive_expected_metrics(results_csv, args.expected_source)
    for key, cli_value in {
        "precision": args.expected_p,
        "recall": args.expected_r,
        "map50": args.expected_map50,
        "map50_95": args.expected_map5095,
    }.items():
        if cli_value is not None:
            expected[key] = cli_value
    expected["source"] = "explicit" if any(
        value is not None
        for value in [args.expected_p, args.expected_r, args.expected_map50, args.expected_map5095]
    ) else expected["source"]

    save_val_snapshot = project_root / "scripts" / "save_val_snapshot.py"
    run_official_val = project_root / "scripts" / "run_official_val.py"
    verify_export_runtime = project_root / "scripts" / "verify_export_runtime.py"

    val_snapshot_csv = candidate_artifacts / "val_snapshot.csv"
    val_snapshot_json = candidate_artifacts / "val_snapshot_summary.json"
    run_python_script(
        python_exe,
        save_val_snapshot,
        [
            "--data-yaml",
            str(data_yaml),
            "--out-csv",
            str(val_snapshot_csv),
            "--out-json",
            str(val_snapshot_json),
            "--check-sha256-overlap",
        ],
    )

    official_val_json = candidate_artifacts / "official_val_metrics.json"
    official_val_csv = candidate_artifacts / "official_val_metrics.csv"
    run_python_script(
        python_exe,
        run_official_val,
        [
            "--model",
            str(best_pt),
            "--data",
            str(data_yaml),
            "--imgsz",
            str(args.val_imgsz),
            "--batch",
            str(args.val_batch),
            "--device",
            args.val_device,
            "--workers",
            "0",
            "--project",
            str(candidate_val),
            "--name",
            "official_val",
            "--out-json",
            str(official_val_json),
            "--out-csv",
            str(official_val_csv),
        ],
    )
    official_val_payload = json.loads(official_val_json.read_text(encoding="utf-8"))
    actual = {
        "precision": float(official_val_payload["metrics"]["metrics/precision(B)"]),
        "recall": float(official_val_payload["metrics"]["metrics/recall(B)"]),
        "map50": float(official_val_payload["metrics"]["metrics/mAP50(B)"]),
        "map50_95": float(official_val_payload["metrics"]["metrics/mAP50-95(B)"]),
    }
    metric_compare_payload = metric_compare(expected, actual, args.metric_tolerance)
    metric_compare_json = candidate_manifest / "metric_compare.json"
    metric_compare_json.write_text(json.dumps(metric_compare_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    env_json = candidate_manifest / "env_versions.json"
    env_json.write_text(json.dumps(env_versions(), ensure_ascii=False, indent=2), encoding="utf-8")

    best_onnx = candidate_weights / "best.onnx"
    onnx_runtime_json = candidate_manifest / "onnx_runtime_report.json"
    if not args.skip_onnx_export:
        exported = export_onnx(best_pt, args.export_imgsz)
        shutil.copy2(exported, best_onnx)
        if not args.skip_ort_smoke:
            run_python_script(
                python_exe,
                verify_export_runtime,
                [
                    "--onnx",
                    str(best_onnx),
                    "--out-json",
                    str(onnx_runtime_json),
                    "--providers",
                    "CPUExecutionProvider",
                ],
            )

    sha_txt = candidate_manifest / "sha256.txt"
    files_to_hash = [
        candidate_weights / "best.pt",
        candidate_artifacts / "args.yaml",
        candidate_artifacts / "data.yaml",
        val_snapshot_csv,
        val_snapshot_json,
        official_val_json,
        official_val_csv,
        metric_compare_json,
        env_json,
    ]
    optional_files = [candidate_weights / "last.pt", candidate_artifacts / "results.csv", best_onnx, onnx_runtime_json]
    files_to_hash.extend(path for path in optional_files if path.exists())
    with sha_txt.open("w", encoding="utf-8") as handle:
        for path in files_to_hash:
            handle.write(f"{sha256_file(path)}  {path}\n")

    manifest = {
        "run_name": args.run_name,
        "project_root": str(project_root),
        "source_run_dir": str(run_dir),
        "candidate_root": str(candidate_root),
        "frozen_at_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "python_executable": str(python_exe),
        "expected_metrics": expected,
        "metric_compare": metric_compare_payload,
        "onnx_smoke_only": True,
        "files": {
            "best_pt": str(candidate_weights / "best.pt"),
            "last_pt": str(candidate_weights / "last.pt"),
            "best_onnx": str(best_onnx),
            "args_yaml": str(candidate_artifacts / "args.yaml"),
            "data_yaml": str(candidate_artifacts / "data.yaml"),
            "results_csv": str(candidate_artifacts / "results.csv"),
            "val_snapshot_csv": str(val_snapshot_csv),
            "val_snapshot_summary_json": str(val_snapshot_json),
            "official_val_metrics_json": str(official_val_json),
            "official_val_metrics_csv": str(official_val_csv),
            "env_versions_json": str(env_json),
            "metric_compare_json": str(metric_compare_json),
            "onnx_runtime_report_json": str(onnx_runtime_json),
            "sha256_txt": str(sha_txt),
        },
    }
    manifest_json = candidate_manifest / "freeze_manifest.json"
    manifest_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    candidate_doc = candidate_docs / "freeze_from_official_val.md"
    docs_mirror = docs_report_path("freeze_candidate", args.run_name, ".md")
    doc_text = "\n".join(
        [
            "# Detector candidate freeze",
            "",
            f"- run_name: `{args.run_name}`",
            f"- source_run_dir: `{run_dir}`",
            f"- candidate_root: `{candidate_root}`",
            f"- python_executable: `{python_exe}`",
            "",
            "## Expected metrics",
            f"- source: {expected['source']}",
            f"- epoch: {expected.get('epoch')}",
            f"- precision: {expected['precision']}",
            f"- recall: {expected['recall']}",
            f"- mAP50: {expected['map50']}",
            f"- mAP50-95: {expected['map50_95']}",
            "",
            "## Actual official val metrics",
            f"- precision: {actual['precision']}",
            f"- recall: {actual['recall']}",
            f"- mAP50: {actual['map50']}",
            f"- mAP50-95: {actual['map50_95']}",
            "",
            "## Notes",
            "- This freeze record is run-specific and does not overwrite a shared day7 file.",
            "- ONNX runtime verification is smoke-only and is not a latency or accuracy proof.",
            "- No training is performed by this script.",
        ]
    )
    candidate_doc.write_text(doc_text, encoding="utf-8")
    ensure_dir(DOCS_ROOT)
    docs_mirror.write_text(doc_text, encoding="utf-8")

    summary = {
        "candidate_root": str(candidate_root),
        "manifest_json": str(manifest_json),
        "metric_compare_json": str(metric_compare_json),
        "docs_report": str(docs_mirror),
        "all_within_tolerance": metric_compare_payload["all_within_tolerance"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.strict_metric_check and not metric_compare_payload["all_within_tolerance"]:
        raise SystemExit(
            "strict metric check failed; artifacts were generated, but one or more metrics exceeded tolerance."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
