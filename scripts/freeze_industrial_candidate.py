from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import onnx
import onnxruntime as ort
from ultralytics import YOLO


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--data-yaml", required=True)
    ap.add_argument("--val-json", required=True)
    ap.add_argument("--export-imgsz", type=int, default=896)
    args = ap.parse_args()

    project_root = Path(args.project_root).resolve()
    run_name = args.run_name
    run_dir = project_root / "runs" / run_name
    weights_dir = run_dir / "weights"

    best_pt = weights_dir / "best.pt"
    last_pt = weights_dir / "last.pt"
    args_yaml = run_dir / "args.yaml"
    results_csv = run_dir / "results.csv"
    data_yaml = Path(args.data_yaml).resolve()
    val_json = Path(args.val_json).resolve()

    if not best_pt.exists():
        raise FileNotFoundError(f"best.pt 不存在: {best_pt}")
    if not val_json.exists():
        raise FileNotFoundError(f"official val json 不存在: {val_json}")

    candidate_root = project_root / "handoff" / "candidates" / run_name
    candidate_weights = candidate_root / "weights"
    candidate_artifacts = candidate_root / "train_artifacts"
    candidate_manifest = candidate_root / "manifest"
    candidate_docs = candidate_root / "docs"

    for p in [candidate_weights, candidate_artifacts, candidate_manifest, candidate_docs]:
        p.mkdir(parents=True, exist_ok=True)

    copy_if_exists(best_pt, candidate_weights / "best.pt")
    copy_if_exists(last_pt, candidate_weights / "last.pt")
    copy_if_exists(args_yaml, candidate_artifacts / "args.yaml")
    copy_if_exists(results_csv, candidate_artifacts / "results.csv")
    copy_if_exists(data_yaml, candidate_artifacts / "data.yaml")
    copy_if_exists(val_json, candidate_artifacts / "official_val_metrics.json")

    model = YOLO(str(best_pt))
    exported = model.export(
        format="onnx",
        imgsz=args.export_imgsz,
        dynamic=False,
        simplify=True,
        batch=1,
        device="cpu",
    )
    exported_path = Path(str(exported)).resolve()
    best_onnx = candidate_weights / "best.onnx"
    shutil.copy2(exported_path, best_onnx)

    onnx_model = onnx.load(str(best_onnx))
    onnx.checker.check_model(onnx_model)
    sess = ort.InferenceSession(str(best_onnx), providers=["CPUExecutionProvider"])

    ort_report = {
        "python": __import__("sys").version,
        "platform": __import__("platform").platform(),
        "onnx_path": str(best_onnx),
        "smoke_only": True,
        "purpose": "Checks that ONNX and ONNX Runtime can load the export. This is not an accuracy or latency benchmark.",
        "onnx": {
            "version": onnx.__version__,
            "ir_version": int(onnx_model.ir_version),
            "opset_imports": [{"domain": x.domain or "ai.onnx", "version": int(x.version)} for x in onnx_model.opset_import],
            "check_model": "ok",
        },
        "onnxruntime": {
            "version": ort.__version__,
            "available_providers": ort.get_available_providers(),
            "session_providers": sess.get_providers(),
            "inputs": [{"name": i.name, "shape": i.shape, "type": i.type} for i in sess.get_inputs()],
            "outputs": [{"name": o.name, "shape": o.shape, "type": o.type} for o in sess.get_outputs()],
        },
    }
    (candidate_manifest / "onnx_runtime_report.json").write_text(
        json.dumps(ort_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    official_val = json.loads(val_json.read_text(encoding="utf-8"))
    manifest = {
        "run_name": run_name,
        "project_root": str(project_root),
        "source_run_dir": str(run_dir),
        "candidate_root": str(candidate_root),
        "frozen_at_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "python_executable": str(project_root / ".venv" / "Scripts" / "python.exe"),
        "official_val": official_val,
        "onnx_smoke_only": True,
        "files": {
            "best_pt": str(candidate_weights / "best.pt"),
            "last_pt": str(candidate_weights / "last.pt"),
            "best_onnx": str(best_onnx),
            "args_yaml": str(candidate_artifacts / "args.yaml"),
            "results_csv": str(candidate_artifacts / "results.csv"),
            "data_yaml": str(candidate_artifacts / "data.yaml"),
            "official_val_metrics_json": str(candidate_artifacts / "official_val_metrics.json"),
            "onnx_runtime_report_json": str(candidate_manifest / "onnx_runtime_report.json"),
            "sha256_txt": str(candidate_manifest / "sha256.txt"),
        },
    }
    (candidate_manifest / "freeze_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    sha_items = [
        candidate_weights / "best.pt",
        candidate_weights / "last.pt",
        candidate_weights / "best.onnx",
        candidate_artifacts / "args.yaml",
        candidate_artifacts / "results.csv",
        candidate_artifacts / "data.yaml",
        candidate_artifacts / "official_val_metrics.json",
        candidate_manifest / "onnx_runtime_report.json",
        candidate_manifest / "freeze_manifest.json",
    ]
    sha_lines = []
    for p in sha_items:
        if p.exists():
            sha_lines.append(f"{sha256_file(p)}  {p}")
    (candidate_manifest / "sha256.txt").write_text("\n".join(sha_lines), encoding="utf-8")

    md = f"""# Industrial candidate freeze

- run_name: `{run_name}`
- frozen_at_local: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Official val
- Precision: {official_val["metrics"]["metrics/precision(B)"]}
- Recall: {official_val["metrics"]["metrics/recall(B)"]}
- mAP50: {official_val["metrics"]["metrics/mAP50(B)"]}
- mAP50-95: {official_val["metrics"]["metrics/mAP50-95(B)"]}

## Files
- best.pt: `{candidate_weights / "best.pt"}`
- best.onnx: `{candidate_weights / "best.onnx"}`
- freeze_manifest.json: `{candidate_manifest / "freeze_manifest.json"}`
- onnx_runtime_report.json: `{candidate_manifest / "onnx_runtime_report.json"}`
"""
    (candidate_docs / "industrial_freeze.md").write_text(md, encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
