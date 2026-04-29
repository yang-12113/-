from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from ultralytics import YOLO

from detector_mainline_common import PROJECT_ROOT, assert_project_venv, ensure_dir, slugify


def derive_name(model_path: Path, explicit_name: str | None, suffix: str) -> str:
    if explicit_name:
        return explicit_name
    resolved = model_path.resolve()
    if resolved.parent.name == "weights" and len(resolved.parents) >= 2:
        return slugify(f"{resolved.parents[1].name}{suffix}")
    return slugify(f"{resolved.stem}{suffix}")


def resolve_output_dir(project: Path, name: str, allow_existing_output: bool) -> Path:
    output_dir = (project / name).resolve()
    ensure_dir(project)
    if output_dir.exists() and not allow_existing_output:
        raise FileExistsError(
            f"Output directory already exists: {output_dir}. "
            "Pass --allow-existing-output only when you intentionally want to reuse it."
        )
    return output_dir


def run_val(
    *,
    model_path: Path,
    data_yaml: Path,
    imgsz: int,
    batch: int,
    device: str,
    workers: int,
    project: Path,
    name: str,
    conf: float,
    iou: float,
    save_json: bool,
    plots: bool,
    allow_existing_output: bool,
):
    model = YOLO(str(model_path))
    return model.val(
        data=str(data_yaml),
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=workers,
        project=str(project),
        name=name,
        conf=conf,
        iou=iou,
        save_json=save_json,
        plots=plots,
        verbose=True,
        exist_ok=allow_existing_output,
    )


def metrics_payload(
    *,
    model_path: Path,
    data_yaml: Path,
    args: argparse.Namespace,
    output_dir: Path,
    metrics: dict[str, float],
) -> dict[str, Any]:
    return {
        "python_executable": str(Path(sys.executable).resolve()),
        "model": str(model_path.resolve()),
        "data": str(data_yaml.resolve()),
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "conf": args.conf,
        "iou": args.iou,
        "project": str(Path(args.project).resolve()),
        "name": args.name,
        "output_dir": str(output_dir),
        "save_json": bool(args.save_json),
        "plots": bool(args.plots),
        "metrics": metrics,
    }


def write_metric_files(payload: dict[str, Any], out_json: Path, out_csv: Path) -> None:
    ensure_dir(out_json.parent)
    ensure_dir(out_csv.parent)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with out_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        for key, value in payload["metrics"].items():
            writer.writerow([key, value])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--imgsz", type=int, default=896)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--project",
        default=str((PROJECT_ROOT / "runs" / "official_val").resolve()),
    )
    parser.add_argument("--name")
    parser.add_argument("--out-json")
    parser.add_argument("--out-csv")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--save-json", action="store_true")
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--allow-existing-output", action="store_true")
    return parser


def main() -> int:
    assert_project_venv()

    parser = build_parser()
    args = parser.parse_args()

    model_path = Path(args.model).resolve()
    data_yaml = Path(args.data).resolve()
    project = Path(args.project).resolve()
    name = derive_name(model_path, args.name, "__official_val")
    output_dir = resolve_output_dir(project, name, args.allow_existing_output)

    results = run_val(
        model_path=model_path,
        data_yaml=data_yaml,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=project,
        name=name,
        conf=args.conf,
        iou=args.iou,
        save_json=args.save_json,
        plots=args.plots,
        allow_existing_output=args.allow_existing_output,
    )

    metrics = {key: float(value) for key, value in results.results_dict.items()}
    args.name = name
    payload = metrics_payload(
        model_path=model_path,
        data_yaml=data_yaml,
        args=args,
        output_dir=output_dir,
        metrics=metrics,
    )

    out_json = Path(args.out_json).resolve() if args.out_json else output_dir / "metrics.json"
    out_csv = Path(args.out_csv).resolve() if args.out_csv else output_dir / "metrics.csv"
    write_metric_files(payload, out_json, out_csv)

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
