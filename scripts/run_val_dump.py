from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from detector_mainline_common import PROJECT_ROOT, assert_project_venv
from run_official_val import (
    derive_name,
    metrics_payload,
    resolve_output_dir,
    run_val,
    write_metric_files,
)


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
        default=str((PROJECT_ROOT / "runs" / "val_dump").resolve()),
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


def append_optional_tables(payload: dict[str, Any], results: Any) -> None:
    if hasattr(results, "to_json"):
        try:
            payload["table_json"] = json.loads(results.to_json())
        except Exception:
            payload["table_json"] = None

    if hasattr(results, "confusion_matrix") and hasattr(results.confusion_matrix, "summary"):
        try:
            payload["confusion_matrix_summary"] = results.confusion_matrix.summary(
                normalize=False,
                decimals=5,
            )
        except Exception:
            payload["confusion_matrix_summary"] = None


def main() -> int:
    assert_project_venv()

    parser = build_parser()
    args = parser.parse_args()

    model_path = Path(args.model).resolve()
    data_yaml = Path(args.data).resolve()
    project = Path(args.project).resolve()
    name = derive_name(model_path, args.name, "__val_dump")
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
    append_optional_tables(payload, results)

    out_json = Path(args.out_json).resolve() if args.out_json else output_dir / "metrics.json"
    out_csv = Path(args.out_csv).resolve() if args.out_csv else output_dir / "metrics.csv"
    write_metric_files(payload, out_json, out_csv)

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
