from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO

from detector_mainline_common import (
    CURRENT_MAINLINE_DATA_YAML,
    PROJECT_ROOT,
    assert_project_venv,
)


def build_train_kwargs(args: argparse.Namespace) -> dict:
    if not args.model:
        raise ValueError(
            "No default detector training model is provided. Pass --model explicitly to avoid "
            "accidentally training from an old baseline."
        )
    return {
        "model": str(Path(args.model).resolve()),
        "data": str(Path(args.data).resolve()),
        "epochs": args.epochs,
        "patience": args.patience,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": args.device,
        "workers": args.workers,
        "cache": args.cache,
        "project": str(Path(args.project).resolve()),
        "name": args.name,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "cos_lr": args.cos_lr,
        "close_mosaic": args.close_mosaic,
        "mosaic": args.mosaic,
        "amp": args.amp,
        "deterministic": args.deterministic,
        "exist_ok": False,
        "val": True,
        "plots": True,
    }


def main() -> int:
    assert_project_venv()

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None)
    parser.add_argument("--data", default=str(CURRENT_MAINLINE_DATA_YAML))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=896)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache", default="disk")
    parser.add_argument("--project", default=str((PROJECT_ROOT / "runs").resolve()))
    parser.add_argument("--name", default="explicit_detector_train_run")
    parser.add_argument("--optimizer", default="AdamW")
    parser.add_argument("--lr0", type=float, default=0.002)
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    parser.add_argument("--warmup-epochs", dest="warmup_epochs", type=float, default=1.0)
    parser.add_argument("--close-mosaic", dest="close_mosaic", type=int, default=10)
    parser.add_argument("--mosaic", type=float, default=1.0)
    parser.add_argument("--cos-lr", dest="cos_lr", action="store_true")
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually call YOLO.train(). Without this flag the script only prints the stabilized training plan.",
    )
    parser.set_defaults(amp=True, cos_lr=False)
    args = parser.parse_args()

    try:
        train_kwargs = build_train_kwargs(args)
    except ValueError as exc:
        payload = {
            "mode": "blocked",
            "reason": str(exc),
            "required_action": "Re-run with --model <explicit .pt path>. This script no longer defaults to an old detector baseline.",
            "data_default": str(Path(args.data).resolve()),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 2 if args.execute else 0

    payload = {
        "mode": "execute" if args.execute else "dry_run",
        "reasoning": {
            "patience_vs_close_mosaic": "Patience stays above the no-mosaic tail to avoid early stop before close_mosaic completes.",
            "warmup_epochs": "Warmup is shortened from 3.0 to 1.0 for a 15-epoch finetune.",
            "scheduler": "cos_lr defaults to false to match the stable baseline and avoid an unnecessary early-decay confounder.",
            "optimizer": "AdamW is explicit to avoid ambiguity from optimizer=auto.",
        },
        "train_kwargs": train_kwargs,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    if not args.execute:
        return 0

    model = YOLO(train_kwargs.pop("model"))
    model.train(**train_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
