from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a gated YOLO segmentation obstacle candidate.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--optimizer", default="AdamW")
    parser.add_argument("--lr0", type=float, default=0.002)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument("--close-mosaic", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--single-cls", action="store_true", default=True)
    parser.add_argument("--exist-ok", action="store_true")
    return parser.parse_args()


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return str(value)


def main() -> int:
    args = parse_args()
    data_path = Path(args.data)
    model_path = Path(args.model)
    project = Path(args.project)
    if not data_path.exists():
        raise FileNotFoundError(f"data yaml not found: {data_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"model not found: {model_path}")
    project.mkdir(parents=True, exist_ok=True)

    requested = {
        "created_at_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "args": vars(args),
    }
    (project / f"{args.name}_requested_train_config.json").write_text(
        json.dumps(requested, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    model = YOLO(str(model_path))
    results = model.train(
        data=str(data_path),
        epochs=int(args.epochs),
        imgsz=int(args.imgsz),
        batch=int(args.batch),
        workers=int(args.workers),
        device=str(args.device),
        optimizer=str(args.optimizer),
        lr0=float(args.lr0),
        lrf=float(args.lrf),
        weight_decay=float(args.weight_decay),
        patience=int(args.patience),
        close_mosaic=int(args.close_mosaic),
        seed=int(args.seed),
        deterministic=False,
        amp=True,
        cache=False,
        single_cls=bool(args.single_cls),
        project=str(project),
        name=str(args.name),
        exist_ok=bool(args.exist_ok),
        resume=bool(args.resume),
        task="segment",
        cos_lr=True,
        overlap_mask=True,
        mask_ratio=4,
        plots=True,
        val=True,
        save=True,
        save_period=10,
        verbose=True,
    )

    save_dir = Path(getattr(results, "save_dir", project / args.name))
    summary = {
        "completed_at_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "save_dir": str(save_dir),
        "best": str(save_dir / "weights" / "best.pt"),
        "last": str(save_dir / "weights" / "last.pt"),
        "results": to_jsonable(getattr(results, "results_dict", {})),
    }
    (save_dir / "train_completion_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
