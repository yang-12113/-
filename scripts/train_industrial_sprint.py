from __future__ import annotations

import argparse
import json
from multiprocessing import freeze_support
from pathlib import Path

from ultralytics import YOLO


HISTORICAL_MODEL = Path(
    r"D:\orchard_farmer_group1\runs\orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896\weights\best.pt"
)
DATA = Path(r"D:\orchard_farmer_group1\datasets\orchard_person_v7_public_bridge_clean_dedup\data.yaml")
PROJECT = Path(r"D:\orchard_farmer_group1\runs")
NAME = "orchard_person_v7_clean_dedup_industrial_ft35_896"


def build_payload(args: argparse.Namespace) -> dict:
    return {
        "mode": "execute" if args.execute else "blocked_historical_reproduction",
        "note": (
            "This script is kept only to reproduce the historical industrial sprint. "
            "It is not the current detector default entry."
        ),
        "required_to_execute": "--execute --confirm-historical-reproduction",
        "model": str(Path(args.model).resolve()),
        "data": str(Path(args.data).resolve()),
        "project": str(Path(args.project).resolve()),
        "name": args.name,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(HISTORICAL_MODEL))
    parser.add_argument("--data", default=str(DATA))
    parser.add_argument("--project", default=str(PROJECT))
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm-historical-reproduction", action="store_true")
    args = parser.parse_args()

    payload = build_payload(args)
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    if not args.execute:
        return 0
    if not args.confirm_historical_reproduction:
        raise SystemExit(
            "Refusing to run historical detector training without --confirm-historical-reproduction."
        )

    model_path = Path(args.model).resolve()
    data_path = Path(args.data).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Historical reproduction model is missing: {model_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML is missing: {data_path}")

    model = YOLO(str(model_path))
    model.train(
        data=str(data_path),
        epochs=35,
        imgsz=896,
        batch=4,
        device="0",
        workers=4,
        cache="disk",
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.10,
        weight_decay=0.0005,
        warmup_epochs=2.0,
        cos_lr=True,
        close_mosaic=10,
        patience=20,
        deterministic=False,
        amp=True,
        save_period=5,
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=False,
    )
    return 0


if __name__ == "__main__":
    freeze_support()
    raise SystemExit(main())
