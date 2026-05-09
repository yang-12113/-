from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import cv2
from ultralytics import YOLO

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--imgsz", type=int, default=896)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out-root", required=True)
    args = ap.parse_args()

    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(Path(args.model).resolve()))
    cap = cv2.VideoCapture(str(Path(args.source).resolve()))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open source: {args.source}")

    frames = 0
    t0 = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        _ = model.predict(source=frame, imgsz=args.imgsz, device=args.device, verbose=False)[0]
        frames += 1

    sec = time.perf_counter() - t0
    fps = frames / sec if sec > 0 else 0.0
    ms_per_frame = (sec * 1000.0 / frames) if frames > 0 else None

    payload = {
        "model": str(Path(args.model).resolve()),
        "source": str(Path(args.source).resolve()),
        "imgsz": args.imgsz,
        "device": args.device,
        "frames": frames,
        "seconds": sec,
        "fps": fps,
        "ms_per_frame": ms_per_frame,
    }

    (out_root / "speed_smoke_pt.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    (out_root / "speed_smoke_pt.md").write_text(
        f"# pt speed smoke\n\n- frames: {frames}\n- seconds: {sec:.4f}\n- fps: {fps:.4f}\n- ms_per_frame: {ms_per_frame:.4f if ms_per_frame is not None else 'N/A'}\n",
        encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
