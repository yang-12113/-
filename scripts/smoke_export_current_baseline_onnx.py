from pathlib import Path
import argparse
from ultralytics import YOLO

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--imgsz", type=int, default=896)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(Path(args.model).resolve()))
    model.export(format="onnx", imgsz=args.imgsz)

    (Path("D:/orchard_farmer_group1/docs/delivery") / "onnx_smoke.md").write_text(
        "# onnx smoke\n\n- onnx_smoke_only: true\n- this is not deployment ready proof.\n",
        encoding="utf-8"
    )

if __name__ == "__main__":
    main()
