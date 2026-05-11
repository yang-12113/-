from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from reid_backend import OSNetCheckpointBackend
from utils import crop_xyxy, read_frame

RUNTIME_DIR = Path(__file__).resolve().parent
REID_DIR = RUNTIME_DIR.parent
DEFAULT_RUNTIME_CONFIG = RUNTIME_DIR / "runtime_checkpoint_config.json"
DEFAULT_TRAIN_CSV = REID_DIR / "data" / "reviewed_round2" / "train.csv"


def read_json(path: Path) -> dict[str, object]:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except Exception:
            pass
    raise RuntimeError(f"cannot read json: {path}")


def stats(name: str, arr: np.ndarray) -> dict[str, object]:
    return {
        "name": name,
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
    }


def pil_test_preprocess(path: Path, backend: OSNetCheckpointBackend) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    img = img.resize((backend.width, backend.height), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - backend.mean) / backend.std
    return np.transpose(arr, (2, 0, 1)).astype(np.float32)


def first_csv_image(path: Path) -> Path:
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            image_path = Path(str(row.get("image_path") or ""))
            if image_path.exists():
                return image_path
    raise FileNotFoundError(f"no readable image_path in {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare train-style and runtime video ReID preprocessing.")
    parser.add_argument("--train-csv", default=str(DEFAULT_TRAIN_CSV))
    parser.add_argument("--video-case", required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--runtime-config", default=str(DEFAULT_RUNTIME_CONFIG))
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    backend = OSNetCheckpointBackend(runtime_cfg_path=args.runtime_config)
    train_image = first_csv_image(Path(args.train_csv))
    train_bgr = cv2.imread(str(train_image))
    if train_bgr is None:
        raise FileNotFoundError(f"cannot read train image: {train_image}")
    train_runtime = backend._preprocess_one(train_bgr)
    train_pil = pil_test_preprocess(train_image, backend)

    case_dir = Path(args.video_case).resolve()
    case_meta = read_json(case_dir / "case_meta.json")
    binding = read_json(case_dir / "target_binding_init.json")
    frame = read_frame(str(Path(case_meta["video_path"])), int(args.frame))
    video_crop = crop_xyxy(frame, binding["selected_bbox_xyxy"], pad=0.10)
    if video_crop is None:
        raise RuntimeError("video crop is empty")
    video_pre = backend._preprocess_one(video_crop)

    train_feat_runtime = backend.infer([train_bgr])[0]
    video_feat = backend.infer([video_crop])[0]
    payload = {
        "train_csv": str(Path(args.train_csv).resolve()),
        "train_image": str(train_image.resolve()),
        "video_case": str(case_dir),
        "video_frame": int(args.frame),
        "video_crop_shape_hwc": list(video_crop.shape),
        "train_runtime_preprocess": stats("train_cv2_runtime", train_runtime),
        "train_pil_test_preprocess": stats("train_pil_equivalent_test", train_pil),
        "train_runtime_vs_pil_abs_max": float(np.max(np.abs(train_runtime - train_pil))),
        "train_runtime_vs_pil_abs_mean": float(np.mean(np.abs(train_runtime - train_pil))),
        "video_runtime_preprocess": stats("video_cv2_runtime", video_pre),
        "train_embedding_norm": float(np.linalg.norm(train_feat_runtime)),
        "video_embedding_norm": float(np.linalg.norm(video_feat)),
        "conclusion": "runtime cv2 BGR->RGB preprocessing matches torchreid test preprocessing if abs diffs are near zero on the same crop",
    }
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["train_runtime_vs_pil_abs_max"] < 1e-5 else 2


if __name__ == "__main__":
    raise SystemExit(main())
