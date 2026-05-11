from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from reid_backend import OSNetCheckpointBackend, _find_classifier_out_dim

RUNTIME_DIR = Path(__file__).resolve().parent
DEFAULT_RUNTIME_CONFIG = RUNTIME_DIR / "runtime_checkpoint_config.json"


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify runtime ReID checkpoint loading and embedding output.")
    parser.add_argument("--runtime-config", default=str(DEFAULT_RUNTIME_CONFIG))
    parser.add_argument("--sample-crop", default="", help="Optional crop image. If omitted, uses a deterministic synthetic crop.")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    backend = OSNetCheckpointBackend(runtime_cfg_path=args.runtime_config)

    if args.sample_crop:
        crop = cv2.imread(str(Path(args.sample_crop)))
        if crop is None:
            raise FileNotFoundError(f"cannot read sample crop: {args.sample_crop}")
        sample_source = str(Path(args.sample_crop).resolve())
    else:
        rng = np.random.default_rng(1234)
        crop = rng.integers(0, 255, size=(256, 128, 3), dtype=np.uint8)
        sample_source = "synthetic_random_uint8_bgr"

    pre = backend._preprocess_one(crop)
    feats = backend.infer([crop])
    norms = np.linalg.norm(feats, axis=1).tolist() if len(feats) else []
    classifier_dim = _find_classifier_out_dim(backend.state_dict)

    payload = {
        "runtime_config": str(Path(args.runtime_config).resolve()),
        "checkpoint_path": str(backend.ckpt_path),
        "model_name": backend.model_name,
        "device": backend.device,
        "num_classes": int(backend.num_classes),
        "classifier_out_dim_in_checkpoint": classifier_dim,
        "state_dict_keys": len(backend.state_dict),
        "model_training_flag": bool(backend.model.training),
        "expected_eval_mode": not bool(backend.model.training),
        "sample_source": sample_source,
        "sample_crop_shape_hwc": list(crop.shape),
        "preprocess_shape_nchw_single": list(pre.shape),
        "preprocess_dtype": str(pre.dtype),
        "preprocess_min": float(np.min(pre)),
        "preprocess_max": float(np.max(pre)),
        "preprocess_mean": float(np.mean(pre)),
        "embedding_shape": list(feats.shape),
        "embedding_dtype": str(feats.dtype),
        "embedding_norms": norms,
        "embedding_dim_ok_512": bool(feats.shape == (1, 512)),
        "embedding_l2_normalized": bool(norms and abs(norms[0] - 1.0) < 1e-4),
    }

    if args.out_json:
        write_json(Path(args.out_json), payload)

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["expected_eval_mode"] and payload["embedding_dim_ok_512"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
