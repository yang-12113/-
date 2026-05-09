import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torchreid
from PIL import Image

try:
    from .utils import l2_normalize, safe_torch_load
except ImportError:
    from utils import l2_normalize, safe_torch_load


DEFAULT_RUNTIME_CONFIG = Path(__file__).resolve().with_name("runtime_checkpoint_config.json")


def _read_json_auto(path_like):
    if not path_like:
        return {}
    p = Path(path_like)
    if not p.exists():
        return {}
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return json.loads(p.read_text(encoding=enc))
        except Exception:
            pass
    raise RuntimeError(f"failed to read json: {p}")


def _normalize_state_dict_keys(state_dict):
    out = {}
    for k, v in state_dict.items():
        nk = k[7:] if k.startswith("module.") else k
        out[nk] = v
    return out


def _find_classifier_out_dim(state_dict):
    for k, v in state_dict.items():
        nk = k[7:] if k.startswith("module.") else k
        if nk.endswith("classifier.weight") and hasattr(v, "shape") and len(v.shape) == 2:
            return int(v.shape[0])
    return None


class ReIDCheckpointBackend:
    def __init__(
        self,
        runtime_cfg_path=DEFAULT_RUNTIME_CONFIG,
        train_report_path=None,
        device=None,
    ):
        self.runtime_cfg_path = Path(runtime_cfg_path)
        self.runtime_cfg = _read_json_auto(self.runtime_cfg_path)

        self.model_name = self.runtime_cfg["reid_model_name"]
        self.ckpt_path = Path(self.runtime_cfg["reid_checkpoint_path"])
        self.train_output_dir = self.runtime_cfg.get("reid_train_output_dir")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.height = 256
        self.width = 128
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        # Load checkpoint before deciding num_classes from the classifier head.
        self.checkpoint = self._load_checkpoint_compat(self.ckpt_path)
        raw_state_dict = (
            self.checkpoint["state_dict"]
            if isinstance(self.checkpoint, dict) and "state_dict" in self.checkpoint
            else self.checkpoint
        )
        self.state_dict = _normalize_state_dict_keys(raw_state_dict)

        # Report path priority:
        # 1) explicit constructor argument
        # 2) infer sibling *_report.json from reid_train_output_dir
        # 3) repo-local train_ready_report.json fallback
        self.train_report_path = self._resolve_report_path(train_report_path)
        self.train_report = _read_json_auto(self.train_report_path) if self.train_report_path else {}

        self.num_classes = self._infer_num_classes()
        self.model = self._build_and_load()

    def _resolve_report_path(self, train_report_path):
        if train_report_path:
            p = Path(train_report_path)
            return p if p.exists() else None

        if self.train_output_dir:
            out_dir = Path(self.train_output_dir)
            guessed = out_dir.parent / f"{out_dir.name}_report.json"
            if guessed.exists():
                return guessed

        fallback = Path(__file__).resolve().parents[1] / "outputs" / "train_ready_report.json"
        if fallback.exists():
            return fallback

        return None

    def _infer_num_classes(self):
        ckpt_dim = _find_classifier_out_dim(self.state_dict)
        if ckpt_dim is not None:
            return int(ckpt_dim)

        for key in ("train_ids", "num_train_pids"):
            val = self.train_report.get(key)
            if val is not None:
                return int(val)

        return 1

    def _load_checkpoint_compat(self, ckpt_path):
        return safe_torch_load(ckpt_path, map_location="cpu")

    def _filter_state_dict_for_model(self, state_dict, model):
        model_state = model.state_dict()
        filtered = {}
        skipped = []

        for k, v in state_dict.items():
            if k not in model_state:
                skipped.append((k, "missing_in_model"))
                continue

            if tuple(v.shape) != tuple(model_state[k].shape):
                skipped.append((k, f"shape:{tuple(v.shape)}!={tuple(model_state[k].shape)}"))
                continue

            filtered[k] = v

        return filtered, skipped

    def _build_and_load(self):
        model = torchreid.models.build_model(
            name=self.model_name,
            num_classes=self.num_classes,
            loss="softmax",
            pretrained=False,
            use_gpu=(self.device == "cuda"),
        )

        filtered_state_dict, skipped = self._filter_state_dict_for_model(self.state_dict, model)
        incompatible = model.load_state_dict(filtered_state_dict, strict=False)

        model.to(self.device)
        model.eval()

        print("backend_model_name =", self.model_name)
        print("backend_checkpoint =", str(self.ckpt_path))
        print("backend_train_report_path =", str(self.train_report_path) if self.train_report_path else None)
        print("backend_num_classes =", self.num_classes)
        print("backend_device =", self.device)
        print("loaded_keys =", len(filtered_state_dict))
        print("skipped_keys =", len(skipped))
        if skipped:
            print("skipped_key_examples =", skipped[:10])
        print("missing_keys =", len(getattr(incompatible, "missing_keys", [])))
        print("unexpected_keys =", len(getattr(incompatible, "unexpected_keys", [])))

        if self.device == "cuda":
            allocated_mb = torch.cuda.memory_allocated() / (1024 * 1024)
            reserved_mb = torch.cuda.memory_reserved() / (1024 * 1024)
            print(f"backend_vram_allocated_mb = {allocated_mb:.1f}")
            print(f"backend_vram_reserved_mb = {reserved_mb:.1f}")

        return model

    def _preprocess_one(self, crop_bgr):
        img = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img).resize((self.width, self.height), Image.BILINEAR)
        img = np.asarray(img)
        img = img.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        img = np.transpose(img, (2, 0, 1))
        return img

    def infer(self, crops_bgr):
        valid = [c for c in crops_bgr if c is not None and getattr(c, "size", 0) > 0]
        if len(valid) == 0:
            return np.zeros((0, 512), dtype=np.float32)

        batch = np.stack([self._preprocess_one(c) for c in valid], axis=0)
        batch = torch.from_numpy(batch).float().to(self.device)

        with torch.no_grad():
            feats = self.model(batch)
            if isinstance(feats, (tuple, list)):
                feats = feats[0]
            feats = feats.detach().cpu().numpy()

        feats = l2_normalize(feats)
        return feats.astype(np.float32)


def cosine_scores(anchor_feat, feats, track_ids):
    if feats is None or len(feats) == 0:
        return []
    anchor = l2_normalize(np.asarray(anchor_feat, dtype=np.float32).reshape(1, -1))[0]
    scores = feats @ anchor
    return [(track_id, float(score)) for track_id, score in zip(track_ids, scores)]


# Backward compatibility
OSNetCheckpointBackend = ReIDCheckpointBackend
