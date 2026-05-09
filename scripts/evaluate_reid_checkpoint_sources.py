from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import sys
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from reid_identity_tools import row_real_camera_id, safe_int

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reid" / "runtime"))
from utils import safe_torch_load


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def row_source(row: dict[str, str]) -> str:
    label = str(row.get("source_label") or "").strip()
    if label:
        return label
    text = str(row.get("image_path") or "").lower().replace("/", "\\")
    if "\\market1501\\" in text or "\\market-1501" in text:
        return "market1501"
    if "\\msmt17" in text:
        return "msmt17_mirror"
    if "\\mars\\" in text:
        return "mars"
    return "unknown"


def build_eval_split(val_rows: list[dict[str, str]], source: str) -> tuple[list[tuple[str, int, int]], list[tuple[str, int, int]]]:
    val_by_pid: dict[int, list[dict[str, str]]] = defaultdict(list)
    camera_labels: dict[str, int] = {}

    def camera_label(row: dict[str, str]) -> int:
        key = row_real_camera_id(row)
        if key not in camera_labels:
            camera_labels[key] = len(camera_labels)
        return camera_labels[key]

    for row in val_rows:
        if source != "aggregate" and row_source(row) != source:
            continue
        pid = safe_int(row.get("person_id"), default=-1)
        if pid >= 0:
            val_by_pid[pid].append(row)

    query: list[tuple[str, int, int]] = []
    gallery: list[tuple[str, int, int]] = []
    for pid in sorted(val_by_pid):
        items = sorted(val_by_pid[pid], key=lambda r: str(r.get("image_path", "")).lower())
        by_camera: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in items:
            by_camera[row_real_camera_id(row)].append(row)
        if len(items) < 2 or len(by_camera) < 2:
            continue
        cameras = sorted(by_camera)
        first = by_camera[cameras[0]][0]
        query.append((str(Path(first["image_path"]).resolve()), pid, camera_label(first)))
        for camera in cameras[1:]:
            for row in by_camera[camera]:
                gallery.append((str(Path(row["image_path"]).resolve()), pid, camera_label(row)))
    return query, gallery


class ReIDImageDataset(Dataset):
    def __init__(self, rows: list[tuple[str, int, int]], height: int, width: int):
        self.rows = rows
        self.transform = transforms.Compose(
            [
                transforms.Resize((height, width)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        path, pid, camid = self.rows[index]
        image = Image.open(path).convert("RGB")
        return self.transform(image), pid, camid


def checkpoint_num_classes(checkpoint: dict[str, object]) -> int:
    state_dict = checkpoint.get("state_dict") if isinstance(checkpoint, dict) else None
    if isinstance(state_dict, dict):
        weight = state_dict.get("classifier.weight")
        if hasattr(weight, "shape") and len(weight.shape) == 2:
            return int(weight.shape[0])
    return 1


def load_model(checkpoint_path: Path, model_name: str, device: torch.device):
    import torchreid

    checkpoint = safe_torch_load(str(checkpoint_path), map_location="cpu")
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError(f"unsupported checkpoint format: {checkpoint_path}")
    model = torchreid.models.build_model(
        name=model_name,
        num_classes=checkpoint_num_classes(checkpoint),
        loss="triplet",
        pretrained=False,
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def extract_features(model, rows: list[tuple[str, int, int]], args: argparse.Namespace, device: torch.device):
    dataset = ReIDImageDataset(rows, args.height, args.width)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers, pin_memory=False)
    features = []
    pids = []
    camids = []
    for images, batch_pids, batch_camids in loader:
        images = images.to(device, non_blocking=False)
        outputs = model(images)
        outputs = torch.nn.functional.normalize(outputs, p=2, dim=1)
        features.append(outputs.cpu())
        pids.extend([int(x) for x in batch_pids])
        camids.extend([int(x) for x in batch_camids])
    return torch.cat(features, dim=0), np.asarray(pids), np.asarray(camids)


def evaluate_source(model, val_rows: list[dict[str, str]], source: str, args: argparse.Namespace, device: torch.device) -> dict[str, object]:
    from torchreid.reid.metrics.rank import evaluate_rank

    query, gallery = build_eval_split(val_rows, source)
    if not query or not gallery:
        return {"source": source, "ok": False, "reason": "empty query or gallery", "query_rows": len(query), "gallery_rows": len(gallery)}

    qf, q_pids, q_camids = extract_features(model, query, args, device)
    gf, g_pids, g_camids = extract_features(model, gallery, args, device)
    distmat = torch.cdist(qf, gf, p=2).numpy()
    cmc, m_ap = evaluate_rank(distmat, q_pids, g_pids, q_camids, g_camids, max_rank=max(args.ranks), use_metric_cuhk03=False)
    row = {
        "source": source,
        "ok": True,
        "query_rows": len(query),
        "gallery_rows": len(gallery),
        "mAP": float(m_ap * 100.0),
    }
    for rank in args.ranks:
        row[f"Rank-{rank}"] = float(cmc[rank - 1] * 100.0) if len(cmc) >= rank else None
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a ReID checkpoint on aggregate and source-specific public splits.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--model-name", default="osnet_x0_25")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sources", default="aggregate,mars,market1501,msmt17_mirror")
    parser.add_argument("--ranks", default="1,5,10,20")
    parser.add_argument("--label", default="", help="Optional checkpoint label written into JSON/JSONL outputs.")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--append-jsonl", default="")
    args = parser.parse_args()
    args.ranks = [int(x.strip()) for x in str(args.ranks).split(",") if x.strip()]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_rows = read_rows(Path(args.val_csv))
    model = load_model(Path(args.checkpoint), args.model_name, device)
    results = []
    for source in [x.strip() for x in str(args.sources).split(",") if x.strip()]:
        results.append(evaluate_source(model, val_rows, source, args, device))

    payload = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "label": args.label,
        "val_csv": str(Path(args.val_csv).resolve()),
        "model_name": args.model_name,
        "device": str(device),
        "results": results,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.append_jsonl:
        path = Path(args.append_jsonl)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            for row in results:
                enriched = dict(row)
                enriched["label"] = args.label
                enriched["checkpoint_path"] = payload["checkpoint"]
                file.write(json.dumps(enriched, ensure_ascii=False) + "\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
