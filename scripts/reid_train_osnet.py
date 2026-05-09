from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reid" / "runtime"))
from utils import safe_torch_load

from reid_identity_tools import (
    collect_identity_stats,
    has_pseudo_identity_note,
    row_identity_verified,
    row_real_camera_id,
    safe_int,
    serialize_identity_stats,
    summarize_identity_stats,
)

LOGGER = logging.getLogger("reid_train_osnet")
DATASET_CONTEXT: dict[str, object] = {}


def patch_dataloader_runtime(
    torch_module,
    *,
    disable_pin_memory: bool,
    persistent_workers: bool,
    prefetch_factor: int,
) -> None:
    """Patch torch DataLoader construction for local Windows training stability/perf."""
    original_dataloader = torch_module.utils.data.DataLoader

    class RuntimePatchedDataLoader(original_dataloader):
        def __init__(self, *args, **kwargs):
            num_workers = int(kwargs.get("num_workers", 0) or 0)
            if disable_pin_memory:
                kwargs["pin_memory"] = False
            if num_workers > 0 and persistent_workers:
                kwargs["persistent_workers"] = True
            if num_workers > 0 and prefetch_factor > 0:
                kwargs["prefetch_factor"] = int(prefetch_factor)
            super().__init__(*args, **kwargs)

    torch_module.utils.data.DataLoader = RuntimePatchedDataLoader


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Torchreid OSNet dry-run / smoke-train entry.")
    parser.add_argument("--train-csv", default=r"D:\orchard_farmer_group1\reid\data\splits\train.csv")
    parser.add_argument("--val-csv", default=r"D:\orchard_farmer_group1\reid\data\splits\val.csv")
    parser.add_argument("--save-dir", default=r"D:\orchard_farmer_group1\reid\outputs\osnet_smoke")
    parser.add_argument("--report-json", default=r"D:\orchard_farmer_group1\reid\outputs\train_ready_report.json")
    parser.add_argument("--model-name", default="osnet_x0_25")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--batch-size-train", type=int, default=8)
    parser.add_argument("--batch-size-test", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--max-epoch", type=int, default=1)
    parser.add_argument("--eval-freq", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--engine", choices=["softmax", "triplet"], default="softmax")
    parser.add_argument("--optimizer", choices=["adam", "amsgrad", "sgd", "rmsprop"], default="adam")
    parser.add_argument("--lr-scheduler", choices=["single_step", "multi_step", "cosine"], default="single_step")
    parser.add_argument("--stepsize", default="0", help="LR step size. Use comma list for multi_step, e.g. 15,25. Default 0 means max_epoch.")
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--train-sampler", default="RandomSampler")
    parser.add_argument("--num-instances", type=int, default=4)
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument("--weight-t", type=float, default=1.0)
    parser.add_argument("--weight-x", type=float, default=1.0)
    parser.add_argument(
        "--ranks",
        default="1,5,10,20",
        help="Comma-separated CMC ranks for evaluation. Use --ranks 1 for tiny validation sets.",
    )
    parser.add_argument(
        "--init-checkpoint",
        default="",
        help="Optional checkpoint used to initialize model weights before training. "
        "Classifier keys with mismatched shape are skipped by torchreid.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        default="",
        help="Optional full training checkpoint used to resume model, optimizer, scheduler and start epoch.",
    )
    parser.add_argument("--metrics-jsonl", default="", help="Optional JSONL file that receives one row per eval.")
    parser.add_argument("--live-status-json", default="", help="Optional JSON file updated during training.")
    parser.add_argument(
        "--skip-engine-eval",
        action="store_true",
        help=(
            "Skip torchreid Engine.test inside the training process and still save checkpoints. "
            "Use the external source/A-B gates for evaluation. This avoids Windows 1455 pagefile failures."
        ),
    )
    parser.add_argument(
        "--disable-pin-memory",
        action="store_true",
        help="Force torch DataLoader pin_memory=False. This is safer on Windows when shared memory mapping fails with error 1455.",
    )
    parser.add_argument(
        "--persistent-workers",
        action="store_true",
        help="Force torch DataLoader persistent_workers=True when num_workers>0. This reduces Windows worker respawn overhead.",
    )
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=0,
        help="Override torch DataLoader prefetch_factor when num_workers>0. Use 0 to keep PyTorch default.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def parse_ranks(text: str) -> list[int]:
    ranks: list[int] = []
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            continue
        value = int(item)
        if value <= 0:
            raise ValueError(f"rank must be positive: {value}")
        ranks.append(value)
    return ranks or [1]


def parse_stepsize(text: str, max_epoch: int, scheduler: str):
    raw = str(text).strip()
    if not raw or raw == "0":
        return [max(1, max_epoch // 2), max(1, int(max_epoch * 0.8))] if scheduler == "multi_step" else max(1, max_epoch)
    values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if scheduler == "multi_step":
        return values
    return values[0] if values else max(1, max_epoch)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV is empty: {path}")
    return rows


def normalize_path(path_text: str) -> str:
    return str(Path(path_text).resolve())


def build_guardrail_report(train_rows: list[dict[str, str]], val_rows: list[dict[str, str]]) -> tuple[dict[str, object], list[str]]:
    all_rows = list(train_rows) + list(val_rows)
    pseudo_identity_rows = sum(1 for row in all_rows if has_pseudo_identity_note(row))
    explicit_verified_true_rows = sum(1 for row in all_rows if row_identity_verified(row) is True)
    explicit_verified_false_rows = sum(1 for row in all_rows if row_identity_verified(row) is False)

    train_pid_stats = collect_identity_stats(train_rows)
    val_pid_stats = collect_identity_stats(val_rows)

    train_single_source_ids = sorted(
        pid for pid, item in train_pid_stats.items()
        if item["identity_verified_true_rows"] > 0 and len(item["source_images"]) <= 1
    )
    val_single_source_ids = sorted(pid for pid, item in val_pid_stats.items() if len(item["source_images"]) <= 1)
    val_single_segment_ids = sorted(pid for pid, item in val_pid_stats.items() if len(item["source_segments"]) <= 1)
    val_single_camera_ids = sorted(pid for pid, item in val_pid_stats.items() if len(item["real_camera_ids"]) <= 1)

    failures: list[str] = []
    if pseudo_identity_rows > 0:
        failures.append("dataset contains temp_pid_from=image_stem pseudo identities")
    if explicit_verified_false_rows > 0:
        failures.append("dataset contains identity_verified=0 rows")
    if train_single_source_ids:
        failures.append(f"verified train ids still come from a single source image: {train_single_source_ids[:10]}")
    if val_single_source_ids:
        failures.append(f"val ids are not cross-source: {val_single_source_ids[:10]}")
    if val_single_segment_ids:
        failures.append(f"val ids are not cross-segment: {val_single_segment_ids[:10]}")
    if val_single_camera_ids:
        failures.append(f"val ids are not cross-camera: {val_single_camera_ids[:10]}")

    report = {
        "pseudo_identity_rows": pseudo_identity_rows,
        "identity_verified_true_rows": explicit_verified_true_rows,
        "identity_verified_false_rows": explicit_verified_false_rows,
        "train_identity_summary": summarize_identity_stats(train_pid_stats),
        "val_identity_summary": summarize_identity_stats(val_pid_stats),
        "train_verified_single_source_ids": train_single_source_ids,
        "val_single_source_ids": val_single_source_ids,
        "val_single_source_segment_ids": val_single_segment_ids,
        "val_single_real_camera_ids": val_single_camera_ids,
        "train_person_id_examples": serialize_identity_stats(train_pid_stats, limit=20),
        "val_person_id_examples": serialize_identity_stats(val_pid_stats, limit=20),
    }
    return report, failures


def build_reid_splits(train_rows: list[dict[str, str]], val_rows: list[dict[str, str]]) -> dict[str, object]:
    train_by_pid: dict[int, list[dict[str, str]]] = defaultdict(list)
    val_by_pid: dict[int, list[dict[str, str]]] = defaultdict(list)
    camera_label_lookup: dict[str, int] = {}

    def camera_label(row: dict[str, str]) -> int:
        key = row_real_camera_id(row)
        if key not in camera_label_lookup:
            camera_label_lookup[key] = len(camera_label_lookup)
        return camera_label_lookup[key]

    for row in train_rows:
        pid = safe_int(row.get("person_id"), default=-1)
        if pid >= 0:
            train_by_pid[pid].append(row)

    for row in val_rows:
        pid = safe_int(row.get("person_id"), default=-1)
        if pid >= 0:
            val_by_pid[pid].append(row)

    if not train_by_pid:
        raise ValueError("No valid train person_id found.")
    if not val_by_pid:
        raise ValueError("No valid val person_id found.")

    train_pid2label = {pid: idx for idx, pid in enumerate(sorted(train_by_pid.keys()))}

    train_list: list[tuple[str, int, int]] = []
    for pid in sorted(train_by_pid.keys()):
        for row in train_by_pid[pid]:
            img_path = normalize_path(str(row["image_path"]))
            camid = camera_label(row)
            train_list.append((img_path, train_pid2label[pid], camid))

    query_list: list[tuple[str, int, int]] = []
    gallery_list: list[tuple[str, int, int]] = []
    val_singletons = 0
    query_rows_by_source: dict[str, int] = defaultdict(int)
    gallery_rows_by_source: dict[str, int] = defaultdict(int)

    for pid in sorted(val_by_pid.keys()):
        items = val_by_pid[pid]
        items = sorted(items, key=lambda r: normalize_path(str(r["image_path"])).lower())
        items_by_camera: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in items:
            items_by_camera[row_real_camera_id(row)].append(row)

        if len(items) < 2 or len(items_by_camera) < 2:
            val_singletons += 1
            continue

        ordered_cameras = sorted(items_by_camera.keys())
        query_camera = ordered_cameras[0]
        gallery_cameras = ordered_cameras[1:]
        first = items_by_camera[query_camera][0]
        query_list.append((normalize_path(str(first["image_path"])), pid, camera_label(first)))
        query_rows_by_source[row_source_label(first)] += 1

        for camera_key in gallery_cameras:
            for row in items_by_camera[camera_key]:
                gallery_list.append((normalize_path(str(row["image_path"])), pid, camera_label(row)))
                gallery_rows_by_source[row_source_label(row)] += 1

    if not query_list:
        raise ValueError("No valid query set could be built from val.csv.")
    if not gallery_list:
        raise ValueError("No valid gallery set could be built from val.csv.")

    return {
        "train": train_list,
        "query": query_list,
        "gallery": gallery_list,
        "stats": {
            "train_rows": len(train_list),
            "query_rows": len(query_list),
            "gallery_rows": len(gallery_list),
            "train_ids": len(train_pid2label),
            "val_ids": len(val_by_pid),
            "val_singletons_skipped": val_singletons,
            "real_camera_ids_seen": len(camera_label_lookup),
            "query_rows_by_source": dict(sorted(query_rows_by_source.items())),
            "gallery_rows_by_source": dict(sorted(gallery_rows_by_source.items())),
        },
    }


def write_report(report_path: Path, payload: dict[str, object]) -> None:
    ensure_parent(report_path)
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def row_source_label(row: dict[str, str]) -> str:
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


def parse_eta_seconds(text: str) -> float | None:
    value = str(text or "").strip()
    if not value:
        return None
    try:
        parts = [int(item) for item in value.split(":")]
    except ValueError:
        return None
    if len(parts) == 3:
        hours, minutes, seconds = parts
    elif len(parts) == 2:
        hours = 0
        minutes, seconds = parts
    else:
        return None
    return float(hours * 3600 + minutes * 60 + seconds)


def format_eta_seconds(seconds: float | None) -> str:
    if seconds is None:
        return ""
    total = max(0, int(round(float(seconds))))
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    return f"{hours}:{minutes:02d}:{secs:02d}"


class TrainingProgressRecorder:
    """Parse torchreid stdout and persist machine-readable training progress."""

    def __init__(self, stream, *, metrics_jsonl: Path | None, live_status_json: Path | None):
        self.stream = stream
        self.metrics_jsonl = metrics_jsonl
        self.live_status_json = live_status_json
        self.buffer = ""
        self.last_train: dict[str, object] = {}
        self.pending_eval: dict[str, object] | None = None
        self.first_progress_unix: float | None = None
        self.first_progress_step: int | None = None
        self.prev_progress_unix: float | None = None
        self.prev_progress_step: int | None = None
        self.ema_seconds_per_step: float | None = None
        self.stable_eta_seconds: float | None = None
        self.last_eta_update_unix: float | None = None
        if self.metrics_jsonl:
            ensure_parent(self.metrics_jsonl)
        if self.live_status_json:
            ensure_parent(self.live_status_json)

    def write(self, text: str) -> int:
        self.buffer += text
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            output_line = self._handle_line(line.rstrip("\r"))
            self.stream.write(output_line + "\n")
        self.stream.flush()
        return len(text)

    def flush(self) -> None:
        if self.buffer:
            output_line = self._handle_line(self.buffer)
            self.stream.write(output_line)
            self.buffer = ""
        self.stream.flush()

    def isatty(self) -> bool:
        return bool(getattr(self.stream, "isatty", lambda: False)())

    def _handle_line(self, line: str) -> str:
        if not line:
            return line
        train_match = re.search(
            r"epoch: \[(\d+)/(\d+)\]\[(\d+)/(\d+)\].*?"
            r"time [0-9.]+ \(([0-9.]+)\).*?"
            r"data [0-9.]+ \(([0-9.]+)\).*?"
            r"(?:eta ([^\t]+)\t)?.*?"
            r"loss_t [0-9.]+ \(([0-9.]+)\).*?"
            r"loss_x [0-9.]+ \(([0-9.]+)\).*?"
            r"acc [0-9.]+ \(([0-9.]+)\).*?"
            r"lr ([0-9.eE+-]+)",
            line,
        )
        if train_match:
            now_unix = time.time()
            epoch = int(train_match.group(1))
            max_epoch = int(train_match.group(2))
            step = int(train_match.group(3))
            steps_per_epoch = int(train_match.group(4))
            global_step = max(0, (epoch - 1) * steps_per_epoch + step)
            total_steps = max(1, max_epoch * steps_per_epoch)
            raw_eta_text = train_match.group(7) or ""
            raw_eta_seconds = parse_eta_seconds(raw_eta_text)
            if self.first_progress_unix is None:
                self.first_progress_unix = now_unix
                self.first_progress_step = global_step
            if (
                self.prev_progress_unix is not None
                and self.prev_progress_step is not None
                and global_step > self.prev_progress_step
            ):
                delta_seconds = max(1e-6, now_unix - self.prev_progress_unix)
                delta_steps = max(1, global_step - self.prev_progress_step)
                current_seconds_per_step = delta_seconds / delta_steps
                if self.ema_seconds_per_step is None:
                    self.ema_seconds_per_step = current_seconds_per_step
                else:
                    self.ema_seconds_per_step = self.ema_seconds_per_step * 0.85 + current_seconds_per_step * 0.15
            self.prev_progress_unix = now_unix
            self.prev_progress_step = global_step

            remaining_steps = max(0, total_steps - global_step)
            stable_eta_seconds = raw_eta_seconds
            if self.first_progress_unix is not None and self.first_progress_step is not None and global_step > self.first_progress_step:
                elapsed = max(1e-6, now_unix - self.first_progress_unix)
                elapsed_steps = max(1, global_step - self.first_progress_step)
                global_seconds_per_step = elapsed / elapsed_steps
                if self.ema_seconds_per_step is None:
                    smoothed_seconds_per_step = global_seconds_per_step
                else:
                    smoothed_seconds_per_step = global_seconds_per_step * 0.7 + self.ema_seconds_per_step * 0.3
                stable_eta_seconds = remaining_steps * smoothed_seconds_per_step
            elif raw_eta_seconds is None:
                stable_eta_seconds = remaining_steps * float(train_match.group(5))

            if stable_eta_seconds is not None and self.stable_eta_seconds is not None and self.last_eta_update_unix is not None:
                elapsed_since_last_eta = max(0.0, now_unix - self.last_eta_update_unix)
                monotonic_upper = max(0.0, self.stable_eta_seconds - elapsed_since_last_eta)
                stable_eta_seconds = min(stable_eta_seconds, monotonic_upper)

            self.stable_eta_seconds = stable_eta_seconds
            self.last_eta_update_unix = now_unix
            stable_eta_text = format_eta_seconds(stable_eta_seconds)
            self.last_train = {
                "updated_at_unix": now_unix,
                "epoch": epoch,
                "max_epoch": max_epoch,
                "step": step,
                "steps_per_epoch": steps_per_epoch,
                "global_step": global_step,
                "total_steps": total_steps,
                "batch_time_avg": float(train_match.group(5)),
                "data_time_avg": float(train_match.group(6)),
                "eta": stable_eta_text,
                "eta_raw": raw_eta_text,
                "eta_seconds": stable_eta_seconds,
                "eta_raw_seconds": raw_eta_seconds,
                "seconds_per_step_ema": self.ema_seconds_per_step,
                "loss_t": float(train_match.group(8)),
                "loss_x": float(train_match.group(9)),
                "acc": float(train_match.group(10)),
                "lr": float(train_match.group(11)),
            }
            self._write_live_status()
            if raw_eta_text:
                return re.sub(r"eta [^\t]+\t", f"eta {stable_eta_text}\t", line, count=1)
            return line

        map_match = re.search(r"mAP:\s*([0-9.]+)%", line)
        if map_match:
            epoch = int(self.last_train.get("epoch", 0) or 0)
            self.pending_eval = {
                "updated_at_unix": time.time(),
                "source": "aggregate",
                "epoch": epoch,
                "mAP": float(map_match.group(1)),
                "loss_t": self.last_train.get("loss_t"),
                "loss_x": self.last_train.get("loss_x"),
                "acc": self.last_train.get("acc"),
                "lr": self.last_train.get("lr"),
                "checkpoint_path": "",
            }
            self._write_live_status()
            return line

        rank_match = re.search(r"Rank-(\d+)\s*:\s*([0-9.]+)%", line)
        if rank_match and self.pending_eval is not None:
            self.pending_eval[f"Rank-{rank_match.group(1)}"] = float(rank_match.group(2))
            self._write_live_status()
            return line

        ckpt_match = re.search(r'Checkpoint saved to "([^"]+)"', line)
        if ckpt_match and self.pending_eval is not None:
            self.pending_eval["checkpoint_path"] = ckpt_match.group(1)
            self._append_metric(self.pending_eval)
            self.pending_eval = None
            self._write_live_status()
        return line

    def _append_metric(self, row: dict[str, object]) -> None:
        if not self.metrics_jsonl:
            return
        with self.metrics_jsonl.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _write_live_status(self) -> None:
        if not self.live_status_json:
            return
        payload = {
            "updated_at_unix": time.time(),
            "train": self.last_train,
            "pending_eval": self.pending_eval,
        }
        self.live_status_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_partial_checkpoint(model, checkpoint_path: Path, torch_module) -> dict[str, object]:
    """Load trusted local checkpoint weights while skipping incompatible heads.

    Torchreid 0.2.5 still calls torch.load without overriding the PyTorch 2.6+
    weights_only default. These checkpoints are produced locally by this project,
    so this helper explicitly opts into full checkpoint loading and then only
    copies state_dict entries that match the current model shapes.
    """
    checkpoint = safe_torch_load(str(checkpoint_path), map_location="cpu")
    if isinstance(checkpoint, dict):
        state_dict = (
            checkpoint.get("state_dict")
            or checkpoint.get("model_state_dict")
            or checkpoint.get("model")
            or checkpoint
        )
    else:
        raise ValueError(f"unsupported checkpoint object type: {type(checkpoint)!r}")

    current = model.state_dict()
    matched = {}
    skipped = []
    for key, value in state_dict.items():
        clean_key = key[7:] if isinstance(key, str) and key.startswith("module.") else key
        if clean_key in current and tuple(current[clean_key].shape) == tuple(value.shape):
            matched[clean_key] = value
        else:
            skipped.append(clean_key)

    missing = sorted(set(current.keys()) - set(matched.keys()))
    model.load_state_dict(matched, strict=False)
    return {
        "checkpoint_path": str(checkpoint_path),
        "loaded_keys": len(matched),
        "skipped_keys": len(skipped),
        "missing_after_partial_load": len(missing),
        "skipped_key_examples": skipped[:20],
        "missing_key_examples": missing[:20],
    }


def load_training_resume_checkpoint(model, optimizer, scheduler, checkpoint_path: Path, torch_module) -> dict[str, object]:
    checkpoint = safe_torch_load(str(checkpoint_path), map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError(f"unsupported checkpoint object type: {type(checkpoint)!r}")
    required = ["state_dict", "optimizer", "scheduler", "epoch"]
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise ValueError(f"resume checkpoint missing keys: {missing}")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    model_device = next(model.parameters()).device
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch_module.is_tensor(value):
                state[key] = value.to(model_device)
    scheduler.load_state_dict(checkpoint["scheduler"])
    return {
        "checkpoint_path": str(checkpoint_path),
        "epoch": int(checkpoint["epoch"]),
        "rank1": float(checkpoint["rank1"]) if "rank1" in checkpoint else None,
        "optimizer_loaded": True,
        "scheduler_loaded": True,
    }



# _TOPLEVEL_ORCHARD_REID_MVP_PATCH
try:
    from torchreid.reid.data.datasets.dataset import ImageDataset as _TopLevelImageDataset
except Exception:
    class _TopLevelImageDataset:
        def __init__(self, *args, **kwargs):
            raise RuntimeError('ImageDataset unavailable before torchreid init')

class OrchardReIDMVP(_TopLevelImageDataset):
    dataset_dir = 'orchard_reid_mvp'

    def __init__(self, root='', **kwargs):
        train = DATASET_CONTEXT['train']
        query = DATASET_CONTEXT['query']
        gallery = DATASET_CONTEXT['gallery']
        super().__init__(train, query, gallery, **kwargs)

def main() -> int:
    args = parse_args()
    configure_logging(args.verbose)

    train_csv = Path(args.train_csv).resolve()
    val_csv = Path(args.val_csv).resolve()
    save_dir = Path(args.save_dir).resolve()
    report_json = Path(args.report_json).resolve()

    report: dict[str, object] = {
        "status": "started",
        "train_csv": str(train_csv),
        "val_csv": str(val_csv),
        "save_dir": str(save_dir),
        "report_json": str(report_json),
        "model_name": args.model_name,
        "ranks": parse_ranks(args.ranks),
        "init_checkpoint": str(Path(args.init_checkpoint).resolve()) if args.init_checkpoint else "",
        "resume_checkpoint": str(Path(args.resume_checkpoint).resolve()) if args.resume_checkpoint else "",
        "metrics_jsonl": str(Path(args.metrics_jsonl).resolve()) if args.metrics_jsonl else "",
        "live_status_json": str(Path(args.live_status_json).resolve()) if args.live_status_json else "",
        "skip_engine_eval": bool(args.skip_engine_eval),
        "engine": args.engine,
        "optimizer": args.optimizer,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "lr_scheduler": args.lr_scheduler,
        "stepsize": args.stepsize,
        "gamma": args.gamma,
        "train_sampler": args.train_sampler,
        "num_instances": args.num_instances,
        "disable_pin_memory": args.disable_pin_memory,
        "persistent_workers": args.persistent_workers,
        "prefetch_factor": args.prefetch_factor,
        "dry_run": args.dry_run,
        "torch_available": False,
        "torchreid_available": False,
        "model_built": False,
        "datamanager_built": False,
        "engine_built": False,
    }

    try:
        if args.init_checkpoint and args.resume_checkpoint:
            raise ValueError("--init-checkpoint and --resume-checkpoint are mutually exclusive")
        train_rows = load_csv_rows(train_csv)
        val_rows = load_csv_rows(val_csv)
        guardrail_report, guardrail_failures = build_guardrail_report(train_rows, val_rows)
        report.update(guardrail_report)
        if guardrail_failures:
            raise ValueError("dataset guardrail failed: " + "; ".join(guardrail_failures))

        split_pack = build_reid_splits(train_rows, val_rows)
        report.update(split_pack["stats"])

        import torch
        report["torch_available"] = True
        report["torch_version"] = torch.__version__
        if args.disable_pin_memory or args.persistent_workers or args.prefetch_factor > 0:
            patch_dataloader_runtime(
                torch,
                disable_pin_memory=args.disable_pin_memory,
                persistent_workers=args.persistent_workers,
                prefetch_factor=args.prefetch_factor,
            )
            report["dataloader_runtime_patch_enabled"] = True
        else:
            report["dataloader_runtime_patch_enabled"] = False
        report["pin_memory_forced_disabled"] = bool(args.disable_pin_memory)
        report["persistent_workers_forced"] = bool(args.persistent_workers)
        report["prefetch_factor_override"] = int(args.prefetch_factor)
        report["cuda_available"] = bool(torch.cuda.is_available())
        report["cuda_device_count"] = int(torch.cuda.device_count())

        use_gpu = bool(torch.cuda.is_available() and args.device.lower().startswith("cuda"))
        report["use_gpu"] = use_gpu
        if use_gpu:
            report["cuda_device_name"] = torch.cuda.get_device_name(0)

        import torchreid
        report["torchreid_available"] = True
        report["torchreid_version"] = getattr(torchreid, "__version__", "unknown")


        DATASET_CONTEXT["train"] = split_pack["train"]
        DATASET_CONTEXT["query"] = split_pack["query"]
        DATASET_CONTEXT["gallery"] = split_pack["gallery"]

        dataset_name = "orchard_reid_mvp"
        try:
            torchreid.data.register_image_dataset(dataset_name, OrchardReIDMVP)
        except ValueError:
            pass

        datamanager = torchreid.data.ImageDataManager(
            root=".",
            sources=dataset_name,
            targets=dataset_name,
            height=args.height,
            width=args.width,
            batch_size_train=args.batch_size_train,
            batch_size_test=args.batch_size_test,
            workers=args.workers,
            transforms=["random_flip", "color_jitter"],
            use_gpu=use_gpu,
            train_sampler=args.train_sampler,
            num_instances=args.num_instances,
        )
        report["datamanager_built"] = True
        report["num_train_pids"] = int(datamanager.num_train_pids)
        report["num_train_cams"] = int(datamanager.num_train_cams)

        model = torchreid.models.build_model(
            name=args.model_name,
            num_classes=datamanager.num_train_pids,
            loss="triplet" if args.engine == "triplet" else "softmax",
            pretrained=True,
        )
        if args.init_checkpoint:
            init_checkpoint = Path(args.init_checkpoint).resolve()
            if not init_checkpoint.exists():
                raise FileNotFoundError(f"init checkpoint not found: {init_checkpoint}")
            LOGGER.info("Loading init checkpoint before training: %s", init_checkpoint)
            report["init_checkpoint_load_report"] = load_partial_checkpoint(model, init_checkpoint, torch)
            report["init_checkpoint_loaded"] = True
        if use_gpu:
            model = model.cuda()
        report["model_built"] = True

        optimizer = torchreid.optim.build_optimizer(
            model,
            optim=args.optimizer,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        scheduler = torchreid.optim.build_lr_scheduler(
            optimizer,
            lr_scheduler=args.lr_scheduler,
            stepsize=parse_stepsize(args.stepsize, args.max_epoch, args.lr_scheduler),
            gamma=args.gamma,
            max_epoch=args.max_epoch,
        )
        start_epoch = 0
        if args.resume_checkpoint:
            resume_checkpoint = Path(args.resume_checkpoint).resolve()
            if not resume_checkpoint.exists():
                raise FileNotFoundError(f"resume checkpoint not found: {resume_checkpoint}")
            LOGGER.info("Resuming full training state from checkpoint: %s", resume_checkpoint)
            resume_report = load_training_resume_checkpoint(model, optimizer, scheduler, resume_checkpoint, torch)
            report["resume_checkpoint_load_report"] = resume_report
            start_epoch = int(resume_report["epoch"])

        if args.engine == "triplet":
            engine = torchreid.engine.ImageTripletEngine(
                datamanager,
                model,
                optimizer=optimizer,
                margin=args.margin,
                weight_t=args.weight_t,
                weight_x=args.weight_x,
                scheduler=scheduler,
                use_gpu=use_gpu,
                label_smooth=True,
            )
        else:
            engine = torchreid.engine.ImageSoftmaxEngine(
                datamanager,
                model,
                optimizer=optimizer,
                scheduler=scheduler,
                use_gpu=use_gpu,
                label_smooth=True,
            )
        report["engine_built"] = True

        if args.dry_run:
            report["status"] = "dry_run_ok"
            write_report(report_json, report)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0

        if args.skip_engine_eval:
            def _skip_engine_test(*_args, **_kwargs):
                print("=> Skipping torchreid Engine.test; checkpoint will be evaluated by external gates.")
                return 0.0

            engine.test = _skip_engine_test

        save_dir.mkdir(parents=True, exist_ok=True)
        original_stdout = sys.stdout
        recorder = None
        if args.metrics_jsonl or args.live_status_json:
            recorder = TrainingProgressRecorder(
                original_stdout,
                metrics_jsonl=Path(args.metrics_jsonl).resolve() if args.metrics_jsonl else None,
                live_status_json=Path(args.live_status_json).resolve() if args.live_status_json else None,
            )
            sys.stdout = recorder
        try:
            engine.run(
                save_dir=str(save_dir),
                max_epoch=args.max_epoch,
                start_epoch=start_epoch,
                eval_freq=args.eval_freq,
                print_freq=10,
                ranks=parse_ranks(args.ranks),
                test_only=False,
            )
        finally:
            if recorder is not None:
                recorder.flush()
                sys.stdout = original_stdout
        report["status"] = "train_run_finished"
        write_report(report_json, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        report["traceback"] = traceback.format_exc()
        write_report(report_json, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
