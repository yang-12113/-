import argparse
import json
import math
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

try:
    from .reid_backend import OSNetCheckpointBackend
    from .utils import crop_xyxy
except ImportError:
    from reid_backend import OSNetCheckpointBackend
    from utils import crop_xyxy


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNTIME_CONFIG = Path(__file__).resolve().with_name("runtime_checkpoint_config.json")
DEFAULT_MARS_ROOT = PROJECT_ROOT / "reid" / "external_data" / "mars"
DEFAULT_MARKET_ROOT = PROJECT_ROOT / "reid" / "external_data" / "market1501" / "Market-1501-v15.09.15"
DEFAULT_OUT_JSON = PROJECT_ROOT / "docs" / "reid_phase_a_baseline_report_20260425.json"
DEFAULT_OUT_MD = PROJECT_ROOT / "docs" / "reid_phase_a_baseline_report_20260425.md"


@dataclass(frozen=True)
class ImageSample:
    path: str
    pid: str
    cam: str
    source: str


def _read_json(path):
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return json.loads(Path(path).read_text(encoding=enc))
        except Exception:
            continue
    raise RuntimeError(f"failed to read json: {path}")


def _read_jsonl(path):
    rows = []
    p = Path(path)
    if not p.exists():
        return rows
    with p.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _stats(values):
    vals = np.asarray([v for v in values if v is not None and math.isfinite(float(v))], dtype=np.float64)
    if vals.size == 0:
        return {"count": 0}
    return {
        "count": int(vals.size),
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "min": float(vals.min()),
        "p05": float(np.percentile(vals, 5)),
        "p25": float(np.percentile(vals, 25)),
        "p50": float(np.percentile(vals, 50)),
        "p75": float(np.percentile(vals, 75)),
        "p95": float(np.percentile(vals, 95)),
        "max": float(vals.max()),
    }


def _parse_market_name(path):
    name = Path(path).name
    m = re.match(r"(?P<pid>-?\d+)_c(?P<cam>\d+)", name)
    if not m:
        return None
    pid = m.group("pid")
    if pid in {"-1", "0000"}:
        return None
    return pid, f"c{m.group('cam')}"


def _parse_mars_name(path):
    name = Path(path).name
    m = re.match(r"(?P<pid>-?\d+)C(?P<cam>\d+)", name, flags=re.IGNORECASE)
    if not m:
        return None
    pid = m.group("pid")
    if pid in {"00-1", "0000", "-1"}:
        return None
    return pid, f"c{m.group('cam')}"


def _sample_market(market_root, max_pids, gallery_per_pid, seed):
    root = Path(market_root)
    query_dir = root / "query"
    gallery_dir = root / "bounding_box_test"
    rng = random.Random(seed)

    query_by_pid = defaultdict(list)
    gallery_by_pid = defaultdict(list)
    for p in query_dir.glob("*.jpg"):
        parsed = _parse_market_name(p)
        if parsed:
            pid, cam = parsed
            query_by_pid[pid].append(ImageSample(str(p), pid, cam, "market1501_query"))
    for p in gallery_dir.glob("*.jpg"):
        parsed = _parse_market_name(p)
        if parsed:
            pid, cam = parsed
            gallery_by_pid[pid].append(ImageSample(str(p), pid, cam, "market1501_gallery"))

    eligible = []
    for pid, queries in query_by_pid.items():
        gallery = gallery_by_pid.get(pid, [])
        if any(g.cam != q.cam for q in queries for g in gallery):
            eligible.append(pid)
    eligible = sorted(eligible)
    rng.shuffle(eligible)
    selected = sorted(eligible[:max_pids])

    queries = []
    galleries = []
    for pid in selected:
        qs = sorted(query_by_pid[pid], key=lambda x: x.path)
        query = qs[0]
        queries.append(query)
        same_pid_gallery = sorted(gallery_by_pid[pid], key=lambda x: (x.cam == query.cam, x.path))
        galleries.extend(same_pid_gallery[:gallery_per_pid])

    # Add hard negatives from the same selected pool.
    for pid in selected:
        negs = sorted(gallery_by_pid[pid], key=lambda x: x.path)
        if len(negs) > gallery_per_pid:
            galleries.extend(negs[gallery_per_pid : gallery_per_pid + 1])

    return queries, galleries, {"eligible_pids": len(eligible), "selected_pids": len(selected)}


def _sample_mars(mars_root, max_pids, images_per_pid, seed):
    root = Path(mars_root)
    test_root = root / "bbox_test"
    rng = random.Random(seed)
    pid_dirs = [p for p in test_root.iterdir() if p.is_dir() and p.name not in {"0000", "00-1", "-1"}]

    by_pid = {}
    for pid_dir in pid_dirs:
        samples = []
        cams = set()
        # Read only a bounded prefix per identity to avoid full-million-image traversal.
        for img in pid_dir.glob("*.jpg"):
            parsed = _parse_mars_name(img)
            if not parsed:
                continue
            pid, cam = parsed
            samples.append(ImageSample(str(img), pid, cam, "mars_bbox_test"))
            cams.add(cam)
            if len(samples) >= max(images_per_pid * 6, 24):
                break
        if len(cams) >= 2 and len(samples) >= 2:
            by_pid[pid_dir.name] = samples

    eligible = sorted(by_pid.keys())
    rng.shuffle(eligible)
    selected = sorted(eligible[:max_pids])

    queries = []
    galleries = []
    for pid in selected:
        samples = sorted(by_pid[pid], key=lambda x: x.path)
        cam_groups = defaultdict(list)
        for s in samples:
            cam_groups[s.cam].append(s)
        query_cam = sorted(cam_groups.keys())[0]
        query = cam_groups[query_cam][0]
        queries.append(query)
        gallery = []
        for cam in sorted(cam_groups.keys()):
            if cam == query_cam:
                continue
            gallery.extend(cam_groups[cam][: max(1, images_per_pid // max(1, len(cam_groups) - 1))])
        if not gallery:
            gallery = [s for s in samples if s.path != query.path][:images_per_pid]
        galleries.extend(gallery[:images_per_pid])

    # Add one negative per selected identity from its non-query images.
    for pid in selected:
        samples = [s for s in by_pid[pid] if s.path not in {q.path for q in queries}]
        if samples:
            galleries.append(sorted(samples, key=lambda x: x.path)[0])

    return queries, galleries, {"eligible_pids": len(eligible), "selected_pids": len(selected)}


def _load_images_as_bgr(samples):
    crops = []
    valid_samples = []
    for sample in samples:
        img = cv2.imread(sample.path, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            continue
        crops.append(img)
        valid_samples.append(sample)
    return valid_samples, crops


def _infer_samples(backend, samples, batch_size):
    valid_samples, crops = _load_images_as_bgr(samples)
    if not crops:
        return valid_samples, np.zeros((0, 512), dtype=np.float32)
    feats = []
    for i in range(0, len(crops), batch_size):
        feats.append(backend.infer(crops[i : i + batch_size]))
    return valid_samples, np.vstack(feats)


def _compute_retrieval_metrics(query_samples, query_feats, gallery_samples, gallery_feats):
    rank1 = []
    aps = []
    positive_counts = []
    top1_scores = []
    top1_positive_scores = []
    top1_negative_scores = []

    for qi, q in enumerate(query_samples):
        sims = gallery_feats @ query_feats[qi]
        valid = []
        labels = []
        for gi, g in enumerate(gallery_samples):
            if g.path == q.path:
                continue
            # Standard ReID ignores same identity and same camera matches.
            if g.pid == q.pid and g.cam == q.cam:
                continue
            valid.append((gi, float(sims[gi])))
            labels.append(g.pid == q.pid)
        if not valid or not any(labels):
            continue
        order = sorted(range(len(valid)), key=lambda i: valid[i][1], reverse=True)
        ordered_labels = [labels[i] for i in order]
        ordered_scores = [valid[i][1] for i in order]
        rank1.append(1.0 if ordered_labels[0] else 0.0)
        top1_scores.append(ordered_scores[0])
        if ordered_labels[0]:
            top1_positive_scores.append(ordered_scores[0])
        else:
            top1_negative_scores.append(ordered_scores[0])
        hits = 0
        precisions = []
        for rank, is_pos in enumerate(ordered_labels, start=1):
            if is_pos:
                hits += 1
                precisions.append(hits / rank)
        aps.append(float(np.mean(precisions)) if precisions else 0.0)
        positive_counts.append(sum(ordered_labels))

    return {
        "num_queries_with_positive": len(aps),
        "rank1": float(np.mean(rank1)) if rank1 else None,
        "mAP": float(np.mean(aps)) if aps else None,
        "positive_count_per_query": _stats(positive_counts),
        "top1_score": _stats(top1_scores),
        "top1_positive_score": _stats(top1_positive_scores),
        "top1_negative_score": _stats(top1_negative_scores),
    }


def _evaluate_dataset(backend, name, queries, galleries, meta, batch_size):
    query_samples, query_feats = _infer_samples(backend, queries, batch_size)
    gallery_samples, gallery_feats = _infer_samples(backend, galleries, batch_size)
    metrics = _compute_retrieval_metrics(query_samples, query_feats, gallery_samples, gallery_feats)
    norm_values = []
    if len(query_feats):
        norm_values.extend(np.linalg.norm(query_feats, axis=1).tolist())
    if len(gallery_feats):
        norm_values.extend(np.linalg.norm(gallery_feats, axis=1).tolist())
    return {
        "name": name,
        "sampling_meta": meta,
        "num_query_images": len(query_samples),
        "num_gallery_images": len(gallery_samples),
        "embedding_dim": int(query_feats.shape[1]) if len(query_feats) else (int(gallery_feats.shape[1]) if len(gallery_feats) else None),
        "embedding_norm": _stats(norm_values),
        "retrieval": metrics,
        "note": "sampled sanity check, not official full-dataset benchmark",
    }


def _resolve_default_orchard_dirs():
    candidates = [
        PROJECT_ROOT / "reid" / "runtime" / "results" / "mp4_detector_test_reid_bytetrack_bridge_prediction_v1",
        PROJECT_ROOT
        / "reid"
        / "runtime"
        / "results"
        / "white_clothes_dataset_20260424"
        / "runtime_results"
        / "a1dd599e6852fca89e0102959620048d_bytetrack_reid_black_female_target_hypothesis_v5",
    ]
    return [p for p in candidates if p.exists()]


def _sample_orchard_records(result_dir, samples_per_identity):
    identity_path = Path(result_dir) / "identity_tracks.jsonl"
    summary_path = Path(result_dir) / "run_summary.json"
    if not identity_path.exists() or not summary_path.exists():
        return None
    summary = _read_json(summary_path)
    video_path = Path(summary.get("video_path", ""))
    rows = _read_jsonl(identity_path)
    by_identity = defaultdict(list)
    for r in rows:
        iid = r.get("identity_id")
        bbox = r.get("bbox_xyxy")
        if iid is None or not bbox:
            continue
        by_identity[int(iid)].append(r)
    sampled = []
    for iid, records in sorted(by_identity.items()):
        records = sorted(records, key=lambda x: int(x.get("frame_index", 0)))
        if not records:
            continue
        if len(records) <= samples_per_identity:
            chosen = records
        else:
            idxs = np.linspace(0, len(records) - 1, samples_per_identity).round().astype(int).tolist()
            chosen = [records[i] for i in idxs]
        for r in chosen:
            sampled.append(r)
    return {
        "result_dir": str(result_dir),
        "video_path": str(video_path),
        "summary": summary,
        "records": sampled,
        "identity_record_counts": {str(k): len(v) for k, v in sorted(by_identity.items())},
    }


def _load_orchard_crops(video_path, records):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], []
    samples = []
    crops = []
    for r in sorted(records, key=lambda x: int(x.get("frame_index", 0))):
        frame_index = int(r.get("frame_index", 0))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        crop = crop_xyxy(frame, r.get("bbox_xyxy"), pad=0.10)
        if crop is None:
            continue
        samples.append(
            ImageSample(
                path=f"{video_path}#frame={frame_index}#identity={r.get('identity_id')}#track={r.get('track_id')}",
                pid=str(r.get("identity_id")),
                cam="orchard_runtime",
                source="orchard_runtime_crop",
            )
        )
        crops.append(crop)
    cap.release()
    return samples, crops


def _pairwise_distribution(samples, feats):
    if len(samples) < 2:
        return {"num_samples": len(samples)}
    sims = feats @ feats.T
    same = []
    diff = []
    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            if samples[i].pid == samples[j].pid:
                same.append(float(sims[i, j]))
            else:
                diff.append(float(sims[i, j]))
    return {
        "num_samples": len(samples),
        "num_identities": len({s.pid for s in samples}),
        "same_identity_similarity": _stats(same),
        "different_identity_similarity": _stats(diff),
        "same_minus_diff_mean": (
            float(np.mean(same) - np.mean(diff)) if len(same) > 0 and len(diff) > 0 else None
        ),
        "note": "orchard identities are runtime-assigned, not human ground truth",
    }


def _evaluate_orchard_result(backend, result_dir, samples_per_identity, batch_size):
    bundle = _sample_orchard_records(result_dir, samples_per_identity)
    if bundle is None:
        return {"result_dir": str(result_dir), "error": "missing run_summary.json or identity_tracks.jsonl"}
    video_path = Path(bundle["video_path"])
    if not video_path.exists():
        return {"result_dir": str(result_dir), "video_path": str(video_path), "error": "video path missing"}
    samples, crops = _load_orchard_crops(video_path, bundle["records"])
    if not crops:
        return {"result_dir": str(result_dir), "video_path": str(video_path), "error": "no valid crops"}
    feats = []
    for i in range(0, len(crops), batch_size):
        feats.append(backend.infer(crops[i : i + batch_size]))
    feats = np.vstack(feats)
    norm_stats = _stats(np.linalg.norm(feats, axis=1).tolist())
    dist = _pairwise_distribution(samples, feats)
    return {
        "result_dir": str(result_dir),
        "video_path": str(video_path),
        "runtime_summary": {
            "num_frames": bundle["summary"].get("num_frames"),
            "num_visible_frames": bundle["summary"].get("num_visible_frames"),
            "num_uncertain_frames": bundle["summary"].get("num_uncertain_frames"),
            "num_lost_frames": bundle["summary"].get("num_lost_frames"),
            "target_identity_id": bundle["summary"].get("target_identity_id"),
        },
        "identity_record_counts": bundle["identity_record_counts"],
        "num_sampled_crops": len(samples),
        "embedding_dim": int(feats.shape[1]),
        "embedding_norm": norm_stats,
        "similarity_distribution": dist,
    }


def _write_markdown(report, out_md):
    lines = []
    lines.append("# ReID Phase A Baseline Report")
    lines.append("")
    lines.append("This is a no-training sampled sanity report. It is not an official full-dataset benchmark.")
    lines.append("")
    lines.append("## Backend")
    backend = report["backend"]
    for key, value in backend.items():
        lines.append(f"- `{key}`: `{value}`")
    lines.append("")
    lines.append("## Public ReID Dataset Sanity")
    for item in report["public_reid_sanity"]:
        r = item.get("retrieval", {})
        lines.append(f"### {item['name']}")
        lines.append(f"- query images: `{item.get('num_query_images')}`")
        lines.append(f"- gallery images: `{item.get('num_gallery_images')}`")
        lines.append(f"- embedding dim: `{item.get('embedding_dim')}`")
        lines.append(f"- embedding norm mean: `{item.get('embedding_norm', {}).get('mean')}`")
        lines.append(f"- sampled Rank-1: `{r.get('rank1')}`")
        lines.append(f"- sampled mAP: `{r.get('mAP')}`")
        lines.append(f"- note: {item.get('note')}")
        lines.append("")
    lines.append("## Orchard Runtime Crop Similarity")
    for item in report["orchard_crop_similarity"]:
        lines.append(f"### `{item.get('result_dir')}`")
        if item.get("error"):
            lines.append(f"- error: `{item['error']}`")
            lines.append("")
            continue
        sim = item.get("similarity_distribution", {})
        same = sim.get("same_identity_similarity", {})
        diff = sim.get("different_identity_similarity", {})
        lines.append(f"- sampled crops: `{item.get('num_sampled_crops')}`")
        lines.append(f"- runtime summary: `{item.get('runtime_summary')}`")
        lines.append(f"- same-identity mean similarity: `{same.get('mean')}`")
        lines.append(f"- different-identity mean similarity: `{diff.get('mean')}`")
        lines.append(f"- same-minus-diff mean: `{sim.get('same_minus_diff_mean')}`")
        lines.append("- note: orchard identities are runtime-assigned, not human ground truth.")
        lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append("- If public ReID sampled Rank-1/mAP is reasonable and embedding norm is ~1, the backend/checkpoint path is basically functional.")
    lines.append("- If orchard same-vs-different separation is weak, this supports a domain/crop/identity-management issue rather than a broken embedding dimension.")
    lines.append("- This report does not replace human identity-labeled orchard ReID validation.")
    Path(out_md).write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime-config", default=str(DEFAULT_RUNTIME_CONFIG))
    ap.add_argument("--mars-root", default=str(DEFAULT_MARS_ROOT))
    ap.add_argument("--market-root", default=str(DEFAULT_MARKET_ROOT))
    ap.add_argument("--max-pids", type=int, default=32)
    ap.add_argument("--gallery-per-pid", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20260425)
    ap.add_argument("--orchard-result-dir", action="append", default=[])
    ap.add_argument("--orchard-samples-per-identity", type=int, default=8)
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    args = ap.parse_args()

    backend = OSNetCheckpointBackend(runtime_cfg_path=args.runtime_config)
    report = {
        "backend": {
            "runtime_config": str(Path(args.runtime_config).resolve()),
            "model_name": backend.model_name,
            "checkpoint_path": str(backend.ckpt_path),
            "device": backend.device,
            "height": backend.height,
            "width": backend.width,
            "num_classes": backend.num_classes,
            "model_training": bool(backend.model.training),
        },
        "public_reid_sanity": [],
        "orchard_crop_similarity": [],
    }

    market_root = Path(args.market_root)
    if market_root.exists():
        q, g, meta = _sample_market(market_root, args.max_pids, args.gallery_per_pid, args.seed)
        report["public_reid_sanity"].append(
            _evaluate_dataset(backend, "Market-1501 sampled query/gallery", q, g, meta, args.batch_size)
        )
    else:
        report["public_reid_sanity"].append({"name": "Market-1501", "error": f"missing: {market_root}"})

    mars_root = Path(args.mars_root)
    if mars_root.exists():
        q, g, meta = _sample_mars(mars_root, args.max_pids, args.gallery_per_pid, args.seed)
        report["public_reid_sanity"].append(
            _evaluate_dataset(backend, "MARS sampled bbox_test", q, g, meta, args.batch_size)
        )
    else:
        report["public_reid_sanity"].append({"name": "MARS", "error": f"missing: {mars_root}"})

    orchard_dirs = [Path(p) for p in args.orchard_result_dir] if args.orchard_result_dir else _resolve_default_orchard_dirs()
    for result_dir in orchard_dirs:
        report["orchard_crop_similarity"].append(
            _evaluate_orchard_result(backend, result_dir, args.orchard_samples_per_identity, args.batch_size)
        )

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_markdown(report, args.out_md)
    print(f"wrote_json={out_json}")
    print(f"wrote_md={args.out_md}")


if __name__ == "__main__":
    main()
