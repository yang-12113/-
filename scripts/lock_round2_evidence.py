from __future__ import annotations
import csv
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"D:\orchard_farmer_group1")
HANDOFF = ROOT / "docs" / "handoff"

OUT_JSON = HANDOFF / "reid_round2_evidence_lock_2026-04-22.json"
OUT_MD = HANDOFF / "reid_round2_evidence_lock_2026-04-22.md"
OUT_CSV = HANDOFF / "reid_round2_crop_registry_2026-04-22.csv"

ROUND2 = {
    "round2_orchard_v2": ROOT / "reid" / "round2_orchard_v2",
    "round2_dense_v1": ROOT / "reid" / "round2_dense_v1",
    "round2_car_v1": ROOT / "reid" / "round2_car_v1",
    "round2_combined_review_v2": ROOT / "reid" / "round2_combined_review_v2",
    "round2_cluster_dedup": ROOT / "reid" / "round2_cluster_dedup",
}

GENERATOR_STATUS = "generator_not_found_yet"


def read_text(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except Exception:
            pass
    return path.read_text(encoding="utf-8", errors="ignore")


def read_json(path: Path):
    return json.loads(read_text(path))


def read_csv_rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def unique_count(rows, key):
    vals = []
    for r in rows:
        v = r.get(key)
        if v not in (None, ""):
            vals.append(v)
    return len(set(vals))


def head_rows(rows, n=5):
    return rows[:n]


def build_crop_registry():
    registry = []

    # orchard
    orchard_manifest = ROUND2["round2_orchard_v2"] / "cluster_manifest.csv"
    if orchard_manifest.exists():
        rows = read_csv_rows(orchard_manifest)
        for r in rows:
            registry.append({
                "source_bucket": "orchard_video",
                "asset_dir": "round2_orchard_v2",
                "img_path": r.get("img_path"),
                "source_frame": "",
                "frame_index": r.get("frame_index"),
                "det_index": r.get("det_index"),
                "score": r.get("score"),
                "cluster_id": r.get("cluster_id"),
                "bbox_xyxy": r.get("bbox_xyxy"),
                "evidence_level": "manifest_row",
                "generator_status": GENERATOR_STATUS,
            })

    # dense
    dense_manifest = ROUND2["round2_dense_v1"] / "cluster_manifest.csv"
    if dense_manifest.exists():
        rows = read_csv_rows(dense_manifest)
        for r in rows:
            registry.append({
                "source_bucket": "frames_dense",
                "asset_dir": "round2_dense_v1",
                "img_path": r.get("img_path"),
                "source_frame": r.get("source_frame"),
                "frame_index": "",
                "det_index": r.get("det_index"),
                "score": r.get("score"),
                "cluster_id": r.get("cluster_id"),
                "bbox_xyxy": r.get("bbox_xyxy"),
                "evidence_level": "manifest_row",
                "generator_status": GENERATOR_STATUS,
            })

    # car
    car_manifest = ROUND2["round2_car_v1"] / "cluster_manifest.csv"
    if car_manifest.exists():
        rows = read_csv_rows(car_manifest)
        for r in rows:
            registry.append({
                "source_bucket": "car_video",
                "asset_dir": "round2_car_v1",
                "img_path": r.get("img_path"),
                "source_frame": "",
                "frame_index": r.get("frame_index"),
                "det_index": r.get("det_index"),
                "score": r.get("score"),
                "cluster_id": r.get("cluster_id"),
                "bbox_xyxy": r.get("bbox_xyxy"),
                "evidence_level": "manifest_row",
                "generator_status": GENERATOR_STATUS,
            })

    return registry


def summarize_orchard():
    d = ROUND2["round2_orchard_v2"]
    manifest = d / "cluster_manifest.csv"
    summary = d / "cluster_summary.json"
    payload = {
        "dir_exists": d.exists(),
        "generator_status": GENERATOR_STATUS,
        "evidence_files": [],
        "upstream_inference": [
            "cluster_manifest.csv exists; crop rows are present, but no confirmed generator script is locked yet"
        ],
    }
    if manifest.exists():
        rows = read_csv_rows(manifest)
        payload["evidence_files"].append(str(manifest))
        payload["manifest_rows"] = len(rows)
        payload["cluster_count"] = unique_count(rows, "cluster_id")
        payload["manifest_head"] = head_rows(rows, 5)
    if summary.exists():
        payload["evidence_files"].append(str(summary))
    return payload


def summarize_dense():
    d = ROUND2["round2_dense_v1"]
    manifest = d / "cluster_manifest.csv"
    summary = d / "cluster_summary.json"
    payload = {
        "dir_exists": d.exists(),
        "generator_status": GENERATOR_STATUS,
        "evidence_files": [],
        "upstream_inference": [],
    }
    if manifest.exists():
        rows = read_csv_rows(manifest)
        payload["evidence_files"].append(str(manifest))
        payload["manifest_rows"] = len(rows)
        payload["cluster_count"] = unique_count(rows, "cluster_id")
        payload["manifest_head"] = head_rows(rows, 5)
        src_frames = [r.get("source_frame", "") for r in rows]
        if any(r"raw\orchard_mining\frames_dense" in (s or "").replace("/", "\\") for s in src_frames):
            payload["upstream_inference"].append(r"upstream raw source includes raw\orchard_mining\frames_dense")
        if any("output_f" in (s or "") for s in src_frames):
            payload["upstream_inference"].append("dense manifest rows reference output_f*.jpg style mined frame names")
    if summary.exists():
        payload["evidence_files"].append(str(summary))
    return payload


def summarize_car():
    d = ROUND2["round2_car_v1"]
    manifest = d / "cluster_manifest.csv"
    summary = d / "cluster_summary.json"
    payload = {
        "dir_exists": d.exists(),
        "generator_status": GENERATOR_STATUS,
        "evidence_files": [],
        "upstream_inference": [
            "cluster_manifest.csv exists; crop filenames are fXXXXXX_dYY.jpg style"
        ],
    }
    if manifest.exists():
        rows = read_csv_rows(manifest)
        payload["evidence_files"].append(str(manifest))
        payload["manifest_rows"] = len(rows)
        payload["cluster_count"] = unique_count(rows, "cluster_id")
        payload["manifest_head"] = head_rows(rows, 5)
    if summary.exists():
        payload["evidence_files"].append(str(summary))
    return payload


def summarize_combined_review():
    d = ROUND2["round2_combined_review_v2"]
    index_csv = d / "combined_review_index.csv"
    summary = d / "combined_review_summary.json"
    payload = {
        "dir_exists": d.exists(),
        "generator_status": GENERATOR_STATUS,
        "evidence_files": [],
        "upstream_inference": [],
    }
    if index_csv.exists():
        rows = read_csv_rows(index_csv)
        payload["evidence_files"].append(str(index_csv))
        payload["index_rows"] = len(rows)
        payload["source_buckets"] = sorted(set(r.get("source_video", "") for r in rows if r.get("source_video", "")))
        payload["index_head"] = head_rows(rows, 8)
        for token in payload["source_buckets"]:
            if token:
                payload["upstream_inference"].append(f"combined review includes source bucket: {token}")
    if summary.exists():
        payload["evidence_files"].append(str(summary))
    return payload


def summarize_dedup():
    d = ROUND2["round2_cluster_dedup"]
    summary = d / "cluster_dedup_summary.json"
    pair_csv = d / "cluster_pair_scores.csv"
    payload = {
        "dir_exists": d.exists(),
        "generator_status": GENERATOR_STATUS,
        "evidence_files": [],
        "upstream_inference": [],
    }
    if summary.exists():
        payload["evidence_files"].append(str(summary))
        txt = read_text(summary)
        for token in ["round2_orchard_v2", "round2_dense_v1", "round2_car_v1"]:
            if token in txt:
                payload["upstream_inference"].append(f"dedup summary references upstream asset dir: {token}")
    if pair_csv.exists():
        rows = read_csv_rows(pair_csv)
        payload["evidence_files"].append(str(pair_csv))
        payload["pair_rows"] = len(rows)
        payload["pairs_head"] = head_rows(rows, 8)
    return payload


def write_registry_csv(rows):
    fieldnames = [
        "source_bucket",
        "asset_dir",
        "img_path",
        "source_frame",
        "frame_index",
        "det_index",
        "score",
        "cluster_id",
        "bbox_xyxy",
        "evidence_level",
        "generator_status",
    ]
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main() -> int:
    registry = build_crop_registry()
    write_registry_csv(registry)

    payload = {
        "date": "2026-04-22",
        "scope": "Lock round2 assets as evidence only. Do not invent missing generator scripts.",
        "current_runtime_locked": {
            "formal_entry": r"D:\orchard_farmer_group1\reid\runtime\run_case01_runtime_entry.py",
            "runtime_model_name": "osnet_x0_25",
            "tracking_mode": "naive_iou",
            "case_id": "case01_reentry_real",
        },
        "round2_registry_csv": str(OUT_CSV),
        "round2_crop_registry_rows": len(registry),
        "round2_source_lock": {
            "round2_orchard_v2": summarize_orchard(),
            "round2_dense_v1": summarize_dense(),
            "round2_car_v1": summarize_car(),
            "round2_combined_review_v2": summarize_combined_review(),
            "round2_cluster_dedup": summarize_dedup(),
        },
        "note": "generator_status=generator_not_found_yet means current audit confirms evidence files only, not generator scripts."
    }

    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = []
    lines.append("# 第一组 ReID round2 证据锁定（2026-04-22）")
    lines.append("")
    lines.append("## 当前主线锁定")
    lines.append("- formal entry: D:\\orchard_farmer_group1\\reid\\runtime\\run_case01_runtime_entry.py")
    lines.append("- current runtime model: osnet_x0_25")
    lines.append("- current tracking: naive_iou")
    lines.append("")
    lines.append("## 本次动作")
    lines.append("- 锁定 round2 证据，不脑补 generator script")
    lines.append(f"- 输出统一 crop 注册表: {OUT_CSV}")
    lines.append(f"- crop registry rows: {len(registry)}")
    lines.append("")
    lines.append("## round2 资产状态")
    for name, info in payload["round2_source_lock"].items():
        lines.append(f"- {name}: {info['generator_status']}")
        for item in info.get("upstream_inference", []):
            lines.append(f"  - upstream_inference: {item}")
    lines.append("")
    lines.append("## 边界")
    lines.append("- generator_not_found_yet 不等于目录不存在")
    lines.append("- upstream_inference 只来自 manifest/summary 证据")
    lines.append("- 当前 tracking 仍是 naive_iou，不是 ByteTrack 已落地")
    lines.append("- 当前不把 round2 资产写成已确认可复现脚本链")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print("lock_json =", str(OUT_JSON))
    print("lock_md =", str(OUT_MD))
    print("registry_csv =", str(OUT_CSV))
    print()
    print("== lock json ==")
    print(OUT_JSON.read_text(encoding="utf-8"))
    print()
    print("== lock md ==")
    print(OUT_MD.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())