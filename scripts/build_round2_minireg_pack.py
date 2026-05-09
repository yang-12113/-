from __future__ import annotations
import csv
import json
import logging
logger = logging.getLogger(__name__)
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"D:\orchard_farmer_group1")
HANDOFF = ROOT / "docs" / "handoff"

LOCK_JSON = HANDOFF / "reid_round2_evidence_lock_2026-04-22.json"
REGISTRY_CSV = HANDOFF / "reid_round2_crop_registry_2026-04-22.csv"
COMBINED_INDEX = ROOT / "reid" / "round2_combined_review_v2" / "combined_review_index.csv"
PAIR_CSV = ROOT / "reid" / "round2_cluster_dedup" / "cluster_pair_scores.csv"

OUT_CSV = HANDOFF / "reid_round2_minireg_manifest_2026-04-22.csv"
OUT_JSON = HANDOFF / "reid_round2_minireg_pack_2026-04-22.json"
OUT_MD = HANDOFF / "reid_round2_minireg_pack_2026-04-22.md"

SOURCE_TO_ASSET = {
    "orchard_video": "round2_orchard_v2",
    "car_video": "round2_car_v1",
    "frames_dense": "round2_dense_v1",
}

def read_text(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except Exception as e:
            logger.debug("Error: %s", e)
            pass
    return path.read_text(encoding="utf-8", errors="ignore")

def read_json(path: Path):
    return json.loads(read_text(path))

def read_csv_rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def to_float(x, default=0.0):
    try:
        return float(x)
    except Exception as e:
        logger.debug("Parse error: %s", e)
    return default

def to_int_str(x):
    try:
        return str(int(float(x)))
    except Exception as e:
        logger.debug("Parse error: %s", e)
    return str(x)

def top_registry_rows(registry_rows, source_bucket, cluster_id, topk=3):
    asset_dir = SOURCE_TO_ASSET[source_bucket]
    cluster_id = str(cluster_id)

    matched = []
    for r in registry_rows:
        if r.get("source_bucket") != source_bucket:
            continue
        if r.get("asset_dir") != asset_dir:
            continue
        if str(r.get("cluster_id")) != cluster_id:
            continue
        matched.append(r)

    matched.sort(key=lambda r: to_float(r.get("score")), reverse=True)
    return matched[:topk]

def write_csv(path: Path, rows: list[dict], fieldnames: list[str]):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

def main() -> int:
    for p in [LOCK_JSON, REGISTRY_CSV, COMBINED_INDEX, PAIR_CSV]:
        if not p.exists():
            raise FileNotFoundError(f"缺失文件: {p}")

    lock = read_json(LOCK_JSON)
    registry_rows = read_csv_rows(REGISTRY_CSV)
    combined_rows = read_csv_rows(COMBINED_INDEX)
    pair_rows = read_csv_rows(PAIR_CSV)

    manifest_rows = []

    # 1) cluster representative items
    cluster_rep_count = 0
    for row in combined_rows:
        source_bucket = row.get("source_video", "")
        cluster_id = row.get("cluster_id", "")
        review_image = row.get("review_image", "")
        cluster_size = row.get("size", "")

        if source_bucket not in SOURCE_TO_ASSET:
            continue

        reps = top_registry_rows(registry_rows, source_bucket, cluster_id, topk=3)
        for rank_idx, rep in enumerate(reps, start=1):
            manifest_rows.append({
                "item_type": "cluster_representative",
                "priority_group": "cluster_review",
                "source_bucket": source_bucket,
                "asset_dir": SOURCE_TO_ASSET[source_bucket],
                "cluster_id": cluster_id,
                "cluster_size": cluster_size,
                "rank_within_cluster": rank_idx,
                "review_image": review_image,
                "img_path": rep.get("img_path", ""),
                "source_frame": rep.get("source_frame", ""),
                "frame_index": rep.get("frame_index", ""),
                "det_index": rep.get("det_index", ""),
                "score": rep.get("score", ""),
                "bbox_xyxy": rep.get("bbox_xyxy", ""),
                "pair_cluster_a": "",
                "pair_cluster_b": "",
                "pair_cosine_similarity": "",
                "generator_status": "generator_not_found_yet",
                "evidence_note": "selected from locked crop registry using combined_review cluster"
            })
            cluster_rep_count += 1

    # 2) cross-source pair items
    # 按相似度从高到低，全部保留（当前证据锁里是 6 行）
    pair_rows_sorted = sorted(pair_rows, key=lambda r: to_float(r.get("cosine_similarity")), reverse=True)
    pair_item_count = 0
    for idx, row in enumerate(pair_rows_sorted, start=1):
        cluster_a = row.get("cluster_a", "")
        cluster_b = row.get("cluster_b", "")
        cos = row.get("cosine_similarity", "")

        manifest_rows.append({
            "item_type": "cross_source_pair",
            "priority_group": "dedup_pair",
            "source_bucket": "",
            "asset_dir": "round2_cluster_dedup",
            "cluster_id": "",
            "cluster_size": "",
            "rank_within_cluster": idx,
            "review_image": "",
            "img_path": "",
            "source_frame": "",
            "frame_index": "",
            "det_index": "",
            "score": "",
            "bbox_xyxy": "",
            "pair_cluster_a": cluster_a,
            "pair_cluster_b": cluster_b,
            "pair_cosine_similarity": cos,
            "generator_status": "generator_not_found_yet",
            "evidence_note": "selected from locked dedup pair score table"
        })
        pair_item_count += 1

    fieldnames = [
        "item_type",
        "priority_group",
        "source_bucket",
        "asset_dir",
        "cluster_id",
        "cluster_size",
        "rank_within_cluster",
        "review_image",
        "img_path",
        "source_frame",
        "frame_index",
        "det_index",
        "score",
        "bbox_xyxy",
        "pair_cluster_a",
        "pair_cluster_b",
        "pair_cosine_similarity",
        "generator_status",
        "evidence_note",
    ]
    write_csv(OUT_CSV, manifest_rows, fieldnames)

    source_counts = {}
    for r in manifest_rows:
        key = r["source_bucket"] if r["source_bucket"] else r["asset_dir"]
        source_counts[key] = source_counts.get(key, 0) + 1

    payload = {
        "date": "2026-04-22",
        "scope": "Build a minimal regression pack from locked round2 evidence only. Do not invent generator scripts.",
        "current_runtime_locked": lock.get("current_runtime_locked", {}),
        "input_files": {
            "lock_json": str(LOCK_JSON),
            "registry_csv": str(REGISTRY_CSV),
            "combined_review_index_csv": str(COMBINED_INDEX),
            "cluster_pair_scores_csv": str(PAIR_CSV),
        },
        "output_files": {
            "minireg_manifest_csv": str(OUT_CSV),
            "minireg_pack_json": str(OUT_JSON),
            "minireg_pack_md": str(OUT_MD),
        },
        "selection_policy": {
            "cluster_representative_topk_per_cluster": 3,
            "cross_source_pair_keep_all_sorted_by_similarity": True,
            "generator_status_policy": "generator_not_found_yet",
        },
        "summary": {
            "manifest_rows": len(manifest_rows),
            "cluster_representative_rows": cluster_rep_count,
            "cross_source_pair_rows": pair_item_count,
            "source_counts": source_counts,
        },
        "note": "This is a regression pack built from locked evidence, not a newly generated round2 asset pipeline."
    }

    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = []
    md.append("# 第一组 ReID round2 最小回归包（2026-04-22）")
    md.append("")
    md.append("## 当前主线锁定")
    md.append(f"- formal entry: {lock.get('current_runtime_locked', {}).get('formal_entry', '')}")
    md.append(f"- runtime model: {lock.get('current_runtime_locked', {}).get('runtime_model_name', '')}")
    md.append(f"- tracking: {lock.get('current_runtime_locked', {}).get('tracking_mode', '')}")
    md.append("")
    md.append("## 本次动作")
    md.append("- 从已锁定 round2 证据中构建最小回归包")
    md.append("- 不脑补 round2 generator script")
    md.append(f"- 输出 manifest: {OUT_CSV}")
    md.append("")
    md.append("## 结果摘要")
    md.append(f"- manifest_rows: {len(manifest_rows)}")
    md.append(f"- cluster_representative_rows: {cluster_rep_count}")
    md.append(f"- cross_source_pair_rows: {pair_item_count}")
    for k, v in source_counts.items():
        md.append(f"- source_count[{k}]: {v}")
    md.append("")
    md.append("## 边界")
    md.append("- 这是回归包，不是训练主粮")
    md.append("- 这是证据整理，不等于 round2 generator script 已确认")
    md.append("- 当前 tracking 仍是 naive_iou，不是 ByteTrack 已落地")

    OUT_MD.write_text("\n".join(md), encoding="utf-8")

    print("minireg_csv =", str(OUT_CSV))
    print("minireg_json =", str(OUT_JSON))
    print("minireg_md =", str(OUT_MD))
    print()
    print("== minireg json ==")
    print(OUT_JSON.read_text(encoding="utf-8"))
    print()
    print("== minireg md ==")
    print(OUT_MD.read_text(encoding="utf-8"))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())