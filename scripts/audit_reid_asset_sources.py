from __future__ import annotations
import csv
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"D:\orchard_farmer_group1")
OUT_JSON = ROOT / "docs" / "handoff" / "reid_asset_source_audit_2026-04-22.json"
OUT_MD = ROOT / "docs" / "handoff" / "reid_asset_source_audit_2026-04-22.md"

TEXT_EXTS = {".py", ".ps1", ".md", ".json", ".txt", ".yaml", ".yml", ".csv", ".log"}

CASE_VARIANT_NAMES = [
    "case01_reentry_real_market1501warmup",
    "case01_reentry_real_marswarmup",
    "case01_reentry_real_mars_x05",
]

ROUND2_DIRS = [
    "round2_orchard_v2",
    "round2_dense_v1",
    "round2_car_v1",
    "round2_combined_review_v2",
    "round2_cluster_dedup",
]

def read_text(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except Exception:
            pass
    return path.read_text(encoding="utf-8", errors="ignore")

def read_json(path: Path):
    return json.loads(read_text(path))

def find_text_hits(terms: list[str], limit: int = 40):
    hits = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in TEXT_EXTS:
            continue
        if any(skip in p.parts for skip in [".venv", ".venv_reid", "__pycache__", "raw_crops", "external_data", "bbox_train", "bbox_test"]):
            continue
        try:
            txt = read_text(p)
        except Exception:
            continue
        txt_l = txt.lower()
        if not all(t.lower() in txt_l for t in terms):
            continue
        for i, line in enumerate(txt.splitlines(), 1):
            ll = line.lower()
            if all(t.lower() in ll for t in terms):
                hits.append({
                    "path": str(p),
                    "line": i,
                    "text": line.strip()
                })
                if len(hits) >= limit:
                    return hits
    return hits

def csv_head(path: Path, n: int = 8):
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            rows.append(row)
            if i + 1 >= n:
                break
    return rows

def infer_round2_sources():
    out = {}

    # orchard
    orchard = ROOT / "reid" / "round2_orchard_v2"
    orchard_summary = orchard / "cluster_summary.json"
    orchard_manifest = orchard / "cluster_manifest.csv"
    entry = {
        "dir_exists": orchard.exists(),
        "generator_status": "generator_not_found_yet",
        "upstream_inference": [],
        "evidence_files": [],
    }
    if orchard_summary.exists():
        entry["evidence_files"].append(str(orchard_summary))
    if orchard_manifest.exists():
        entry["evidence_files"].append(str(orchard_manifest))
        rows = csv_head(orchard_manifest, n=6)
        entry["manifest_head"] = rows
        # 只记存在 manifest 这一事实；不脑补具体上游命名
        entry["upstream_inference"].append("cluster_manifest.csv exists; upstream raw source is inferable from manifest rows if present")
    out["round2_orchard_v2"] = entry

    # dense
    dense = ROOT / "reid" / "round2_dense_v1"
    dense_summary = dense / "cluster_summary.json"
    dense_manifest = dense / "cluster_manifest.csv"
    entry = {
        "dir_exists": dense.exists(),
        "generator_status": "generator_not_found_yet",
        "upstream_inference": [],
        "evidence_files": [],
    }
    if dense_summary.exists():
        entry["evidence_files"].append(str(dense_summary))
    if dense_manifest.exists():
        entry["evidence_files"].append(str(dense_manifest))
        rows = csv_head(dense_manifest, n=8)
        entry["manifest_head"] = rows
        flat = " | ".join(",".join(r) for r in rows)
        if "raw\\orchard_mining\\frames_dense" in flat.replace("/", "\\"):
            entry["upstream_inference"].append("upstream raw source includes raw\\orchard_mining\\frames_dense")
        if "output_f" in flat:
            entry["upstream_inference"].append("dense manifest rows reference output_f*.jpg style mined frame names")
    out["round2_dense_v1"] = entry

    # car
    car = ROOT / "reid" / "round2_car_v1"
    car_summary = car / "cluster_summary.json"
    car_manifest = car / "cluster_manifest.csv"
    entry = {
        "dir_exists": car.exists(),
        "generator_status": "generator_not_found_yet",
        "upstream_inference": [],
        "evidence_files": [],
    }
    if car_summary.exists():
        entry["evidence_files"].append(str(car_summary))
    if car_manifest.exists():
        entry["evidence_files"].append(str(car_manifest))
        rows = csv_head(car_manifest, n=8)
        entry["manifest_head"] = rows
        entry["upstream_inference"].append("cluster_manifest.csv exists; crop filenames are fXXXXXX_dYY.jpg style")
    out["round2_car_v1"] = entry

    # combined review
    comb = ROOT / "reid" / "round2_combined_review_v2"
    comb_summary = comb / "combined_review_summary.json"
    comb_index = comb / "combined_review_index.csv"
    entry = {
        "dir_exists": comb.exists(),
        "generator_status": "generator_not_found_yet",
        "upstream_inference": [],
        "evidence_files": [],
    }
    if comb_summary.exists():
        entry["evidence_files"].append(str(comb_summary))
        data = read_json(comb_summary)
        data_txt = json.dumps(data, ensure_ascii=False)
        for token in ["orchard_video", "car_video", "frames_dense"]:
            if token in data_txt:
                entry["upstream_inference"].append(f"combined review includes source bucket: {token}")
    if comb_index.exists():
        entry["evidence_files"].append(str(comb_index))
        entry["index_head"] = csv_head(comb_index, n=8)
    out["round2_combined_review_v2"] = entry

    # cluster dedup
    dedup = ROOT / "reid" / "round2_cluster_dedup"
    dedup_summary = dedup / "cluster_dedup_summary.json"
    dedup_pairs = dedup / "cluster_pair_scores.csv"
    entry = {
        "dir_exists": dedup.exists(),
        "generator_status": "generator_not_found_yet",
        "upstream_inference": [],
        "evidence_files": [],
    }
    if dedup_summary.exists():
        entry["evidence_files"].append(str(dedup_summary))
        txt = read_text(dedup_summary)
        for token in ["round2_orchard_v2", "round2_dense_v1", "round2_car_v1"]:
            if token in txt:
                entry["upstream_inference"].append(f"dedup summary references upstream asset dir: {token}")
    if dedup_pairs.exists():
        entry["evidence_files"].append(str(dedup_pairs))
        entry["pairs_head"] = csv_head(dedup_pairs, n=8)
    out["round2_cluster_dedup"] = entry

    return out

def main() -> int:
    case_variants = {}
    for name in CASE_VARIANT_NAMES:
        hits = find_text_hits([name], limit=20)
        generator_hits = [h for h in hits if "\\scripts\\" in h["path"].lower() or "\\reid\\runtime\\" in h["path"].lower()]
        case_variants[name] = {
            "result_dir_exists": (ROOT / "reid" / "runtime" / "results" / name).exists(),
            "text_hits": hits,
            "generator_hits": generator_hits,
            "generator_status": "generator_found" if generator_hits else "generator_not_found_yet",
        }

    round2 = infer_round2_sources()

    payload = {
        "date": "2026-04-22",
        "scope": "Locate generator evidence for case01 runtime variants and infer upstream sources for round2 assets without inventing missing scripts.",
        "current_runtime_locked": {
            "formal_entry": r"D:\orchard_farmer_group1\reid\runtime\run_case01_runtime_entry.py",
            "runtime_model_name": "osnet_x0_25",
            "tracking_mode": "naive_iou",
            "case_id": "case01_reentry_real",
        },
        "case01_variant_audit": case_variants,
        "round2_source_audit": round2,
        "note": "generator_not_found_yet means no confirmed generator script was located by this audit; upstream_inference only reflects manifest/summary evidence.",
    }

    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = []
    lines.append("# 第一组 ReID 资产来源链审计（2026-04-22）")
    lines.append("")
    lines.append("## 当前主线锁定")
    lines.append("- formal entry: D:\\orchard_farmer_group1\\reid\\runtime\\run_case01_runtime_entry.py")
    lines.append("- case: case01_reentry_real")
    lines.append("- runtime model: osnet_x0_25")
    lines.append("- tracking: naive_iou")
    lines.append("")
    lines.append("## case01 变体结果目录审计")
    for name, info in case_variants.items():
        lines.append(f"- {name}: {info['generator_status']}, result_dir_exists={info['result_dir_exists']}, generator_hits={len(info['generator_hits'])}")
    lines.append("")
    lines.append("## round2 资产来源链审计")
    for name, info in round2.items():
        lines.append(f"- {name}: {info['generator_status']}")
        for item in info.get("upstream_inference", []):
            lines.append(f"  - upstream_inference: {item}")
    lines.append("")
    lines.append("## 边界")
    lines.append("- 未找到明确 generator script 的地方，一律只写 generator_not_found_yet")
    lines.append("- upstream_inference 仅来自 manifest/summary 证据，不等于脚本入口已确认")
    lines.append("- 当前 tracking 仍是 naive_iou，不是 ByteTrack 已落地")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print("audit_json =", str(OUT_JSON))
    print("audit_md =", str(OUT_MD))
    print()
    print("== audit json ==")
    print(OUT_JSON.read_text(encoding="utf-8"))
    print()
    print("== audit md ==")
    print(OUT_MD.read_text(encoding="utf-8"))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())