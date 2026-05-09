from __future__ import annotations

import csv
import json
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(r"D:\orchard_farmer_group1")
DOCS_DIR = PROJECT_ROOT / "docs"
RUNS_DIR = PROJECT_ROOT / "runs" / "official_val"

DATA_YAML = PROJECT_ROOT / "datasets" / "orchard_person_v7_public_bridge_clean_dedup" / "data.yaml"

CANDIDATE_RUN = "orchard_person_v7_clean_dedup_industrial_ft35_8963"
BASELINE_RUN = "orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896"

CANDIDATE_MODEL = PROJECT_ROOT / "runs" / CANDIDATE_RUN / "weights" / "best.pt"
BASELINE_MODEL = PROJECT_ROOT / "runs" / BASELINE_RUN / "weights" / "best.pt"

IMGSZ = 896
BATCH = 4
DEVICE = "0"
WORKERS = 0
CONF = 0.001
IOU = 0.7


def run_val(run_name: str, model_path: Path) -> dict:
    if not model_path.exists():
        raise FileNotFoundError(f"缺少模型: {model_path}")
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"缺少 data.yaml: {DATA_YAML}")

    model = YOLO(str(model_path))
    out_name = f"strict_compare__{run_name}"
    results = model.val(
        data=str(DATA_YAML),
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        conf=CONF,
        iou=IOU,
        project=str(RUNS_DIR),
        name=out_name,
        save_json=False,
        plots=False,
        verbose=True,
    )

    metrics = {k: float(v) for k, v in results.results_dict.items()}
    payload = {
        "python_executable": str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"),
        "run_name": run_name,
        "model": str(model_path),
        "data": str(DATA_YAML),
        "imgsz": IMGSZ,
        "batch": BATCH,
        "device": DEVICE,
        "workers": WORKERS,
        "conf": CONF,
        "iou": IOU,
        "project": str(RUNS_DIR),
        "name": out_name,
        "metrics": metrics,
    }

    json_path = DOCS_DIR / f"official_val__{run_name}__strict_compare.json"
    csv_path = DOCS_DIR / f"official_val__{run_name}__strict_compare.csv"

    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in metrics.items():
            w.writerow([k, v])

    return payload


def main() -> int:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    candidate = run_val(CANDIDATE_RUN, CANDIDATE_MODEL)
    baseline = run_val(BASELINE_RUN, BASELINE_MODEL)

    c = candidate["metrics"]
    b = baseline["metrics"]

    compare = {
        "candidate_run": CANDIDATE_RUN,
        "baseline_run": BASELINE_RUN,
        "candidate_metrics": c,
        "baseline_metrics": b,
        "delta_candidate_minus_baseline": {
            "precision": c["metrics/precision(B)"] - b["metrics/precision(B)"],
            "recall": c["metrics/recall(B)"] - b["metrics/recall(B)"],
            "map50": c["metrics/mAP50(B)"] - b["metrics/mAP50(B)"],
            "map50_95": c["metrics/mAP50-95(B)"] - b["metrics/mAP50-95(B)"],
            "fitness": c["fitness"] - b["fitness"],
        },
    }

    if c["metrics/mAP50-95(B)"] > b["metrics/mAP50-95(B)"]:
        compare["winner_by_map50_95"] = CANDIDATE_RUN
        compare["recommended_next"] = "以当前候选继续做规范化冻结记录"
    else:
        compare["winner_by_map50_95"] = BASELINE_RUN
        compare["recommended_next"] = "维持上一版可信基线，不升级当前候选"

    compare_json = DOCS_DIR / "detector_candidate_vs_baseline_strict_compare.json"
    compare_md = DOCS_DIR / "detector_candidate_vs_baseline_strict_compare.md"

    compare_json.write_text(json.dumps(compare, ensure_ascii=False, indent=2), encoding="utf-8")

    md = []
    md.append("# Detector strict compare")
    md.append("")
    md.append(f"- candidate_run: `{CANDIDATE_RUN}`")
    md.append(f"- baseline_run: `{BASELINE_RUN}`")
    md.append("")
    md.append("## Candidate metrics")
    md.append(f"- Precision: {c['metrics/precision(B)']}")
    md.append(f"- Recall: {c['metrics/recall(B)']}")
    md.append(f"- mAP50: {c['metrics/mAP50(B)']}")
    md.append(f"- mAP50-95: {c['metrics/mAP50-95(B)']}")
    md.append("")
    md.append("## Baseline metrics")
    md.append(f"- Precision: {b['metrics/precision(B)']}")
    md.append(f"- Recall: {b['metrics/recall(B)']}")
    md.append(f"- mAP50: {b['metrics/mAP50(B)']}")
    md.append(f"- mAP50-95: {b['metrics/mAP50-95(B)']}")
    md.append("")
    md.append("## Delta (candidate - baseline)")
    md.append(f"- Precision: {compare['delta_candidate_minus_baseline']['precision']}")
    md.append(f"- Recall: {compare['delta_candidate_minus_baseline']['recall']}")
    md.append(f"- mAP50: {compare['delta_candidate_minus_baseline']['map50']}")
    md.append(f"- mAP50-95: {compare['delta_candidate_minus_baseline']['map50_95']}")
    md.append(f"- Fitness: {compare['delta_candidate_minus_baseline']['fitness']}")
    md.append("")
    md.append("## Conclusion")
    md.append(f"- winner_by_map50_95: `{compare['winner_by_map50_95']}`")
    md.append(f"- recommended_next: {compare['recommended_next']}")

    compare_md.write_text("\n".join(md), encoding="utf-8")

    print(json.dumps(compare, ensure_ascii=False, indent=2))
    print(f"COMPARE_JSON={compare_json}")
    print(f"COMPARE_MD={compare_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
