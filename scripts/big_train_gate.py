from pathlib import Path
import json

ROOT = Path(r"D:\orchard_farmer_group1")
OUT = ROOT / "reid" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

viz_summary = ROOT / "reid" / "outputs" / "viz" / "dataset_summary.json"
mini_summary = ROOT / "reid" / "data" / "mini_scope" / "mini_scope_summary.json"
case01_summary = ROOT / "reid" / "runtime" / "results" / "case01_reentry_real" / "run_summary.json"

payload = {
    "status": "STOP_BEFORE_BIG_DATASET_TRAIN",
    "must_check_first": [
        str(viz_summary),
        str(mini_summary),
        str(case01_summary)
    ],
    "message": "Do not start big-dataset ReID training until mini-scope stats, visualization, and current case01 runtime behavior are reviewed."
}

txt = ROOT / "reid" / "outputs" / "BIG_TRAIN_BLOCKED.txt"
js = ROOT / "reid" / "outputs" / "BIG_TRAIN_BLOCKED.json"

txt.write_text(
    "STOP_BEFORE_BIG_DATASET_TRAIN\n\n"
    "Before large-scale training, check:\n"
    f"1. {viz_summary}\n"
    f"2. {mini_summary}\n"
    f"3. {case01_summary}\n",
    encoding="utf-8"
)
js.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

print(txt)
print(js)
print(json.dumps(payload, ensure_ascii=False, indent=2))