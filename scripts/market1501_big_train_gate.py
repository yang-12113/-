from pathlib import Path
import json

ROOT = Path(r"D:\orchard_farmer_group1")
OUT = ROOT / "reid" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

payload = {
    "status": "STOP_AFTER_MARKET1501_WARMUP",
    "must_check_first": [
        str(ROOT / "reid" / "outputs" / "market1501_viz" / "market1501_summary.json"),
        str(ROOT / "reid" / "data" / "external_warmup" / "market1501" / "warmup_summary.json"),
        str(ROOT / "reid" / "runtime" / "results" / "case01_reentry_real" / "run_summary.json")
    ],
    "message": "Do not continue to larger datasets (including MSMT17 or large orchard training) until Market-1501 warm-up results and current case01 runtime behavior are reviewed."
}

txt = OUT / "STOP_AFTER_MARKET1501_WARMUP.txt"
js = OUT / "STOP_AFTER_MARKET1501_WARMUP.json"

txt.write_text(
    "STOP_AFTER_MARKET1501_WARMUP\n\n"
    "Check these first:\n"
    f"1. {payload['must_check_first'][0]}\n"
    f"2. {payload['must_check_first'][1]}\n"
    f"3. {payload['must_check_first'][2]}\n",
    encoding="utf-8"
)
js.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

print(txt)
print(js)
print(json.dumps(payload, ensure_ascii=False, indent=2))