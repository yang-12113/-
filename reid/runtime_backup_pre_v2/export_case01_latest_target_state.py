from __future__ import annotations
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
TARGET_STATE_JSONL = ROOT / "reid" / "runtime" / "results" / "case01_reentry_real" / "target_state.jsonl"
SUMMARY_JSON = ROOT / "reid" / "runtime" / "results" / "case01_reentry_real" / "run_summary.json"
CFG = ROOT / "reid" / "runtime" / "runtime_checkpoint_config.json"
OUT = ROOT / "reid" / "runtime" / "results" / "case01_reentry_real" / "latest_target_state.json"

def read_json(path: Path):
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except Exception:
            pass
    raise RuntimeError(f"无法读取 JSON: {path}")

def read_last_jsonl(path: Path):
    last = None
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            last = json.loads(line)
    if last is None:
        raise RuntimeError(f"target_state.jsonl 为空: {path}")
    return last

def main() -> int:
    for p in [TARGET_STATE_JSONL, SUMMARY_JSON, CFG]:
        if not p.exists():
            raise FileNotFoundError(f"缺失文件: {p}")

    last_state = read_last_jsonl(TARGET_STATE_JSONL)
    summary = read_json(SUMMARY_JSON)
    cfg = read_json(CFG)

    payload = {
        "case_id": summary.get("case_id"),
        "result_dir": summary.get("result_dir"),
        "runtime_model_name": cfg.get("reid_model_name"),
        "runtime_checkpoint_path": cfg.get("reid_checkpoint_path"),
        "latest_target_state": last_state,
        "note": "Single-file export for current case01 runtime result. Not online bridge output yet.",
    }

    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("latest_target_state_out =", str(OUT))
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
