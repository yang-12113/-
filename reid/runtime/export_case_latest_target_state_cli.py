from __future__ import annotations

import argparse
import json
from pathlib import Path


RUNTIME_DIR = Path(__file__).resolve().parent
DEFAULT_RUNTIME_CONFIG = RUNTIME_DIR / "runtime_checkpoint_config.json"


def read_json(path: Path):
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except Exception:
            pass
    raise RuntimeError(f"Unable to read JSON: {path}")


def read_last_jsonl(path: Path):
    last = None
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            last = json.loads(line)
    if last is None:
        raise RuntimeError(f"JSONL is empty: {path}")
    return last


def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not a file: {path}")


def main():
    parser = argparse.ArgumentParser(description="Export latest target state from a ReID runtime result directory.")
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--runtime-config", default=str(DEFAULT_RUNTIME_CONFIG))
    args = parser.parse_args()

    result_dir = Path(args.result_dir).resolve()
    target_state_jsonl = result_dir / "target_state.jsonl"
    run_summary_json = result_dir / "run_summary.json"
    runtime_config = Path(args.runtime_config).resolve()

    require_file(target_state_jsonl, "target_state.jsonl")
    require_file(run_summary_json, "run_summary.json")
    require_file(runtime_config, "runtime checkpoint config")

    latest = read_last_jsonl(target_state_jsonl)
    summary = read_json(run_summary_json)
    cfg = read_json(runtime_config)

    payload = {
        "case_id": summary.get("case_id"),
        "result_dir": str(result_dir),
        "runtime_model_name": cfg.get("reid_model_name"),
        "runtime_checkpoint_path": cfg.get("reid_checkpoint_path"),
        "latest_target_state": latest,
        "note": "PC-side latest target state handoff file. This does not mean vehicle bridge/control integration is complete.",
    }

    out = result_dir / "latest_target_state.json"
    write_json(out, payload)

    print("export_out =", out)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
