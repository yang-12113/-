from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from track_adapter import TRACKING_MODE

ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DIR = ROOT / "reid" / "runtime"
CASE_DIR = RUNTIME_DIR / "cases" / "case01_reentry_real"
RUNNER = RUNTIME_DIR / "run_case_offline.py"
CFG = RUNTIME_DIR / "runtime_checkpoint_config.json"
TRACK_ADAPTER = RUNTIME_DIR / "track_adapter.py"
RESULT_DIR = RUNTIME_DIR / "results" / "case01_reentry_real"

DETECTOR_RUN = "orchard_person_v7_clean_dedup_industrial_ft35_8963"


def read_json_auto(path: Path):
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except Exception:
            pass
    raise RuntimeError(f"无法读取 JSON: {path}")


def must_exist(path: Path, label: str):
    if not path.exists():
        raise FileNotFoundError(f"{label} 不存在: {path}")


def main() -> int:
    must_exist(RUNNER, "run_case_offline.py")
    must_exist(CFG, "runtime_checkpoint_config.json")
    must_exist(CASE_DIR / "case_meta.json", "case_meta.json")
    must_exist(CASE_DIR / "target_binding_init.json", "target_binding_init.json")
    must_exist(CASE_DIR / "target_binding_candidates.json", "target_binding_candidates.json")
    must_exist(TRACK_ADAPTER, "track_adapter.py")

    cfg = read_json_auto(CFG)
    case_meta = read_json_auto(CASE_DIR / "case_meta.json")

    ckpt = Path(cfg["reid_checkpoint_path"])
    must_exist(ckpt, "default runtime checkpoint")

    video_path = Path(case_meta["video_path"])
    det_json = Path(case_meta["detection_json_path"])
    must_exist(video_path, "case video")
    must_exist(det_json, "case detection json")

    tracking_mode = TRACKING_MODE

    print("entry_name =", "run_case01_runtime_entry.py")
    print("detector_run =", DETECTOR_RUN)
    print("case_id =", case_meta.get("case_id"))
    print("video_path =", str(video_path))
    print("detection_json_path =", str(det_json))
    print("runtime_checkpoint =", str(ckpt))
    print("runtime_model_name =", cfg.get("reid_model_name"))
    print("tracking_mode =", tracking_mode)
    print("result_dir =", str(RESULT_DIR))
    print("underlying_runner =", str(RUNNER))
    print("note = case01 fixed entry; do not treat as generic multi-case runtime yet")

    proc = subprocess.run([sys.executable, str(RUNNER)], cwd=str(RUNTIME_DIR), timeout=300)
    print("runner_exit_code =", proc.returncode)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
