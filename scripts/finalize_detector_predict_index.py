from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(r"D:\orchard_farmer_group1")
DOCS_DIR = PROJECT_ROOT / "docs"
RUNS_DIR = PROJECT_ROOT / "runs"

RUNTIME_ENTRY_JSON = DOCS_DIR / "current_detector_runtime_entry.json"


def read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing detector runtime entry: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


runtime_entry = read_json(RUNTIME_ENTRY_JSON)
CANDIDATE_RUN = runtime_entry.get("current_detector_run")
CANDIDATE_MODEL = runtime_entry.get("current_detector_model")
WINNER_RUN = runtime_entry.get("winner_by_map50_95")

if not CANDIDATE_RUN or not CANDIDATE_MODEL:
    raise RuntimeError(f"current_detector_runtime_entry.json must include current_detector_run/current_detector_model: {RUNTIME_ENTRY_JSON}")
if WINNER_RUN and WINNER_RUN != CANDIDATE_RUN:
    raise RuntimeError(f"Runtime entry winner mismatch: current={CANDIDATE_RUN} winner_by_map50_95={WINNER_RUN}")

paths = {
    "candidate_run": CANDIDATE_RUN,
    "candidate_model": str(Path(CANDIDATE_MODEL).resolve()),
    "conf025_dir": str(RUNS_DIR / f"{CANDIDATE_RUN}_conf025"),
    "conf030_dir": str(RUNS_DIR / f"{CANDIDATE_RUN}_conf030"),
    "conf036_dir": str(RUNS_DIR / f"{CANDIDATE_RUN}_conf036"),
    "orchard_video_conf030_dir": str(RUNS_DIR / f"{CANDIDATE_RUN}_orchard_video_conf030"),
    "frames_dense_conf030_dir": str(RUNS_DIR / f"{CANDIDATE_RUN}_frames_dense_conf030"),
    "car_video_conf030_dir": str(RUNS_DIR / f"{CANDIDATE_RUN}_car_video_conf030"),
}

status = {}
for k, v in paths.items():
    if k in {"candidate_run"}:
        continue
    status[k] = Path(v).exists()

payload = {
    "candidate_run": CANDIDATE_RUN,
    "predict_validation_paths": paths,
    "predict_validation_status": status,
    "all_predict_targets_ready": all(status.values()),
    "source_runtime_entry": str(RUNTIME_ENTRY_JSON),
    "note": "This file is the normalized predict-validation index for the current detector candidate."
}

DOCS_DIR.mkdir(parents=True, exist_ok=True)
out_json = DOCS_DIR / "detector_candidate_predict_index.json"
out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

print(json.dumps(payload, ensure_ascii=False, indent=2))
print(f"INDEX_JSON={out_json}")
