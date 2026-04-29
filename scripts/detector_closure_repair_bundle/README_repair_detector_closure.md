# Detector closure repair bundle

This bundle fixes the detector closure issues that were confirmed in the audit:

- stale `detector_handoff_entry.json` until `finalize_detector_handoff_entry.py` is rerun
- stale delivery copies that lag the latest docs / working baseline snapshot
- mojibake in `detector_candidate_vs_baseline_strict_compare.json`
- missing canonicalized export copy under `exports/current_baseline`
- stale `build_current_detector_runtime_entry.py` that should preserve working baseline fields

## Files

- `repair_detector_closure.py` — one-shot repair runner
- `build_current_detector_runtime_entry.py` — replacement script
- `finalize_detector_handoff_entry.py` — replacement script with ASCII-safe markdown text
- `assemble_group1_detector_delivery.py` — new delivery assembler

## Recommended use on the project machine

Copy the three script files into:

- `D:\orchard_farmer_group1\scripts\`

Then run:

```powershell
$ROOT = "D:\orchard_farmer_group1"
$PY   = "$ROOT\.venv\Scripts\python.exe"
& $PY "$ROOT\scripts\repair_detector_closure.py" --project-root $ROOT
```

## What it updates

- `docs/detector_candidate_vs_baseline_strict_compare.json`
- `docs/detector_candidate_vs_baseline_strict_compare.md`
- `docs/detector_candidate_predict_index.json`
- `docs/detector_handoff_entry.json`
- `docs/detector_handoff_entry.md`
- `docs/current_detector_runtime_entry.json`
- `handoff/working_baselines/<run>/...`
- `exports/current_baseline/...`
- `handoff/deliveries/group1_detector_2026-04-21/...`
