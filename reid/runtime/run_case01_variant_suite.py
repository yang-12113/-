from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "reid" / "runtime"
HANDOFF = ROOT / "docs" / "handoff"
CASE_DIR = RUNTIME / "cases" / "case01_reentry_real"
RUN_CASE_OFFLINE = RUNTIME / "run_case_offline.py"

VARIANTS = [
    {
        "name": "market1501warmup",
        "cfg": RUNTIME / "runtime_checkpoint_config.market1501.json",
        "result_dir": RUNTIME / "results" / "case01_reentry_real_market1501warmup",
    },
    {
        "name": "marswarmup",
        "cfg": RUNTIME / "runtime_checkpoint_config.mars.json",
        "result_dir": RUNTIME / "results" / "case01_reentry_real_marswarmup",
    },
    {
        "name": "mars_x05",
        "cfg": RUNTIME / "runtime_checkpoint_config.mars_x05.json",
        "result_dir": RUNTIME / "results" / "case01_reentry_real_mars_x05",
    },
]

DEFAULT_OUT_JSON = HANDOFF / "reid_case01_variant_suite_repro_2026-04-23.json"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not a file: {path}")


def safe_remove_result_dir(path: Path) -> None:
    path = path.resolve()
    results_root = (RUNTIME / "results").resolve()
    if results_root not in path.parents:
        raise RuntimeError(f"Refusing to remove directory outside runtime results: {path}")
    if path.exists():
        shutil.rmtree(path)


def run_command(cmd: list[str]) -> dict[str, Any]:
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=300)
    return {
        "cmd": cmd,
        "returncode": int(proc.returncode),
        "stdout_tail": proc.stdout[-3000:],
        "stderr_tail": proc.stderr[-3000:],
    }


def build_variant_cmd(item: dict[str, Any]) -> list[str]:
    return [
        sys.executable,
        str(RUN_CASE_OFFLINE),
        "--project-root",
        str(ROOT),
        "--case-dir",
        str(CASE_DIR),
        "--result-dir",
        str(Path(item["result_dir"]).resolve()),
        "--runtime-config",
        str(Path(item["cfg"]).resolve()),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Non-destructive case01 variant suite. This no longer rewrites runtime_checkpoint_config.json "
            "or moves the default result directory."
        )
    )
    parser.add_argument("--execute", action="store_true", help="Actually run variants. Without this, only prints planned commands.")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing existing variant result directories.")
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    args = parser.parse_args()

    require_file(RUN_CASE_OFFLINE, "run_case_offline.py")
    require_file(CASE_DIR / "case_meta.json", "case_meta.json")
    require_file(CASE_DIR / "target_binding_init.json", "target_binding_init.json")
    for item in VARIANTS:
        require_file(Path(item["cfg"]), f"variant config {item['name']}")

    records = []
    for item in VARIANTS:
        result_dir = Path(item["result_dir"]).resolve()
        if result_dir.exists():
            if args.execute and args.overwrite:
                safe_remove_result_dir(result_dir)
            elif args.execute:
                raise FileExistsError(
                    f"Result directory already exists: {result_dir}. Pass --overwrite to replace it explicitly."
                )

        cmd = build_variant_cmd(item)
        record = {
            "variant": item["name"],
            "runtime_config": str(Path(item["cfg"]).resolve()),
            "result_dir": str(result_dir),
            "cmd": cmd,
            "executed": bool(args.execute),
        }
        if args.execute:
            stage = run_command(cmd)
            record["runtime_stage"] = stage
            record["ok"] = stage["returncode"] == 0
            summary_path = result_dir / "run_summary.json"
            if summary_path.exists():
                summary = read_json(summary_path)
                record["summary"] = {
                    "case_id": summary.get("case_id"),
                    "num_visible_frames": summary.get("num_visible_frames"),
                    "num_lost_frames": summary.get("num_lost_frames"),
                    "final_state": summary.get("final_state"),
                }
        records.append(record)

    payload = {
        "created_at_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "execute": bool(args.execute),
        "overwrite": bool(args.overwrite),
        "case_dir": str(CASE_DIR),
        "note": (
            "Historical case01 variant runner. It is intentionally non-destructive and does not rewrite "
            "runtime_checkpoint_config.json."
        ),
        "variants": records,
        "ok": all(row.get("ok", True) for row in records),
    }
    out_json = Path(args.out_json).resolve()
    write_json(out_json, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
