from __future__ import annotations
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "reid" / "runtime"

ENTRY = RUNTIME / "run_case01_runtime_entry.py"
VERIFY = RUNTIME / "verify_case01_runtime.py"
EXPORT = RUNTIME / "export_case01_latest_target_state.py"

def run_step(name: str, path: Path) -> int:
    print(f"== {name} ==")
    proc = subprocess.run([sys.executable, str(path)], cwd=str(RUNTIME), timeout=300)
    print(f"{name}_exit_code = {proc.returncode}")
    return int(proc.returncode)

def main() -> int:
    for p in [ENTRY, VERIFY, EXPORT]:
        if not p.exists():
            raise FileNotFoundError(f"缺失脚本: {p}")

    code1 = run_step("entry", ENTRY)
    if code1 != 0:
        return code1

    code2 = run_step("verify", VERIFY)
    if code2 != 0:
        return code2

    code3 = run_step("export_latest_target_state", EXPORT)
    return code3

if __name__ == "__main__":
    raise SystemExit(main())
