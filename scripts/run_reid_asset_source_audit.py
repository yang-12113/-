from __future__ import annotations
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"D:\orchard_farmer_group1")
SCRIPT = ROOT / "scripts" / "audit_reid_asset_sources.py"

def main() -> int:
    if not SCRIPT.exists():
        raise FileNotFoundError(f"缺失脚本: {SCRIPT}")
    proc = subprocess.run([sys.executable, str(SCRIPT)], cwd=str(ROOT / "scripts"), timeout=300)
    return int(proc.returncode)

if __name__ == "__main__":
    raise SystemExit(main())