"""Pytest configuration for orchard_farmer_group1 tests."""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure reid/runtime is importable
ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "reid" / "runtime"
for p in [str(ROOT), str(RUNTIME)]:
    if p not in sys.path:
        sys.path.insert(0, p)
