from __future__ import annotations

import sys
from pathlib import Path
import yaml


def main() -> int:
    if len(sys.argv) != 3:
        print("")
        return 1

    args_yaml = Path(sys.argv[1]).resolve()
    project_root = Path(sys.argv[2]).resolve()

    cfg = yaml.safe_load(args_yaml.read_text(encoding="utf-8")) or {}
    raw = cfg.get("data", "")

    candidates = []
    if raw:
        p = Path(raw)
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.append((args_yaml.parent / p).resolve())
            candidates.append((project_root / p).resolve())

    for c in candidates:
        if c.exists():
            print(str(c))
            return 0

    print("")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
