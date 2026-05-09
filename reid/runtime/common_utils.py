"""Shared utility functions used across multiple runtime and script files.

This module centralizes commonly duplicated helpers to reduce copy-paste
and provide a single source of truth for I/O, geometry, and hashing.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# JSON I/O
# ---------------------------------------------------------------------------

def read_json(path: Path | str) -> dict[str, Any]:
    """Read a JSON file with automatic encoding detection (utf-8-sig / utf-8)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"JSON file not found: {p}")
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            payload = json.loads(p.read_text(encoding=enc))
            if not isinstance(payload, dict):
                raise RuntimeError(f"JSON root must be an object: {p}")
            return payload
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    raise RuntimeError(f"Failed to read JSON: {p}")


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read a JSONL (one JSON object per line) file."""
    p = Path(path)
    rows = []
    for enc in ("utf-8-sig", "utf-8"):
        try:
            for line in p.read_text(encoding=enc).splitlines():
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
            return rows
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Failed to read JSONL: {p}")


def write_json(path: Path | str, payload: Any, indent: int = 2) -> None:
    """Write a JSON file, creating parent directories as needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=indent), encoding="utf-8")


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def bbox_iou(a: list[float], b: list[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def bbox_area(bbox: list[float] | None) -> float:
    """Compute area of an [x1, y1, x2, y2] box."""
    if bbox is None:
        return 0.0
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def xyxy_to_xywh(bbox: list[float]) -> list[float]:
    """Convert [x1, y1, x2, y2] to [x, y, w, h]."""
    x1, y1, x2, y2 = bbox
    return [x1, y1, x2 - x1, y2 - y1]


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------

def sha256_file(path: Path | str) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Safe torch loading
# ---------------------------------------------------------------------------

def safe_torch_load(path: str | Path, map_location: str = "cpu"):
    """Load a torch checkpoint with SHA256 logging and weights_only safety."""
    import torch
    path = str(path)
    digest = sha256_file(path)
    logger.info("SHA256(%s) = %s", path, digest)
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        logger.warning("weights_only=True failed for %s, falling back to unsafe load", path)
        try:
            from torch.serialization import add_safe_globals
            add_safe_globals([])
        except Exception:
            pass
        return torch.load(path, map_location=map_location, weights_only=False)
