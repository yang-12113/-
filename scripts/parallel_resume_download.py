from __future__ import annotations
import logging

logger = logging.getLogger(__name__)

import argparse
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


def remote_size(url: str) -> int:
    r = requests.head(url, allow_redirects=True, timeout=60)
    r.raise_for_status()
    if not r.headers.get("content-length"):
        raise RuntimeError(f"No content-length for {url}")
    return int(r.headers["content-length"])


def download_range(url: str, part_path: Path, start: int, end: int, *, attempts: int = 40) -> dict:
    expected = end - start + 1
    part_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, attempts + 1):
        existing = part_path.stat().st_size if part_path.exists() else 0
        if existing == expected:
            return {"range": [start, end], "bytes": existing, "skipped": True, "attempts": attempt - 1}
        if existing > expected:
            part_path.unlink()
            existing = 0
        range_start = start + existing
        headers = {"Range": f"bytes={range_start}-{end}"}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=90) as r:
                if r.status_code != 206:
                    raise RuntimeError(f"Expected HTTP 206 for range {range_start}-{end}, got {r.status_code}")
                with part_path.open("ab") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            if part_path.stat().st_size == expected:
                return {"range": [start, end], "bytes": expected, "attempts": attempt}
        except Exception as exc:  # noqa: BLE001
            if attempt >= attempts:
                raise
            logger.info(f"range retry {attempt}/{attempts} {start}-{end}: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(min(30, attempt * 2))
    raise RuntimeError(f"Failed range {start}-{end}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resume a large HTTP download using parallel range requests.")
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-mb", type=int, default=128)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    url = str(args.url)
    out_path = Path(args.out)
    expected = remote_size(url)
    prefix_size = out_path.stat().st_size if out_path.exists() else 0
    if prefix_size > expected:
        raise RuntimeError(f"Local file is larger than remote: {prefix_size}>{expected}")
    if prefix_size == expected:
        logger.info(f"already complete: {out_path} {expected} bytes")
        return 0

    parts_dir = out_path.with_suffix(out_path.suffix + ".parts")
    chunk = max(1, int(args.chunk_mb)) * 1024 * 1024
    ranges: list[tuple[int, int]] = []
    start = prefix_size
    while start < expected:
        end = min(expected - 1, start + chunk - 1)
        ranges.append((start, end))
        start = end + 1
    logger.info(f"remote_size={expected} prefix_size={prefix_size} missing={expected-prefix_size} ranges={len(ranges)}")

    results = []
    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as executor:
        futures = {
            executor.submit(download_range, url, parts_dir / f"{start:012d}-{end:012d}.part", start, end): (start, end)
            for start, end in ranges
        }
        for future in as_completed(futures):
            start, end = futures[future]
            res = future.result()
            results.append(res)
            logger.info(f"range ok {start}-{end} bytes={res['bytes']} attempts={res.get('attempts')}", flush=True)

    if out_path.stat().st_size != prefix_size:
        raise RuntimeError(f"Output changed while downloading parts: {out_path.stat().st_size} != {prefix_size}")
    with out_path.open("ab") as out:
        for start, end in ranges:
            part_path = parts_dir / f"{start:012d}-{end:012d}.part"
            expected_part = end - start + 1
            if not part_path.exists() or part_path.stat().st_size != expected_part:
                raise RuntimeError(f"Bad part {part_path}: expected {expected_part}")
            with part_path.open("rb") as src:
                shutil.copyfileobj(src, out, length=1024 * 1024)
    final = out_path.stat().st_size
    logger.info(f"assembled={out_path} bytes={final} expected={expected}")
    if final != expected:
        raise RuntimeError(f"Final size mismatch: {final}!={expected}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
