from __future__ import annotations

import argparse
import logging

logger = logging.getLogger(__name__)
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "reid" / "external_data" / "obstacle_datasets"


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    name: str
    kind: str
    source_url: str
    license_note: str
    why: str
    size_note: str


DATASETS = {
    "road_anomaly_obstacle_21": DatasetSpec(
        key="road_anomaly_obstacle_21",
        name="RoadAnomaly21 + RoadObstacle21 HF mirror",
        kind="hf_repo",
        source_url="https://huggingface.co/datasets/kumuji/roadanomaly21_roadobstacle21",
        license_note="Dataset includes upstream LICENSE.txt in repo; verify before redistribution.",
        why="Small road anomaly/obstacle segmentation set; useful for 'real obstacle vs background' pretraining and evaluation.",
        size_note="HF repo, n<1K, practical to download immediately.",
    ),
    "fsoco_segmentation": DatasetSpec(
        key="fsoco_segmentation",
        name="FSOCO Panoptic Segmentation",
        kind="direct_file",
        source_url="https://fsoco.cs.uni-freiburg.de/src/download_segmentation_train.php",
        license_note="FSOCO public dataset; cite FSOCO paper and inspect downloaded package license/terms before redistribution.",
        why="Best public match for traffic cone instance segmentation; 1,517 segmentation images with cone masks.",
        size_note="~4GB; download separately with resume support.",
    ),
    "rugd": DatasetSpec(
        key="rugd",
        name="RUGD Robot Unstructured Ground Driving",
        kind="manual_large",
        source_url="https://rugd.vision/",
        license_note="Research dataset; cite RUGD IROS 2019. Inspect site/package terms before redistribution.",
        why="Off-road/unstructured semantic segmentation; useful for terrain, rock, log, water, vegetation, obstacle-like classes.",
        size_note="Raw frames ~5.3GB; annotations ~58.7MB. Prepare after cone/anomaly data.",
    ),
    "rellis_3d": DatasetSpec(
        key="rellis_3d",
        name="RELLIS-3D",
        kind="manual_large",
        source_url="https://www.unmannedlab.org/research/RELLIS-3D",
        license_note="Often distributed under non-commercial research terms; verify before use in deployment.",
        why="Off-road robot semantic segmentation; useful for orchard-like unstructured navigation backgrounds.",
        size_note="Large multimodal dataset; not first download target.",
    ),
}

RUGD_DOWNLOADS = {
    "sample": {
        "url": "https://rugd.vision/data/RUGD_sample-data.zip",
        "filename": "RUGD_sample-data.zip",
        "expected_size_note": "19.0MB",
    },
    "frames": {
        "url": "https://rugd.vision/data/RUGD_frames-with-annotations.zip",
        "filename": "RUGD_frames-with-annotations.zip",
        "expected_size_note": "5.3GB",
    },
    "annotations": {
        "url": "https://rugd.vision/data/RUGD_annotations.zip",
        "filename": "RUGD_annotations.zip",
        "expected_size_note": "58.7MB",
    },
}


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def get_json(url: str, *, params: dict[str, Any] | None = None, timeout: int = 60) -> Any:
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _remote_size(url: str, *, timeout: int = 60) -> int | None:
    try:
        r = requests.head(url, allow_redirects=True, timeout=timeout)
        if r.ok and r.headers.get("content-length"):
            return int(r.headers["content-length"])
    except Exception as e:
        logger.debug("Remote size check failed for %s: %s", url, e)
        return None
    return None


def download_file(
    url: str,
    out_path: Path,
    *,
    resume: bool = True,
    timeout: int = 60,
    max_attempts: int = 8,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    expected = _remote_size(url, timeout=timeout)
    last_status = None
    attempts = 0
    while attempts < max(1, int(max_attempts)):
        attempts += 1
        headers = {}
        mode = "wb"
        existing = out_path.stat().st_size if out_path.exists() else 0
        print(
            f"download attempt {attempts}/{max_attempts}: {out_path.name} "
            f"local={existing} expected={expected}",
            flush=True,
        )
        if expected is not None and existing >= expected > 0:
            return {
                "ok": True,
                "path": str(out_path),
                "bytes": existing,
                "expected_bytes": expected,
                "already_complete": True,
                "attempts": attempts - 1,
                "elapsed_sec": round(time.time() - started, 3),
            }
        if resume and existing > 0:
            headers["Range"] = f"bytes={existing}-"
            mode = "ab"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as r:
                last_status = r.status_code
                if r.status_code == 416:
                    return {
                        "ok": True,
                        "path": str(out_path),
                        "bytes": existing,
                        "expected_bytes": expected,
                        "status_code": r.status_code,
                        "already_complete": True,
                        "attempts": attempts,
                    }
                if r.status_code == 200 and mode == "ab":
                    # Server ignored range; restart to avoid appending a duplicate file.
                    mode = "wb"
                    existing = 0
                r.raise_for_status()
                bytes_written = existing
                last_progress = time.time()
                with out_path.open(mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        bytes_written += len(chunk)
                        now = time.time()
                        if now - last_progress >= 10:
                            pct = ""
                            if expected:
                                pct = f" ({bytes_written * 100.0 / expected:.2f}%)"
                            print(f"  {out_path.name}: {bytes_written} bytes{pct}", flush=True)
                            last_progress = now
            if expected is None or out_path.stat().st_size >= expected:
                break
        except Exception as exc:
            if attempts >= max(1, int(max_attempts)):
                raise
            print(
                f"retry {attempts}/{max_attempts} after {type(exc).__name__}; "
                f"local={out_path.stat().st_size if out_path.exists() else 0} expected={expected}",
                flush=True,
            )
            time.sleep(min(20, attempts * 2))
    return {
        "ok": True,
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "expected_bytes": expected,
        "status_code": last_status,
        "attempts": attempts,
        "elapsed_sec": round(time.time() - started, 3),
    }


def _download_hf_file(repo_id: str, repo_dir: Path, filename: str) -> dict[str, Any]:
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{quote(filename)}"
    target = repo_dir / filename
    res = download_file(url, target, resume=True)
    return {"file": filename, **res}


def download_hf_repo(
    repo_id: str,
    out_dir: Path,
    *,
    include_prefixes: list[str] | None = None,
    limit: int = 0,
    workers: int = 12,
) -> dict[str, Any]:
    api_url = f"https://huggingface.co/api/datasets/{repo_id}"
    info = get_json(api_url)
    siblings = info.get("siblings") or []
    files = [s.get("rfilename") for s in siblings if s.get("rfilename")]
    if include_prefixes:
        files = [f for f in files if any(f.startswith(prefix) for prefix in include_prefixes)]
    if limit > 0:
        files = files[:limit]

    repo_dir = out_dir / repo_id.replace("/", "__")
    repo_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
        futures = {executor.submit(_download_hf_file, repo_id, repo_dir, filename): filename for filename in files}
        for i, future in enumerate(as_completed(futures), 1):
            filename = futures[future]
            try:
                res = future.result()
                results.append(res)
                print(f"[{i}/{len(files)}] ok {filename} {res.get('bytes', 0)} bytes", flush=True)
            except Exception as exc:  # noqa: BLE001
                failures.append({"file": filename, "error": repr(exc)})
                print(f"[{i}/{len(files)}] fail {filename}: {exc}", flush=True)

    manifest = {
        "repo_id": repo_id,
        "api_url": api_url,
        "commit_sha": info.get("sha"),
        "downloads": info.get("downloads"),
        "tags": info.get("tags"),
        "file_count": len(files),
        "downloaded_count": len(results),
        "failure_count": len(failures),
        "results": results,
        "failures": failures,
    }
    write_text(repo_dir / "download_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


def extract_zip_safe(zip_path: Path, out_dir: Path) -> dict[str, Any]:
    started = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted_count = 0
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (out_dir / member.filename).resolve()
            if out_dir.resolve() not in target.parents and target != out_dir.resolve():
                raise RuntimeError(f"Unsafe zip member path: {member.filename}")
            zf.extract(member, out_dir)
            extracted_count += 1
    return {
        "zip_path": str(zip_path),
        "extract_dir": str(out_dir),
        "extracted_entries": extracted_count,
        "elapsed_sec": round(time.time() - started, 3),
    }


def download_rugd(out_dir: Path, *, include_large: bool, extract: bool) -> dict[str, Any]:
    dataset_dir = out_dir / "rugd"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    keys = ["sample"]
    if include_large:
        keys.extend(["frames", "annotations"])

    downloads: dict[str, Any] = {}
    extracts: dict[str, Any] = {}
    for key in keys:
        spec = RUGD_DOWNLOADS[key]
        target = dataset_dir / spec["filename"]
        downloads[key] = download_file(spec["url"], target, resume=True, timeout=180, max_attempts=20)
        downloads[key]["url"] = spec["url"]
        downloads[key]["expected_size_note"] = spec["expected_size_note"]
        if extract:
            try:
                extracts[key] = extract_zip_safe(target, dataset_dir / "extracted" / key)
            except Exception as exc:  # noqa: BLE001
                extracts[key] = {"zip_path": str(target), "ok": False, "error": repr(exc)}
                raise
    return {
        "prepared": True,
        "manual_large_dataset": False,
        "downloads": downloads,
        "extracts": extracts,
    }


def write_catalog(out_dir: Path) -> Path:
    catalog = {
        "created_for": "orchard ground obstacle segmentation sidecar",
        "selection_policy": [
            "prefer segmentation or masks over bbox-only",
            "prefer traffic cone / road obstacle / off-road robot datasets",
            "keep person-following ReID/YOLO main chain untouched",
            "verify license before redistribution or deployment",
        ],
        "datasets": {k: spec.__dict__ for k, spec in DATASETS.items()},
    }
    path = out_dir / "obstacle_public_dataset_catalog.json"
    write_text(path, json.dumps(catalog, ensure_ascii=False, indent=2))
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download vetted public obstacle datasets for orchard sidecar training.")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["road_anomaly_obstacle_21"],
        choices=sorted(DATASETS.keys()),
        help="Datasets to download/prepare. Large datasets should be downloaded deliberately.",
    )
    parser.add_argument("--limit-files", type=int, default=0, help="Debug limit for HF repo files.")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--fsoco", action="store_true", help="Actually download the ~4GB FSOCO segmentation archive.")
    parser.add_argument("--rugd", action="store_true", help="Actually download the large RUGD raw frames and annotations.")
    parser.add_argument("--extract", action="store_true", help="Extract downloaded zip files after download.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = write_catalog(out_dir)
    print(f"catalog={catalog_path}")

    summaries: dict[str, Any] = {}
    for key in args.datasets:
        spec = DATASETS[key]
        dataset_dir = out_dir / key
        dataset_dir.mkdir(parents=True, exist_ok=True)
        write_text(dataset_dir / "source_metadata.json", json.dumps(spec.__dict__, ensure_ascii=False, indent=2))
        if key == "road_anomaly_obstacle_21":
            summaries[key] = download_hf_repo(
                "kumuji/roadanomaly21_roadobstacle21",
                dataset_dir,
                limit=int(args.limit_files),
                workers=int(args.workers),
            )
        elif key == "fsoco_segmentation":
            if not args.fsoco:
                summaries[key] = {
                    "prepared": True,
                    "download_skipped": True,
                    "reason": "Pass --fsoco to download the ~4GB segmentation archive.",
                    "url": spec.source_url,
                    "target": str(dataset_dir / "fsoco_segmentation_train.zip"),
                }
            else:
                summaries[key] = download_file(spec.source_url, dataset_dir / "fsoco_segmentation_train.zip", resume=True, timeout=120)
        elif key == "rugd":
            summaries[key] = download_rugd(out_dir, include_large=bool(args.rugd), extract=bool(args.extract))
        else:
            summaries[key] = {"prepared": True, "manual_large_dataset": True, "url": spec.source_url}

    summary_path = out_dir / "download_summary.json"
    write_text(summary_path, json.dumps(summaries, ensure_ascii=False, indent=2))
    print(json.dumps({"summary_path": str(summary_path), "summaries": summaries}, ensure_ascii=False, indent=2)[:8000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
