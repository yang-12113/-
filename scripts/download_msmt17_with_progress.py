from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "reid" / "external_data" / "msmt17"
EXPECTED_MAIN_DIRS = ["MSMT17_V1", "MSMT17_V2"]


def _safe_member_dest(member, dest_dir: Path) -> Path:
    target = (dest_dir / member.name).resolve()
    dest_resolved = dest_dir.resolve()
    if not str(target).startswith(str(dest_resolved) + os.sep) and target != dest_resolved:
        raise ValueError(f"Path traversal detected: {member.name}")
    if hasattr(member, "issym") and member.issym():
        raise ValueError(f"Symlink in archive: {member.name}")
    if hasattr(member, "islnk") and member.islnk():
        raise ValueError(f"Hard link in archive: {member.name}")
    return target


def _safe_zip_member_dest(member_name: str, dest_dir: Path) -> Path:
    target = (dest_dir / member_name).resolve()
    dest_resolved = dest_dir.resolve()
    if not str(target).startswith(str(dest_resolved) + os.sep) and target != dest_resolved:
        raise ValueError(f"Path traversal detected: {member_name}")
    return target


def now_text() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def safe_print(text: str) -> None:
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "utf-8"
        safe = text.encode(encoding, errors="replace").decode(encoding, errors="replace")
        try:
            print(safe, flush=True)
        except OSError:
            pass
    except OSError:
        pass


def safe_name_from_url(url: str, fallback: str = "MSMT17_download") -> str:
    parsed = urlparse(url)
    name = Path(parsed.path).name
    if not name:
        name = fallback
    if "." not in name:
        name += ".zip"
    return name


def download_http(url: str, out_path: Path, status_path: Path, chunk_size: int = 1024 * 1024) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    resume_at = tmp_path.stat().st_size if tmp_path.exists() else 0
    headers = {"Range": f"bytes={resume_at}-"} if resume_at > 0 else {}

    with requests.get(url, stream=True, headers=headers, timeout=60) as response:
        response.raise_for_status()
        total_header = response.headers.get("Content-Length")
        total_remaining = int(total_header) if total_header and total_header.isdigit() else None
        total = resume_at + total_remaining if total_remaining is not None else None
        mode = "ab" if resume_at > 0 and response.status_code == 206 else "wb"
        if mode == "wb":
            resume_at = 0
        downloaded = resume_at
        last_print = 0.0
        with tmp_path.open(mode + "") as f:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                now = time.time()
                if now - last_print >= 1.0:
                    pct = (downloaded / total * 100.0) if total else None
                    status = {
                        "status": "downloading",
                        "source_url": url,
                        "out_path": str(out_path),
                        "downloaded_bytes": downloaded,
                        "total_bytes": total,
                        "percent": round(pct, 3) if pct is not None else None,
                        "updated_at_local": now_text(),
                    }
                    write_json(status_path, status)
                    if pct is not None:
                        safe_print(f"download {downloaded}/{total} bytes ({pct:.2f}%)")
                    else:
                        safe_print(f"download {downloaded} bytes")
                    last_print = now
    tmp_path.replace(out_path)
    payload = {
        "status": "downloaded",
        "source_url": url,
        "out_path": str(out_path),
        "size_bytes": out_path.stat().st_size,
        "updated_at_local": now_text(),
    }
    write_json(status_path, payload)
    return payload


def run_gdown(url: str, out_path: Path, status_path: Path) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    file_id_match = re.search(r"/d/([^/]+)", url) or re.search(r"[?&]id=([^&]+)", url)
    file_id = file_id_match.group(1) if file_id_match else url
    commands = [
        [sys.executable, "-m", "gdown", "--continue", "--fuzzy", url, "-O", str(out_path)],
        [sys.executable, "-m", "gdown", "--continue", file_id, "-O", str(out_path)],
    ]
    recent_failures = []
    for cmd in commands:
        final = _run_gdown_command(cmd, url, out_path, status_path)
        if final.get("returncode") == 0 and out_path.exists():
            return final
        recent_failures.append(final)
    write_json(
        status_path,
        {
            "status": "failed",
            "source_url": url,
            "out_path": str(out_path),
            "attempts": recent_failures,
            "updated_at_local": now_text(),
        },
    )
    raise RuntimeError("gdown failed for all supported command variants")


def _run_gdown_command(cmd: list[str], url: str, out_path: Path, status_path: Path) -> dict:
    payload = {
        "status": "gdown_started",
        "source_url": url,
        "out_path": str(out_path),
        "command": cmd,
        "updated_at_local": now_text(),
    }
    write_json(status_path, payload)
    safe_print("running: " + " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    assert proc.stdout is not None
    log_lines = []
    for line in proc.stdout:
        safe_print(line.rstrip())
        log_lines.append(line.rstrip())
        if len(log_lines) > 200:
            log_lines = log_lines[-200:]
        write_json(
            status_path,
            {
                "status": "gdown_running",
                "source_url": url,
                "out_path": str(out_path),
                "recent_log": log_lines[-20:],
                "updated_at_local": now_text(),
            },
        )
    ret = proc.wait()
    final = {
        "status": "downloaded" if ret == 0 and out_path.exists() else "failed",
        "returncode": ret,
        "source_url": url,
        "out_path": str(out_path),
        "size_bytes": out_path.stat().st_size if out_path.exists() else 0,
        "recent_log": log_lines[-50:],
        "updated_at_local": now_text(),
    }
    write_json(status_path, final)
    return final


def extract_archive(archive_path: Path, dataset_root: Path, status_path: Path) -> dict:
    if not archive_path.exists():
        raise FileNotFoundError(archive_path)
    dataset_root.mkdir(parents=True, exist_ok=True)
    with archive_path.open("rb") as f:
        magic = f.read(4)
    if magic.startswith(b"\x1f\x8b") or tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path, "r:*") as tf:
            members = tf.getmembers()
            total = len(members)
            for idx, member in enumerate(members, start=1):
                _safe_member_dest(member, dataset_root)
                tf.extract(member, dataset_root)
                if idx == 1 or idx % 200 == 0 or idx == total:
                    pct = idx / max(1, total) * 100.0
                    write_json(
                        status_path,
                        {
                            "status": "extracting",
                            "archive_path": str(archive_path),
                            "archive_format": "tar",
                            "dataset_root": str(dataset_root),
                            "extracted_members": idx,
                            "total_members": total,
                            "percent": round(pct, 3),
                            "updated_at_local": now_text(),
                        },
                    )
                    safe_print(f"extract {idx}/{total} ({pct:.2f}%)")
        payload = validate_msmt17(dataset_root)
        payload["status"] = "extracted_and_validated" if payload["valid"] else "extracted_but_validation_failed"
        write_json(status_path, payload)
        return payload
    if not (archive_path.suffix.lower() == ".zip" and magic.startswith(b"PK")):
        raise ValueError(f"Unsupported archive format or extension mismatch: {archive_path}")
    with zipfile.ZipFile(archive_path, "r") as zf:
        names = zf.namelist()
        total = len(names)
        for idx, member in enumerate(names, start=1):
            _safe_zip_member_dest(member, dataset_root)
            zf.extract(member, dataset_root)
            if idx == 1 or idx % 200 == 0 or idx == total:
                pct = idx / max(1, total) * 100.0
                write_json(
                    status_path,
                    {
                        "status": "extracting",
                        "archive_path": str(archive_path),
                        "dataset_root": str(dataset_root),
                        "extracted_members": idx,
                        "total_members": total,
                        "percent": round(pct, 3),
                        "updated_at_local": now_text(),
                    },
                )
                safe_print(f"extract {idx}/{total} ({pct:.2f}%)")
    payload = validate_msmt17(dataset_root)
    payload["status"] = "extracted_and_validated" if payload["valid"] else "extracted_but_validation_failed"
    write_json(status_path, payload)
    return payload


def validate_msmt17(dataset_root: Path) -> dict:
    found = []
    for main_dir in EXPECTED_MAIN_DIRS:
        base = dataset_root / main_dir
        if not base.exists():
            continue
        train_dirs = [base / "train", base / "mask_train_v2"]
        test_dirs = [base / "test", base / "mask_test_v2"]
        checks = {
            "base": str(base),
            "list_train": (base / "list_train.txt").exists(),
            "list_val": (base / "list_val.txt").exists(),
            "list_query": (base / "list_query.txt").exists(),
            "list_gallery": (base / "list_gallery.txt").exists(),
            "train_dir_exists": any(p.exists() for p in train_dirs),
            "test_dir_exists": any(p.exists() for p in test_dirs),
        }
        checks["valid"] = all(v for k, v in checks.items() if k not in {"base"})
        found.append(checks)
    alternative_dir = dataset_root / "MSMT17"
    alternative_counts = {}
    if alternative_dir.exists():
        for part in ["bounding_box_train", "bounding_box_test", "query"]:
            part_dir = alternative_dir / part
            alternative_counts[part] = len(list(part_dir.glob("*.jpg"))) if part_dir.exists() else 0
    return {
        "dataset_root": str(dataset_root),
        "valid": any(item.get("valid") for item in found) or sum(alternative_counts.values()) > 0,
        "versions": found,
        "alternative_layout": "MSMT17/{bounding_box_train,bounding_box_test,query}" if alternative_counts else None,
        "alternative_counts": alternative_counts,
        "updated_at_local": now_text(),
    }


def write_pending_status(root: Path, status_path: Path) -> dict:
    payload = {
        "status": "pending_official_download_link",
        "dataset_root": str(root),
        "official_dataset_page": "https://www.pkuvmc.com/dataset/dataset.html",
        "release_agreement": str(root / "docs" / "RELEASE_AGREEMENT-MSMT17.pdf"),
        "note": "Official PKU VMC page requires sending signed agreement to request a download link. Provide the received URL to --url or --gdrive-url.",
        "updated_at_local": now_text(),
    }
    write_json(status_path, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Download/extract/validate MSMT17 with progress status.")
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--url", default="", help="Direct HTTP/HTTPS archive URL.")
    parser.add_argument("--gdrive-url", default="", help="Google Drive share URL; uses gdown with progress.")
    parser.add_argument("--local-archive", default="", help="Already downloaded archive path to extract/validate.")
    parser.add_argument("--out-name", default="", help="Output archive filename under root/downloads.")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    downloads = root / "downloads"
    logs = root / "logs"
    status_path = logs / "msmt17_download_status.json"
    root.mkdir(parents=True, exist_ok=True)
    downloads.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    if args.validate_only:
        payload = validate_msmt17(root)
        write_json(status_path, payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["valid"] else 2

    if not args.url and not args.gdrive_url and not args.local_archive:
        write_pending_status(root, status_path)
        return 0

    archive_path: Path
    if args.local_archive:
        archive_path = Path(args.local_archive).resolve()
        if not archive_path.exists():
            raise FileNotFoundError(archive_path)
        target = downloads / archive_path.name
        if archive_path != target:
            shutil.copy2(archive_path, target)
            archive_path = target
        write_json(status_path, {"status": "local_archive_ready", "archive_path": str(archive_path), "updated_at_local": now_text()})
    elif args.gdrive_url:
        name = args.out_name or "MSMT17.zip"
        archive_path = downloads / name
        run_gdown(args.gdrive_url, archive_path, status_path)
    else:
        name = args.out_name or safe_name_from_url(args.url)
        archive_path = downloads / name
        download_http(args.url, archive_path, status_path)

    if args.extract:
        extract_archive(archive_path, root, status_path)
    else:
        payload = validate_msmt17(root)
        payload["archive_path"] = str(archive_path)
        payload["status"] = "archive_ready_validation_" + ("ok" if payload["valid"] else "pending_extract")
        write_json(status_path, payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
