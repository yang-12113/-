from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(r"D:\orchard_farmer_group1")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def copy_hash_aware(key: str, source: Path, dest: Path, timestamp: str) -> dict[str, Any]:
    if not source.exists():
        raise FileNotFoundError(f"Missing source for {key}: {source}")
    source = source.resolve()
    dest = dest.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    source_hash = sha256_file(source)
    previous_hash = sha256_file(dest) if dest.exists() else None
    stale_backup_path = None

    if previous_hash == source_hash:
        action = "unchanged"
    elif dest.exists():
        stale_backup = dest.with_name(f"{dest.name}.stale_{timestamp}_{previous_hash[:12]}")
        shutil.copy2(dest, stale_backup)
        shutil.copy2(source, dest)
        action = "replaced"
        stale_backup_path = str(stale_backup)
    else:
        shutil.copy2(source, dest)
        action = "created"

    return {
        "key": key,
        "source_path": str(source),
        "snapshot_path": str(dest),
        "action": action,
        "size_bytes": dest.stat().st_size,
        "source_sha256": source_hash,
        "snapshot_sha256": sha256_file(dest),
        "previous_sha256": previous_hash,
        "stale_backup_path": stale_backup_path,
        "updated_at_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def preserve_generated_if_changed(path: Path, new_bytes: bytes, timestamp: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    old_hash = sha256_file(path)
    new_hash = hashlib.sha256(new_bytes).hexdigest()
    if old_hash == new_hash:
        return None
    backup = path.with_name(f"{path.name}.stale_{timestamp}_{old_hash[:12]}")
    shutil.copy2(path, backup)
    return {
        "path": str(path.resolve()),
        "action": "replaced",
        "previous_sha256": old_hash,
        "new_sha256": new_hash,
        "stale_backup_path": str(backup.resolve()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync current detector winner into a hash-aware working baseline snapshot.")
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    docs = root / "docs"
    runtime_entry_path = docs / "current_detector_runtime_entry.json"
    runtime_entry = read_json(runtime_entry_path)
    run_name = runtime_entry.get("current_detector_run")
    model_path = Path(runtime_entry.get("current_detector_model", "")).resolve()
    winner = runtime_entry.get("winner_by_map50_95")
    if not run_name:
        raise RuntimeError(f"Missing current_detector_run in {runtime_entry_path}")
    if winner and winner != run_name:
        raise RuntimeError(f"Detector pointer split: current_detector_run={run_name}, winner_by_map50_95={winner}")

    run_dir = root / "runs" / run_name
    out_dir = Path(args.out_dir).resolve() if args.out_dir else root / "handoff" / "working_baselines" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = now_stamp()

    sources = {
        "best_pt": model_path,
        "last_pt": run_dir / "weights" / "last.pt",
        "args_yaml": run_dir / "args.yaml",
        "results_csv": run_dir / "results.csv",
        "official_val_json": docs / f"official_val__{run_name}.json",
        "strict_compare_json": docs / "detector_candidate_vs_baseline_strict_compare.json",
        "runtime_entry_json": runtime_entry_path,
        "handoff_entry_json": docs / "detector_handoff_entry.json",
        "predict_index_json": docs / "detector_candidate_predict_index.json",
        "freeze_manifest_json": root / "handoff" / "candidates" / run_name / "manifest" / "freeze_manifest.json",
    }
    dest_names = {
        "best_pt": "best.pt",
        "last_pt": "last.pt",
        "args_yaml": "args.yaml",
        "results_csv": "results.csv",
        "official_val_json": f"official_val__{run_name}.json",
        "strict_compare_json": "detector_candidate_vs_baseline_strict_compare.json",
        "runtime_entry_json": "current_detector_runtime_entry.json",
        "handoff_entry_json": "detector_handoff_entry.json",
        "predict_index_json": "detector_candidate_predict_index.json",
        "freeze_manifest_json": "freeze_manifest.json",
    }

    file_records = [
        copy_hash_aware(key, source, out_dir / dest_names[key], timestamp)
        for key, source in sources.items()
    ]

    hashes_path = out_dir / "snapshot_hashes.csv"
    manifest_path = out_dir / "snapshot_manifest.json"

    hash_rows = [
        {
            "key": row["key"],
            "source_path": row["source_path"],
            "snapshot_path": row["snapshot_path"],
            "action": row["action"],
            "size_bytes": row["size_bytes"],
            "source_sha256": row["source_sha256"],
            "snapshot_sha256": row["snapshot_sha256"],
            "previous_sha256": row["previous_sha256"] or "",
            "stale_backup_path": row["stale_backup_path"] or "",
        }
        for row in file_records
    ]
    csv_text_lines: list[str] = []
    from io import StringIO

    csv_buffer = StringIO()
    writer = csv.DictWriter(csv_buffer, fieldnames=list(hash_rows[0].keys()), lineterminator="\n")
    writer.writeheader()
    writer.writerows(hash_rows)
    csv_text = csv_buffer.getvalue()

    generated_replacements = []
    replacement = preserve_generated_if_changed(hashes_path, csv_text.encode("utf-8"), timestamp)
    if replacement:
        generated_replacements.append(replacement)
    hashes_path.write_text(csv_text, encoding="utf-8")

    manifest = {
        "run_name": run_name,
        "snapshot_dir": str(out_dir.resolve()),
        "created_at_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_runtime_entry": str(runtime_entry_path.resolve()),
        "file_count": len(file_records),
        "files": file_records,
        "generated_files": {
            "snapshot_hashes_csv": str(hashes_path.resolve()),
            "snapshot_manifest_json": str(manifest_path.resolve()),
        },
        "generated_replacements": generated_replacements,
        "note": "Hash-aware working baseline snapshot. Existing differing files are preserved as stale backups before replacement.",
    }
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    replacement = preserve_generated_if_changed(manifest_path, manifest_bytes, timestamp)
    if replacement:
        generated_replacements.append(replacement)
        manifest["generated_replacements"] = generated_replacements
        manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
