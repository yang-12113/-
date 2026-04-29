from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


ROOT = Path(r"D:\orchard_farmer_group1")
DEFAULT_MSMT17_ROOT = ROOT / "reid" / "external_data" / "msmt17" / "MSMT17"
DEFAULT_OUT_DIR = ROOT / "reid" / "data" / "external_warmup" / "msmt17_mirror"


FILENAME_RE = re.compile(r"^(?P<pid>-?\d+)_c(?P<cam>\d+)")


def parse_pid_cam(path: Path) -> tuple[int, int] | None:
    match = FILENAME_RE.match(path.name)
    if not match:
        return None
    pid = int(match.group("pid"))
    cam = int(match.group("cam")) - 1
    if pid < 0:
        return None
    return pid, max(0, cam)


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_rows(msmt17_root: Path, part: str, split: str, pid_offset: int, camera_offset: int) -> list[dict[str, object]]:
    part_dir = msmt17_root / part
    if not part_dir.exists():
        raise FileNotFoundError(part_dir)
    rows: list[dict[str, object]] = []
    for img in sorted(part_dir.glob("*.jpg")):
        parsed = parse_pid_cam(img)
        if parsed is None:
            continue
        pid, cam = parsed
        rows.append(
            {
                "image_path": str(img),
                "person_id": pid_offset + pid,
                "camera_id": camera_offset + cam,
                "split": split,
                "source_image": str(img),
                "source_label": "msmt17_mirror",
                "frame_index": "",
                "bbox_xyxy": "",
                "width": "",
                "height": "",
                "note": f"public_reid_dataset=msmt17_mirror; original_pid={pid}; original_camera_id={cam}; mirror_experimental",
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Build project CSV manifests from the MSMT17 mirror layout.")
    parser.add_argument("--msmt17-root", default=str(DEFAULT_MSMT17_ROOT))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--pid-offset", type=int, default=200000)
    parser.add_argument("--camera-offset", type=int, default=200)
    args = parser.parse_args()

    msmt17_root = Path(args.msmt17_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    fieldnames = [
        "image_path",
        "person_id",
        "camera_id",
        "split",
        "source_image",
        "source_label",
        "frame_index",
        "bbox_xyxy",
        "width",
        "height",
        "note",
    ]

    train_rows = build_rows(msmt17_root, "bounding_box_train", "train", args.pid_offset, args.camera_offset)
    query_rows = build_rows(msmt17_root, "query", "query", args.pid_offset, args.camera_offset)
    gallery_rows = build_rows(msmt17_root, "bounding_box_test", "gallery", args.pid_offset, args.camera_offset)
    val_rows = query_rows + gallery_rows

    write_csv(out_dir / "train.csv", train_rows, fieldnames)
    write_csv(out_dir / "val.csv", val_rows, fieldnames)

    summary = {
        "msmt17_root": str(msmt17_root),
        "out_dir": str(out_dir),
        "train_csv": str(out_dir / "train.csv"),
        "val_csv": str(out_dir / "val.csv"),
        "train_rows": len(train_rows),
        "query_rows": len(query_rows),
        "gallery_rows": len(gallery_rows),
        "val_rows": len(val_rows),
        "train_ids": len({r["person_id"] for r in train_rows}),
        "val_ids": len({r["person_id"] for r in val_rows}),
        "pid_offset": args.pid_offset,
        "camera_offset": args.camera_offset,
        "license_status": "experimental mirror only; official MSMT17 agreement still recommended for formal use",
        "note": "External ReID warm-up candidate only. Not orchard true identity fine-tuning.",
    }
    (out_dir / "manifest_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
