from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

from reid_identity_tools import collect_identity_stats, serialize_identity_stats, summarize_identity_stats


ROOT = Path(r"D:\orchard_farmer_group1")
LOGGER = logging.getLogger("reid_build_reviewed_round2_manifest")
SOURCE_CONFIG = {
    "orchard_video": {
        "manifest_csv": ROOT / "reid" / "round2_orchard_v2" / "cluster_manifest.csv",
        "camera_id": 0,
        "real_camera_id": "orchard_video",
        "source_clip": "orchard_video",
    },
    "car_video": {
        "manifest_csv": ROOT / "reid" / "round2_car_v1" / "cluster_manifest.csv",
        "camera_id": 1,
        "real_camera_id": "car_video",
        "source_clip": "car_video",
    },
    "frames_dense": {
        "manifest_csv": ROOT / "reid" / "round2_dense_v1" / "cluster_manifest.csv",
        "camera_id": 2,
        "real_camera_id": "frames_dense",
        "source_clip": "frames_dense",
    },
}


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a reviewed round2 ReID manifest from manually selected cluster groups.")
    parser.add_argument(
        "--groups-json",
        default=r"D:\orchard_farmer_group1\reid\data\reviewed_round2\identity_groups.seed.json",
    )
    parser.add_argument(
        "--output-csv",
        default=r"D:\orchard_farmer_group1\reid\data\reviewed_round2\reviewed_round2_manifest.csv",
    )
    parser.add_argument("--output-jsonl", default="")
    parser.add_argument("--stats-json", default="")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_cluster_rows() -> dict[tuple[str, int], list[dict[str, str]]]:
    grouped: dict[tuple[str, int], list[dict[str, str]]] = {}
    for source_name, cfg in SOURCE_CONFIG.items():
        manifest_csv = cfg["manifest_csv"]
        if not manifest_csv.exists():
            raise FileNotFoundError(f"Missing cluster manifest: {manifest_csv}")
        with manifest_csv.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            for row in reader:
                cluster_id = int(row["cluster_id"])
                grouped.setdefault((source_name, cluster_id), []).append(row)
    return grouped


def parse_cluster_key(cluster_key: str) -> tuple[str, int]:
    source_name, cluster_id_text = cluster_key.split("::", 1)
    if source_name not in SOURCE_CONFIG:
        raise KeyError(f"Unknown source bucket: {source_name}")
    return source_name, int(cluster_id_text)


def build_manifest_rows(groups_doc: dict[str, object], cluster_rows: dict[tuple[str, int], list[dict[str, str]]]) -> list[dict[str, object]]:
    groups = list(groups_doc.get("groups", []))
    rows: list[dict[str, object]] = []

    for group_index, group in enumerate(groups):
        person_id = int(group.get("person_id", group_index))
        label = str(group.get("label") or f"reviewed_group_{person_id:03d}")
        members = list(group.get("members", []))
        if not members:
            raise ValueError(f"Group {label} has no members.")

        for cluster_key in members:
            source_name, cluster_id = parse_cluster_key(str(cluster_key))
            key = (source_name, cluster_id)
            if key not in cluster_rows:
                raise KeyError(f"Cluster not found: {cluster_key}")

            cfg = SOURCE_CONFIG[source_name]
            for src_row in cluster_rows[key]:
                crop_path = Path(src_row["img_path"]).resolve()
                if not crop_path.exists():
                    raise FileNotFoundError(f"Missing crop image: {crop_path}")

                if source_name == "frames_dense":
                    source_image = str(Path(src_row["source_frame"]).resolve())
                    source_segment = Path(source_image).stem
                    frame_index = src_row["source_frame"]
                else:
                    frame_number = int(src_row["frame_index"])
                    source_image = f"{source_name}::frame={frame_number:06d}"
                    source_segment = f"{source_name}::frame={frame_number:06d}"
                    frame_index = src_row["frame_index"]

                rows.append(
                    {
                        "image_path": str(crop_path),
                        "person_id": person_id,
                        "camera_id": cfg["camera_id"],
                        "real_camera_id": cfg["real_camera_id"],
                        "split": "reviewed_raw",
                        "source_image": source_image,
                        "source_rel_image": "",
                        "source_label": "",
                        "source_clip": cfg["source_clip"],
                        "source_segment": source_segment,
                        "frame_index": frame_index,
                        "bbox_xyxy": src_row.get("bbox_xyxy") or "",
                        "width": "",
                        "height": "",
                        "identity_verified": 1,
                        "identity_source": "round2_review_seed",
                        "review_cluster_key": cluster_key,
                        "note": f"reviewed_identity_label={label}",
                    }
                )

    rows.sort(key=lambda row: (int(row["person_id"]), str(row["image_path"]).lower()))
    return rows


def main() -> int:
    args = parse_args()
    configure_logging(args.verbose)

    groups_json = Path(args.groups_json).resolve()
    output_csv = Path(args.output_csv).resolve()
    output_jsonl = Path(args.output_jsonl).resolve() if args.output_jsonl else output_csv.with_suffix(".jsonl")
    stats_json = Path(args.stats_json).resolve() if args.stats_json else output_csv.with_name(output_csv.stem + "_stats.json")

    if not groups_json.exists():
        LOGGER.error("Groups JSON not found: %s", groups_json)
        return 2

    groups_doc = read_json(groups_json)
    cluster_rows = load_cluster_rows()
    manifest_rows = build_manifest_rows(groups_doc, cluster_rows)
    pid_stats = collect_identity_stats(manifest_rows)

    fieldnames = [
        "image_path",
        "person_id",
        "camera_id",
        "real_camera_id",
        "split",
        "source_image",
        "source_rel_image",
        "source_label",
        "source_clip",
        "source_segment",
        "frame_index",
        "bbox_xyxy",
        "width",
        "height",
        "identity_verified",
        "identity_source",
        "review_cluster_key",
        "note",
    ]

    ensure_parent(output_csv)
    with output_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    with output_jsonl.open("w", encoding="utf-8", newline="\n") as file:
        for row in manifest_rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "groups_json": str(groups_json),
        "output_csv": str(output_csv),
        "output_jsonl": str(output_jsonl),
        "rows": len(manifest_rows),
        "identity_summary": summarize_identity_stats(pid_stats),
        "person_id_examples": serialize_identity_stats(pid_stats, limit=20),
    }
    ensure_parent(stats_json)
    stats_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    LOGGER.info("Built reviewed manifest: %s rows", len(manifest_rows))
    LOGGER.info("output_csv=%s", output_csv)
    LOGGER.info("stats_json=%s", stats_json)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
