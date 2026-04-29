from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MARS_ROOT = PROJECT_ROOT / "reid" / "external_data" / "mars"
DEFAULT_OUT_MD = PROJECT_ROOT / "docs" / "reid_dataset_readiness_report_20260425.md"
DEFAULT_OUT_JSON = PROJECT_ROOT / "docs" / "reid_dataset_readiness_report_20260425.json"


PUBLIC_DATASETS: list[dict[str, Any]] = [
    {
        "name": "MARS",
        "type": "video-based person ReID",
        "identity_labels": True,
        "orchard_fit": "medium",
        "fine_tune_use": "runtime warm-up / general pedestrian ReID baseline",
        "risk": "urban surveillance domain; not orchard clothing/occlusion distribution",
        "license_note": "check official dataset terms before redistribution",
        "source": "https://github.com/liangzheng06/MARS-evaluation",
    },
    {
        "name": "Market1501",
        "type": "image-based person ReID",
        "identity_labels": True,
        "orchard_fit": "low-medium",
        "fine_tune_use": "benchmark comparison, not orchard-specific fine-tune target",
        "risk": "campus multi-camera domain; images not video tracklets",
        "license_note": "academic benchmark; verify terms",
        "source": "https://zheng-lab.cecs.anu.edu.au/Project/project_reid.html",
    },
    {
        "name": "MSMT17",
        "type": "large-scale person ReID",
        "identity_labels": True,
        "orchard_fit": "medium",
        "fine_tune_use": "strong cross-scene pretraining candidate",
        "risk": "still not agriculture; larger training cost",
        "license_note": "verify official distribution terms",
        "source": "https://arxiv.org/abs/1711.08565",
    },
    {
        "name": "Occluded-DukeMTMC",
        "type": "occluded person ReID",
        "identity_labels": True,
        "orchard_fit": "medium",
        "fine_tune_use": "occlusion robustness comparison",
        "risk": "DukeMTMC derivatives may have licensing/ethics constraints",
        "license_note": "do not use without confirming current legal/ethical status",
        "source": "https://github.com/lightas/Occluded-DukeMTMC-Dataset",
    },
    {
        "name": "AG-ReID / AG-ReID.v2",
        "type": "aerial-ground person ReID",
        "identity_labels": True,
        "orchard_fit": "medium for viewpoint variation",
        "fine_tune_use": "only if accessible and terms allow; useful for viewpoint domain gap",
        "risk": "aerial-ground viewpoint differs from robot ground camera",
        "license_note": "check release status and license",
        "source": "https://arxiv.org/abs/2303.08597",
    },
    {
        "name": "LUPerson / Person30K",
        "type": "large-scale person ReID pretraining",
        "identity_labels": "varies/noisy or pretraining labels",
        "orchard_fit": "medium for generalization",
        "fine_tune_use": "pretraining/model selection, not orchard identity ground truth",
        "risk": "large data and license constraints; not a substitute for orchard target labels",
        "license_note": "verify official terms before use",
        "source": "https://arxiv.org/abs/2012.03753",
    },
    {
        "name": "Generic agriculture/orchard person detection datasets",
        "type": "detection/tracking, usually not ReID",
        "identity_labels": False,
        "orchard_fit": "high for detector, low for ReID unless identities are annotated",
        "fine_tune_use": "detector training or crop-domain adaptation only",
        "risk": "must not be treated as ReID identity labels",
        "license_note": "dataset-specific",
        "source": "search required per dataset",
    },
]


def _image_files(root: Path):
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        yield from root.rglob(ext)


def _mars_pid_from_name(path: Path) -> str | None:
    match = re.match(r"^([-\d]{4})", path.name)
    if not match:
        return None
    pid = match.group(1)
    if pid in {"-001", "0000"}:
        return None
    return pid


def scan_mars(root: Path) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "path": str(root),
        "exists": root.exists(),
        "subsets": {},
        "zip_files": [],
        "summary_json": None,
    }
    if not root.exists():
        return payload
    for item in root.glob("*.zip"):
        payload["zip_files"].append(
            {"path": str(item), "size_bytes": item.stat().st_size, "mtime_local": datetime.fromtimestamp(item.stat().st_mtime).isoformat(sep=" ")}
        )
    summary = root / "mars_prepare_summary.json"
    if summary.exists():
        try:
            payload["summary_json"] = json.loads(summary.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            payload["summary_json_error"] = repr(exc)

    for subset in ("bbox_train", "bbox_test"):
        subset_root = root / subset
        files = list(_image_files(subset_root)) if subset_root.exists() else []
        pid_counts = Counter()
        for path in files:
            pid = _mars_pid_from_name(path)
            if pid is not None:
                pid_counts[pid] += 1
        payload["subsets"][subset] = {
            "path": str(subset_root),
            "exists": subset_root.exists(),
            "image_count": len(files),
            "identity_count_estimate": len(pid_counts),
            "min_images_per_identity": min(pid_counts.values()) if pid_counts else None,
            "max_images_per_identity": max(pid_counts.values()) if pid_counts else None,
        }
    return payload


def scan_orchard_reid_assets(root: Path) -> dict[str, Any]:
    candidates = [
        root / "reid" / "data",
        root / "reid" / "outputs",
        root / "docs" / "delivery",
    ]
    manifests = []
    for base in candidates:
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".csv", ".json", ".jsonl"} and "reid" in path.name.lower():
                manifests.append({"path": str(path), "size_bytes": path.stat().st_size})
    return {
        "manifests_found": manifests[:200],
        "manifest_count": len(manifests),
        "warning": "Presence of crop manifests is not proof of true identity labels; QA must verify each pid spans real identity across frames/segments.",
    }


def build_report(payload: dict[str, Any]) -> str:
    mars = payload["local_mars"]
    lines = [
        "# ReID Dataset Readiness Report",
        "",
        f"Generated: {payload['generated_at_local']}",
        "",
        "## 1. Local MARS Status",
        "",
        f"- Path: `{mars['path']}`",
        f"- Exists: `{mars['exists']}`",
        f"- Zip files: `{len(mars.get('zip_files', []))}`",
    ]
    for subset, row in mars.get("subsets", {}).items():
        lines.extend(
            [
                f"- `{subset}`: exists=`{row['exists']}`, images=`{row['image_count']}`, identity_count_estimate=`{row['identity_count_estimate']}`, min/max images per identity=`{row['min_images_per_identity']}/{row['max_images_per_identity']}`",
            ]
        )
    lines.extend(
        [
            "",
            "Conclusion: MARS is usable as an external warm-up/general pedestrian ReID baseline. It is not orchard-specific and cannot close the orchard identity fine-tune gap by itself.",
            "",
            "## 2. Public Dataset Suitability",
            "",
            "| Dataset | Identity labels | Orchard fit | Recommended use | Risk | Source |",
            "|---|---:|---|---|---|---|",
        ]
    )
    for row in payload["public_datasets"]:
        lines.append(
            f"| {row['name']} | {row['identity_labels']} | {row['orchard_fit']} | {row['fine_tune_use']} | {row['risk']} | {row['source']} |"
        )
    lines.extend(
        [
            "",
            "## 3. Orchard Fine-tune Gate",
            "",
            "Fine-tuning is recommended only after true orchard identity labels exist. Do not use detection crops, image stems, or same-frame grouping as identity labels.",
            "",
            "Minimum orchard ReID label requirements:",
            "",
            "- Each `person_id` must represent one real person verified by human review.",
            "- Each train identity should span at least two frames/segments; validation identities must span enough sources to test re-entry.",
            "- Same-frame multiple people must never share one identity unless manually confirmed impossible in this project context.",
            "- Store `source_video`, `frame_index`, `bbox_xyxy`, `person_id`, `segment_id`, and reviewer provenance.",
            "",
            "Recommended training route after user approval:",
            "",
            "1. Build reviewed orchard identity manifest from `D:\\数据测试集` and existing orchard videos.",
            "2. Run dataset QA: single-source pid rejection, same-frame collision checks, crop audit, train/val identity split.",
            "3. Fine-tune OSNet from current MARS warm-up checkpoint.",
            "4. Promote checkpoint only if it beats MARS x0.25 on case regression and cross-video invariant audit.",
            "",
            "## 4. Local Orchard Asset Warning",
            "",
            payload["orchard_assets"]["warning"],
            "",
            f"- Candidate ReID manifests found: `{payload['orchard_assets']['manifest_count']}`",
        ]
    )
    for item in payload["orchard_assets"]["manifests_found"][:30]:
        lines.append(f"- `{item['path']}` ({item['size_bytes']} bytes)")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit local and public ReID dataset readiness without downloading or training.")
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--mars-root", default=str(MARS_ROOT))
    parser.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    payload = {
        "generated_at_local": datetime.now().isoformat(sep=" ", timespec="seconds"),
        "project_root": str(root),
        "local_mars": scan_mars(Path(args.mars_root).resolve()),
        "public_datasets": PUBLIC_DATASETS,
        "orchard_assets": scan_orchard_reid_assets(root),
        "training_allowed": False,
        "note": "This audit does not download datasets and does not train models.",
    }
    out_json = Path(args.out_json).resolve()
    out_md = Path(args.out_md).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(build_report(payload), encoding="utf-8")
    print(json.dumps({"ok": True, "out_md": str(out_md), "out_json": str(out_json)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
