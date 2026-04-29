from pathlib import Path
import argparse

TARGETS = [
    "scripts/detector_mainline_common.py",
    "scripts/freeze_from_official_val.py",
    "scripts/bucket_orchard_frames_dense.py",
    "scripts/export_video_detection_json.py",
    "scripts/run_official_val.py",
    "scripts/run_val_dump.py",
    "scripts/train_industrial_sprint.py",
    "scripts/train_detector_mainline.py",
]

def classify(text: str, latest_run: str, latest_model: str, old_run: str) -> str:
    if latest_model in text or latest_run in text:
        return "current-candidate"
    if old_run in text:
        return "old-baseline"
    return "unrelated"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--latest-run", required=True)
    ap.add_argument("--latest-model", required=True)
    ap.add_argument("--old-baseline-run", required=True)
    args = ap.parse_args()

    root = Path(args.project_root).resolve()
    lines = ["# detector entry audit", ""]

    for rel in TARGETS:
        p = root / rel
        if not p.exists():
            status = "missing"
            extra = ""
        else:
            text = p.read_text(encoding="utf-8", errors="ignore")
            status = classify(text, args.latest_run, args.latest_model, args.old_baseline_run)
            tags = []
            if "CURRENT_MAINLINE_MODEL" in text:
                tags.append("contains CURRENT_MAINLINE_MODEL")
            if "CURRENT_MAINLINE_RUN" in text:
                tags.append("contains CURRENT_MAINLINE_RUN")
            if "CURRENT_BASE_MODEL" in text:
                tags.append("contains CURRENT_BASE_MODEL")
            extra = f" ({'; '.join(tags)})" if tags else ""
        lines.append(f"- `{rel}`: **{status}**{extra}")

    lines += [
        "",
        "## 结论",
        "- 后续 detector 收口动作一律显式传 latest model 绝对路径。",
        "- 不依赖 CURRENT_MAINLINE_MODEL。",
    ]

    out = root / "docs" / "detector_entry_audit_2026-04-21.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"AUDIT_MD={out}")

if __name__ == "__main__":
    main()
