"""Patch identity_manager.py and run_case_runtime_cli.py for visible switch guard.

Usage:
    python patch_visible_switch_guard_v1.py              # apply patch
    python patch_visible_switch_guard_v1.py --dry-run    # preview changes only
    python patch_visible_switch_guard_v1.py --rollback   # restore latest backup
"""
from __future__ import annotations

import argparse
import glob
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

rt = Path(__file__).resolve().parent
idm = rt / "identity_manager.py"
rcli = rt / "run_case_runtime_cli.py"

NEW_COMPETITIVE = """    def _is_competitive_challenger(
        self,
        *,
        best_track_id: int,
        best_score: float,
        current_track_id: int,
        current_score: float,
        candidate_context: dict[int, dict[str, object]] | None,
    ) -> bool:
        if best_track_id == current_track_id:
            return False
        if not candidate_context:
            return False

        best_ctx = candidate_context.get(int(best_track_id), {})
        current_ctx = candidate_context.get(int(current_track_id), {})

        best_reliable = not bool(best_ctx.get("merged_suspicious", False))
        current_reliable = not bool(current_ctx.get("merged_suspicious", False))
        current_suspicious = not current_reliable

        best_spatial = float(best_ctx.get("spatial_score", 0.0) or 0.0)
        current_spatial = float(current_ctx.get("spatial_score", 0.0) or 0.0)
        best_quality = float(best_ctx.get("quality_score", 0.0) or 0.0)
        current_quality = float(current_ctx.get("quality_score", 0.0) or 0.0)
        best_appearance = float(best_ctx.get("appearance_score", best_score) or best_score)
        current_appearance = float(current_ctx.get("appearance_score", current_score) or current_score)

        if best_appearance < self.reject_thresh:
            return False

        score_edge = float(best_score) - float(current_score)
        spatial_edge = best_spatial - current_spatial
        quality_edge = best_quality - current_quality
        appearance_edge = best_appearance - current_appearance

        # Never switch from a clean current visible track to a merged / overlap-risk challenger.
        if (not best_reliable) and current_reliable:
            return False

        # If both current and challenger look suspicious, keep the current track.
        # Let passive lost/reentry logic handle recovery instead of ping-pong switching.
        if (not best_reliable) and current_suspicious:
            return False

        # Clean challenger replacing a suspicious current track.
        if current_suspicious and best_reliable:
            if appearance_edge >= 0.06 and spatial_edge >= -0.02 and quality_edge >= -0.05:
                return True
            if score_edge >= 0.04 and spatial_edge >= 0.08 and quality_edge >= -0.02:
                return True
            return False

        # Clean-to-clean visible switching: require a stronger edge to avoid visible ping-pong.
        if appearance_edge >= 0.10 and spatial_edge >= 0.06 and quality_edge >= -0.02 and score_edge >= 0.03:
            return True
        if appearance_edge >= 0.08 and spatial_edge >= 0.12 and quality_edge >= 0.00 and score_edge >= 0.02:
            return True
        if spatial_edge >= 0.22 and quality_edge >= 0.08 and score_edge >= -0.01:
            return True

        return False

    def force_switch"""

NEW_EFFECTIVE = """        if registry_match and appearance >= 0.70:
            effective = appearance
        else:
            effective = 0.68 * appearance + 0.24 * spatial + 0.08 * float(quality["quality_score"])

        quality_reasons = set(quality.get("quality_reasons", []))
        if bool(quality.get("merged_suspicious", False)):
            effective -= 0.10
        if "same_frame_overlap_risk" in quality_reasons or "track_overlap" in quality_reasons:
            effective -= 0.06
        if "contained_lower_score_duplicate_like" in quality_reasons:
            effective -= 0.12

        effective = max(0.0, min(1.0, float(effective)))
        context[track_id] = {"""


def find_latest_backups() -> dict[str, Path | None]:
    result = {}
    for target_name in ("identity_manager.py", "run_case_runtime_cli.py"):
        pattern = str(rt / f"{target_name}.bak_*")
        candidates = sorted(glob.glob(pattern), reverse=True)
        result[target_name] = Path(candidates[0]) if candidates else None
    return result


def rollback():
    backups = find_latest_backups()
    restored = []
    for target_name, bak_path in backups.items():
        if bak_path is None:
            print(f"No backup found for {target_name}")
            continue
        target = rt / target_name
        shutil.copy2(bak_path, target)
        restored.append((target, bak_path))
    if not restored:
        print("Nothing to rollback.")
        return
    for target, bak in restored:
        print(f"rollback: {target} <- {bak}")


def apply_patch(dry_run: bool = False):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    idm_text = idm.read_text(encoding="utf-8")
    rcli_text = rcli.read_text(encoding="utf-8")

    idm_text2, n1 = re.subn(
        r"    def _is_competitive_challenger\([\s\S]*?\n    def force_switch",
        NEW_COMPETITIVE,
        idm_text,
        count=1,
    )
    if n1 != 1:
        raise RuntimeError("Failed to match identity_manager.py pattern")

    rcli_text2, n2 = re.subn(
        r"""        if registry_match and appearance >= 0\.70:
            effective = appearance
        else:
            effective = 0\.68 \* appearance \+ 0\.24 \* spatial \+ 0\.08 \* float\(quality\["quality_score"\]\)
        context\[track_id\] = \{""",
        NEW_EFFECTIVE,
        rcli_text,
        count=1,
    )
    if n2 != 1:
        raise RuntimeError("Failed to match run_case_runtime_cli.py pattern")

    if dry_run:
        print("[DRY RUN] Would patch:")
        print(f"  - {idm} ({n1} match)")
        print(f"  - {rcli} ({n2} match)")
        return

    # Backup before patching
    idm_bak = rt / f"identity_manager.py.bak_{stamp}"
    rcli_bak = rt / f"run_case_runtime_cli.py.bak_{stamp}"
    shutil.copy2(idm, idm_bak)
    shutil.copy2(rcli, rcli_bak)
    print(f"backup: {idm_bak}")
    print(f"backup: {rcli_bak}")

    # Patch first file
    idm.write_text(idm_text2, encoding="utf-8")
    print(f"patched: {idm}")

    # Patch second file; on failure, rollback first
    try:
        rcli.write_text(rcli_text2, encoding="utf-8")
        print(f"patched: {rcli}")
    except Exception:
        print("Second patch failed, rolling back first file...")
        shutil.copy2(idm_bak, idm)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Show what would be changed without modifying files.")
    parser.add_argument("--rollback", action="store_true", help="Restore the most recent backup of each target file.")
    args = parser.parse_args()

    if args.rollback:
        rollback()
        return

    apply_patch(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
