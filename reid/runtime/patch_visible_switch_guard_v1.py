from pathlib import Path
import re
from datetime import datetime

rt = Path(r"D:\orchard_farmer_group1\reid\runtime")
idm = rt / "identity_manager.py"
rcli = rt / "run_case_runtime_cli.py"

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
idm_bak = rt / f"identity_manager.py.bak_{stamp}"
rcli_bak = rt / f"run_case_runtime_cli.py.bak_{stamp}"

idm_text = idm.read_text(encoding="utf-8")
rcli_text = rcli.read_text(encoding="utf-8")

idm_bak.write_text(idm_text, encoding="utf-8")
rcli_bak.write_text(rcli_text, encoding="utf-8")

new_competitive = """    def _is_competitive_challenger(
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

idm_text2, n1 = re.subn(
    r"    def _is_competitive_challenger\([\s\S]*?\n    def force_switch",
    new_competitive,
    idm_text,
    count=1,
)

if n1 != 1:
    raise RuntimeError("Failed to patch identity_manager.py")

new_effective = """        if registry_match and appearance >= 0.70:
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

rcli_text2, n2 = re.subn(
    r"""        if registry_match and appearance >= 0\.70:
            effective = appearance
        else:
            effective = 0\.68 \* appearance \+ 0\.24 \* spatial \+ 0\.08 \* float\(quality\["quality_score"\]\)
        context\[track_id\] = \{""",
    new_effective,
    rcli_text,
    count=1,
)

if n2 != 1:
    raise RuntimeError("Failed to patch run_case_runtime_cli.py")

idm.write_text(idm_text2, encoding="utf-8")
rcli.write_text(rcli_text2, encoding="utf-8")

print("patched:", idm)
print("backup :", idm_bak)
print("patched:", rcli)
print("backup :", rcli_bak)
