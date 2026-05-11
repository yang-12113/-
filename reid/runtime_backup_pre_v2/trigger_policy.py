from schemas import ReIDEvent

try:
    from calibration import pick_calibration_value
except ImportError:
    from .calibration import pick_calibration_value


class TriggerPolicy:
    def __init__(
        self,
        calibration_values=None,
        refresh_gap=None,
        reentry_cooldown=None,
        min_lost_age_for_recheck=None,
        max_candidates=None,
    ):
        cfg = calibration_values or {}
        self.refresh_gap = int(pick_calibration_value(refresh_gap, cfg, "refresh_gap", 4))
        self.reentry_cooldown = int(pick_calibration_value(reentry_cooldown, cfg, "reentry_cooldown", 2))
        self.min_lost_age_for_recheck = int(
            pick_calibration_value(min_lost_age_for_recheck, cfg, "min_lost_age_for_recheck", 2)
        )
        self.max_candidates = max_candidates
        self.last_fire = {}

    def _can_fire(self, key, frame_index, gap):
        last = self.last_fire.get(key, -10**9)
        if frame_index - last >= gap:
            self.last_fire[key] = frame_index
            return True
        return False

    def _pick_candidates(self, tracks):
        ids = [t.track_id for t in tracks]
        if self.max_candidates is not None:
            ids = ids[:self.max_candidates]
        return ids

    def make_events(self, frame_index, tracks, target_state):
        events = []
        all_ids = self._pick_candidates(tracks)

        if target_state.visibility_state == "UNBOUND" and len(all_ids) > 0:
            if self._can_fire("init_bind", frame_index, 1):
                events.append(
                    ReIDEvent(
                        frame_index=frame_index,
                        event_type="INIT_BIND_CONFIRM",
                        candidate_track_ids=all_ids,
                        reason="target state is UNBOUND",
                    )
                )

        if target_state.visibility_state in ("BOUND_LOST", "BOUND_UNCERTAIN") and len(all_ids) > 0:
            if target_state.lost_age >= self.min_lost_age_for_recheck:
                if self._can_fire("reentry", frame_index, self.reentry_cooldown):
                    events.append(
                        ReIDEvent(
                            frame_index=frame_index,
                            event_type="REENTRY_RECHECK",
                            candidate_track_ids=all_ids,
                            reason=f"state={target_state.visibility_state}, lost_age={target_state.lost_age}",
                        )
                    )

        if target_state.target_locked and target_state.target_track_id is not None:
            if self._can_fire("refresh", frame_index, self.refresh_gap):
                events.append(
                    ReIDEvent(
                        frame_index=frame_index,
                        event_type="GALLERY_REFRESH",
                        candidate_track_ids=all_ids,
                        reason="periodic locked-state all-candidate refresh",
                    )
                )

        return events
