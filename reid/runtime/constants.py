"""Named constants for runtime thresholds and configuration.

This module centralizes magic numbers used across the runtime pipeline.
Values here serve as documentation and fallback defaults; calibration
configs may override them at runtime via pick_calibration_value().
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Identity Manager thresholds
# ---------------------------------------------------------------------------

# Initial binding: minimum appearance score to lock onto a target for the first time
INIT_CONFIRM_THRESH = 0.72

# Minimum score to keep a target considered "visible" after initial lock
HOLD_THRESH = 0.52

# Below this score, a candidate is rejected outright (no rebind consideration)
REJECT_THRESH = 0.44

# Minimum margin between best and second-best candidate for initial confirm
INIT_MARGIN_THRESH = 0.10

# Rebind thresholds: used when re-locking after a loss
REBIND_CONFIRM_THRESH = 0.78
REBIND_MARGIN_THRESH = 0.15
REBIND_SINGLE_CANDIDATE_THRESH = 0.86
STRONG_REBIND_THRESH = 0.86

# Recent rebind: shorter window with relaxed thresholds
RECENT_REBIND_WINDOW = 12  # frames
RECENT_REBIND_CONFIRM_THRESH = 0.75
RECENT_REBIND_MARGIN_THRESH = 0.05
RECENT_REBIND_SINGLE_CANDIDATE_THRESH = 0.78

# Pending streak: consecutive frames a candidate must appear before rebind
REBIND_STREAK = 5

# Feature EMA refresh: only update anchor if score >= this
REFRESH_THRESH = 0.92
EMA_KEEP = 0.92

# Maximum frames a target can be lost before being cleared
MAX_LOST_AGE = 60

# Spatial reentry thresholds
SPATIAL_REENTRY_CONFIRM_THRESH = 0.70
SPATIAL_REENTRY_APPEARANCE_THRESH = 0.80
SPATIAL_REENTRY_APPEARANCE_MARGIN_THRESH = 0.08
SPATIAL_REENTRY_SPATIAL_THRESH = 0.80
SPATIAL_REENTRY_QUALITY_THRESH = 0.70

# Appearance reentry thresholds
APPEARANCE_REENTRY_MIN_LOST_AGE = 20
APPEARANCE_REENTRY_CONFIRM_THRESH = 0.70
APPEARANCE_REENTRY_APPEARANCE_THRESH = 0.80
APPEARANCE_REENTRY_STRONG_APPEARANCE_THRESH = 0.82
APPEARANCE_REENTRY_APPEARANCE_MARGIN_THRESH = 0.08
APPEARANCE_REENTRY_SPATIAL_FLOOR = 0.30
APPEARANCE_REENTRY_QUALITY_THRESH = 0.78

# ---------------------------------------------------------------------------
# Identity Registry thresholds
# ---------------------------------------------------------------------------

# Minimum appearance score to keep binding an identity to its current track
KEEP_TRACK_THRESH = 0.55

# Recent reactivation: within this window, use relaxed thresholds
RECENT_REACTIVATE_WINDOW = 12  # frames
RECENT_REACTIVATE_THRESH = 0.74
RECENT_MARGIN_THRESH = 0.04

# Long-lost reactivation: stricter thresholds
LONG_LOST_REACTIVATE_THRESH = 0.78
SINGLE_CANDIDATE_REACTIVATE_THRESH = 0.86

# Identity retirement: mark as RETIRED after this many frames unseen
IDENTITY_MAX_AGE = 300  # frames

# Feature update: only update EMA if score >= this
FEATURE_UPDATE_THRESH = 0.70

# Feature bank: maximum number of recent features to keep
FEATURE_BANK_SIZE = 32

# Keyframe bank: stores diverse appearance snapshots
KEYFRAME_BANK_MAX = 16
KEYFRAME_DISTANCE_THRESH = 0.15

# Reentry probation: frames to freeze anchor after re-entry
REENTRY_PROBATION_FRAMES = 5

# Quality score below which feature updates are suppressed
QUALITY_SUPPRESS_THRESH = 0.65

# ---------------------------------------------------------------------------
# Subprocess defaults
# ---------------------------------------------------------------------------

# Default timeout for subprocess.run() calls (seconds)
SUBPROCESS_TIMEOUT = 300

# ---------------------------------------------------------------------------
# Safety gate defaults
# ---------------------------------------------------------------------------

# Scan data staleness threshold (milliseconds)
SCAN_STALE_MS = 500.0

# Command staleness threshold (milliseconds)
CMD_STALE_MS = 300.0

# Minimum stop distance (meters)
MIN_STOP_DISTANCE_M = 0.20
