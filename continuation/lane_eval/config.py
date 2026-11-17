"""Frozen configuration for the CSV-only lane methodology correction (lane_eval v1).

Every value is a protocol decision fixed before any metric is computed. The run
writes this module's values next to its outputs. Changing a value is a new version.
"""
from __future__ import annotations

# ---------------------------------------------------------------- camera / route geometry
IMAGE_W, IMAGE_H, FOV_DEG = 1280, 720, 90.0
CAMERA_XYZ = (1.5, 0.0, 1.7)       # ego frame, zero relative rotation (original scripts)
LOOK_FORWARD_M = 60.0
ROUTE_CSV = "data/routes/stop3_route.csv"

SEVERITIES = [0, 15, 30, 45, 60, 75, 90]
TRIALS = [1, 2, 3, 4, 5]
ROWS = {504: "near_8.9m", 410: "range_25m", 402: "expl_30m", 396: "expl_35m", 391: "expl_40m"}
FORMAL_ROWS = (504, 410)            # 402/396/391 were preregistered INSUFFICIENT_COVERAGE
MIN_ELIGIBLE_PER_TRIAL = 50         # unchanged preregistered coverage rule

# ---------------------------------------------------------------- eligibility (map metadata only)
# A (pose, row) is ELIGIBLE iff
#   E1 ego frame not in a junction           (frames.csv is_junction, written by the collector)
#   E2 the projected route centreline crosses the row inside the image (0 <= u < W)
#   E3 both route points of the crossing segment are non-junction (route CSV is_junction)
#   E4 lane markings on both sides are present at the target, from SAVED CARLA map queries
#      (left/right marking type) looked up by road_id and route position; determined only
#      when saved samples on the same road bracket the target within MARKING_MAX_GAP_M on
#      both sides and agree; otherwise UNDETERMINED (reported as a blocker, never guessed).
# No detector output, detector frame list, score or severity is used.
MARKING_MAX_GAP_M = 1.0
MARKING_S_TOL_M = 1e-5             # numerical equality of route position (reconstruction error <= 6e-7 m)
# Lane width (for boundary GT): per road_id from saved CARLA waypoint.lane_width, used only
# if every saved sample on that road agrees; validated against the saved CARLA boundary GT.

# ---------------------------------------------------------------- availability / geometry
# Detection availability (common rule, all methods): both boundaries reported, finite,
# inside the image (0 <= x < W) and left < right. Method-native success is reported too.
# Geometric validity of an AVAILABLE output (separate from availability):
#   width within WIDTH_BAND x GT corridor width AND the corridor straddles the GT centre.
WIDTH_BAND = (0.5, 1.5)
# Conditional error: only on available outputs; centre error in px and in metres
# (px x depth / fx at the row, as in the original 25 m analysis). No penalty imputation.
TAU_M = 0.30                        # corridor-correct tolerance (lateral centre error)
TAU_GRID = (0.15, 0.30, 0.50)

# ---------------------------------------------------------------- clear-weather gate (consistent)
GATE = {
    "availability_min": 0.90,           # detection
    "beats_trivial_on_same_frames": True,  # conditional centre MAE < x=640 MAE on the method's available frames
    "abs_bias_max_frac_width": 0.10,     # |signed centre bias| <= 10 % of GT corridor width
    "boundary_corr_min": 0.0,            # corr(pred, GT) > 0 for left and for right boundary
    "straddle_min": 0.95,                # fraction of available frames with left < GT centre < right
    "width_mae_max_frac": 0.15,          # mean |pred width - GT width| <= 15 % of GT width
    "width_cv_max": 0.10,                # std(pred width) / mean(pred width) <= 0.10 (stability)
}

# ---------------------------------------------------------------- legacy (reference only)
LEGACY_FAILURE_PX = 640.0
LEGACY_EPS_PX = 1.0


def as_dict() -> dict:
    return {k: v for k, v in globals().items() if k.isupper()}
