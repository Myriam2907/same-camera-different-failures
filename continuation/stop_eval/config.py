"""Frozen configuration for the STOP re-evaluation.

Every value here is a protocol decision. Changing one changes the experiment,
so the run script writes the full config next to its outputs.
"""
from __future__ import annotations

SEVERITIES = [0, 15, 30, 45, 60, 75, 90]
TRIALS = [1, 2, 3, 4, 5]
IOU_THRESHOLD = 0.50  # unchanged correctness rule from the manuscript

# ---------------------------------------------------------------- data roles
# CALIBRATION: pilot clear recording (same route as evaluation -> development
#   data, NOT independent). This is the recording the original thresholds were
#   chosen on, so using it keeps the original information budget.
# EVALUATION: the 35 final recordings. They are development-scene evaluation;
#   no result from them may be described as independent/held-out validation.
CALIBRATION_SOURCES = {
    "yolo": "results/sign_yolo_iou/clear_drift",
    "rfdetr": "results/sign_rfdetr_iou/clear_drift",
}
EVAL_DIRS = {
    "hsv": "results/final/stop_hsv",
    "template": "results/final/stop_template",
    "yolo": "results/final/stop_yolo",
    "rfdetr": "results/final/stop_rfdetr",
}
LABELS = {"hsv": "HSV", "template": "Template", "yolo": "YOLO26s", "rfdetr": "RF-DETR-L"}
DEEP = ("yolo", "rfdetr")
CLASSICAL = ("hsv", "template")

# Original operating points (kept as the supplementary comparison).
ORIGINAL_THRESHOLDS = {"yolo": 0.041, "rfdetr": 0.043}

# Lowest confidence at which the saved raw-box set is treated as complete.
#   YOLO: requested floor 0.001 is reached in every recording.
#   RF-DETR: requested 0.001, observed minimum 0.010-0.019 (top-K query
#   selection, assumed). Sweeps below this floor would be truncated.
SCORE_FLOOR = {"yolo": 0.001, "rfdetr": 0.020}

# Threshold sweep grid (applied above each detector's floor).
SWEEP_STEP = 0.001
SWEEP_MAX = 0.95

# Operating-point families selected on CALIBRATION data only.
#   fp_budget: false-positive boxes per evaluable frame (one-to-one matching).
#   matched_recall: box-level recall on the calibration recording.
FP_BUDGETS = [0.01, 0.05, 0.10, 0.50]
MATCHED_RECALLS = [0.50, 0.60, 0.70]

# ------------------------------------------------------- sustained range
# Windows are defined in metres of route travel (frozen poses are 0.5 m apart),
# never in frames-per-second: the recordings have no physical time axis.
SUSTAINED_PRIMARY = {"window_m": 2.0, "min_fraction": 0.8}
SUSTAINED_GRID = [
    {"window_m": w, "min_fraction": q}
    for w in (2.0, 5.0)
    for q in (0.8, 1.0)
]

# ------------------------------------------------------- persistence filter
# Causal, ground-truth-free. A box at route position s survives if at least
# `min_hits` earlier frames within (s - window_m, s) contain an accepted box
# whose centre lies within `centre_gate` x box size and whose size ratio is
# within [1/size_ratio, size_ratio].
PERSISTENCE_PRIMARY = {"window_m": 2.0, "min_hits": 2, "centre_gate": 1.5, "size_ratio": 2.0}
PERSISTENCE_GRID = [
    {"window_m": w, "min_hits": h, "centre_gate": 1.5, "size_ratio": 2.0}
    for w in (1.0, 2.0, 3.0)
    for h in (1, 2)
]

# ------------------------------------------------------- distance coverage
DISTANCE_BIN_EDGES = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65]


def as_dict() -> dict:
    return {k: v for k, v in globals().items() if k.isupper()}
