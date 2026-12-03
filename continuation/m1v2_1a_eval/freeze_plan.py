"""One-off: freezes the Lane v2.1a analysis plan + analysis code sha256 BEFORE any inference output is read. Refuses to overwrite."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

REPO = Path.home() / "Do_with_collected_data/scdf"
OUT = REPO / "results_continuation/m1v2_1a_lane_eval"
HERE = REPO / "continuation/m1v2_1a_eval"
p = OUT / "frozen/analysis_plan.json"
assert not p.exists(), "analysis_plan.json exists"
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()  # noqa: E731
plan = {
    "name": "M1 v2.1a-Lane analysis plan (gates L-G3..L-G6 + H-L1/H-L2)", "status": "FROZEN",
    "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "preregistration_note": "frozen before any lane inference output was read (inference CSVs exist on disk but no file was opened "
                            "for analysis; the analysis code was smoke-tested only on synthetic GT-derived predictions in /tmp)",
    "protocol": {"lane_protocol_sha256": sha(REPO / "results_continuation/m1v2_r2/protocols/M1V2_1_LANE_PROTOCOL.json"),
                 "amendment_sha256": sha(REPO / "results_continuation/m1v2_1a_lane/protocol/M1V2_1A_LANE_AMENDMENT.json"),
                 "gt_cells_sha256": sha(OUT / "frozen/lane_gt_cells.csv.gz")},
    "user_decisions_2026_11_21": {
        "L-G3_label_flips": "strict per fog: per route x model x fog (0, 60); primary label (perpendicular, tau 0.30 m) over all eligible "
                            "cells (6 distances x 50 poses); failure cells = cells failing in session A or B; flips <= 1 % of eligible "
                            "AND <= 5 % of failure cells; any failing model/fog excludes the whole route",
        "L-G5_model_sanity": "N/A where undefined: on a calibration route whose 9 m GT has zero variance (std < 0.01 px), beats_trivial / "
                             "corr_left / corr_right are NOT EVALUABLE; the other PG6r criteria apply unchanged; all 8 apply where the GT "
                             "varies; a model must pass both calibration routes",
        "STOP_render": "reload every batch (separate STOP amendment)"},
    "implementation_choices": {
        "ZERO_VAR_PX": "0.01 px (I126 9 m GT std = 6e-4 px float noise; I032 = 7.2 px); GT-only information",
        "L-G3_denominator_for_25pct_rule": "all 28 routes (as in the v2.1a acquisition check)",
        "inference_pass_analysed": "pass 1 (pass 2 only for L-G4 byte identity)",
        "H-L1_fog_mean": "mean over fogs 60/75/90 of per-fog route correctness (session A)",
        "Holm_family": "the tests actually run (models passing L-G5; UFLD comparisons with L-G5-passing models)",
        "bootstrap": "percentile, B = 10,000, seed 20261121; town-cluster resamples towns with replacement and pools their routes",
        "gt_source": "GT cells recomputed from the rendered route CSVs (freeze.json; design-time table differs slightly, see freeze_attempt1_FAILED.json)"},
    "code_sha256": {"analyze_lane_v21a.py": sha(HERE / "analyze_lane_v21a.py")}}
p.write_text(json.dumps(plan, indent=1))
print(sha(p), plan["code_sha256"])
