# Monitoring M0: results summary (development route only)

Design: `docs/monitoring_m0_design.md`. Full report: `results_continuation/monitoring/m0/report/M0_REPORT.md`.
Code: `continuation/monitoring/m0.py` (freeze / run / compare), `m0_report.py` (tables, figures).

* Labels rebuilt independently matched L1 and STOP v2 exactly (G1); no ground truth in scores (G2); clear-weather
  leave-one-trial-out calibration (G3); two runs byte-identical (G5).
* Failures on this route are output absences: lane 25 m failures are missing boundaries (139 right, 52 both, 0 wrong
  geometry); STOP misses are silent (YOLO 855/859, RF-DETR 1102/1102). Detector self-signals (confidence, existence
  probability) flag them because they are the decision variable; they do not detect spurious false positives.
* Image-only monitors detect fog rather than failure: under a clear-calibrated 5 % budget they alarm on 54-100 % of
  non-failure foggy frames, and inside fog x distance strata no image monitor beats the distance oracle for STOP misses.
  Lane gains over prevalence are small (+0.08 to +0.20 AUPRC, best of 13 scores, post hoc).
* Decision: no learned monitor on this single route. These are development-scene findings; they are not shown to
  generalise. Bulk outputs (16 MB) stay on disk.
