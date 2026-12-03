# M1 v2 pilot remediation r1

Generated 2026-11-19T16:10:04+00:00 from saved outputs. Original pilot (`results_continuation/m1v2/`, automatic verdict NO-GO) is unchanged and remains the record; r1 outputs are under `results_continuation/m1v2_r1/`.

| Original gate | Original | Revised gate | Revised | Status |
|---|---|---|---|---|
| PG1_freeze | PASS | PG1r_freeze | PASS | DONE |
| PG2_render_complete | PASS | PG2r_render_complete | PASS | DONE |
| PG3_render_reproducibility | PASS | PG3r_lane_render_reproducibility | PASS | DONE |
| PG4_lane_gt_consistency | FAIL | PG4r_lane_gt_consistency | PASS | DONE |
| PG5_label_stability | PASS | PG5r_lane_label_stability | PASS | DONE |
| PG6_lane_model_sanity | FAIL | PG6r_lane_model_sanity | PASS | DONE |
| PG7_positivity_B3 | PASS | PG7r_positivity | PASS | DONE |
| PG8_stop_gt_quality | PASS | PG8r_stop_gt_quality | PASS | DONE |
| PG9_inference | PASS | PG9r_inference | PASS | DONE |

Errors: none. Pending: none.
**Revised core gates (lane + STOP GT + inference): ALL PASS** (this is not a GO decision; see the remediation summary).

Full gate details: `analysis/gates_r1.json`. Audit tables: `analysis/audit/`.
