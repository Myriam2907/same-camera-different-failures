# M1 v2 validation pilot report

Generated 2026-11-19T00:56:13+00:00 from saved outputs (`results_continuation/m1v2/`).

| Gate | PASS | key facts |
|---|---|---|
| PG1_freeze | PASS | {"route_hash_mismatch": [], "lane_gt_hash_ok": true, "stop_gt_frozen_and_hash_ok": true} |
| PG2_render_complete | PASS | {"missing_batches": [], "bad_counts": [], "max_cam_err_m": 2.6050033466879217e-05} |
| PG3_render_reproducibility | PASS | {"per_unit_pass": {"P_curve_Town04": true, "P_curve_Town07": true, "P_junction_approach_Town03": true, "P_straight_Town06": true, "P_strong_curve_Town05": true}, "note": "Town07 unit expected to fail (diagnosed render instability); gate = non-Town07 units"} |
| PG4_lane_gt_consistency | FAIL | {"gt_width_over_lane_width_p01_p99": [0.9999688816188453, 1.1264712264992545]} |
| PG5_label_stability | PASS | {"note": "gate = non-Town07 units"} |
| PG6_lane_model_sanity | FAIL | {"unit": "P_straight_Town06", "row_y": 502, "note": "corr on a straight unit can be low when GT barely varies; reported, see table"} |
| PG7_positivity_B3 | PASS | {"note": "informational in the pilot (G5 applies to the full curve tier)"} |
| PG8_stop_gt_quality | PASS | {"eligible_poses": 215, "semantic_checked": 215, "median_coverage": 0.66, "share_coverage_gt0": 1.0, "detector_best_iou>=0.5_share_10_30m_clear": 1.0, "per_unit_eligible": {"S_Town05_j2062": 110, "S_Town07_j169": 105}} |
| PG9_inference | PASS | {} |

**Resources (measured):** `{"measured_s_per_render_per_gpu_incl_load": 2.890494623655915, "batches": 37, "full_run_renders": 45300, "full_run_gpu_hours": 36.372057347670264, "full_run_wall_h_on_2_gpus": 18.186028673835132, "storage_gb_est": 40.317}`

**Automatic go/no-go (core gates PG1_freeze, PG2_render_complete, PG3_render_reproducibility, PG4_lane_gt_consistency, PG5_label_stability, PG6_lane_model_sanity, PG8_stop_gt_quality, PG9_inference): NO-GO** (PG7 informational; Town07 units are expected to fail PG3/PG5 and are excluded from those gates by the G1 rule).

Details: `analysis/pilot_gates.json`, tables in `analysis/`.