# Manuscript-readiness checklist: claim / table / figure → source → code

- **Date:** 2026-11-23.
- **Paths:** relative to `~/Do_with_collected_data/scdf`. `RC` = `results_continuation`.
- **Class labels:** CONF = confirmatory (independent scenes, frozen, Holm); EXPL = exploratory post-hoc; DESC = descriptive; DEV = development route (frozen or post-hoc; never independent).
- **Status:** ✅ ready (source verified, wording fixed) · ⚠️ ready with a stated caveat · ❌ blocked or action needed.

## A. Claims

| ID | Manuscript claim (final wording in `FINAL_CONSOLIDATION_V2.md` §3) | Class | Source (output) | Code | Status |
|---|---|---|---|---|---|
| A1 | Saved results reproduce the original manuscript numbers | DEV | `RC/tier_a_server/tier_a_comparison.csv`; `docs/phase1_audit.md` | `continuation/repro/tier_a.py` | ✅ (Tier B not done: say so) |
| A2 | Contribution statement (narrowed; closest work Sun ICRA 2022, Keser BMVC 2025) | — | `docs/related_work_section2.md` §2.2 + `paper_preparation/RELATED_WORK_CORRECTIONS.md` §4 | — | ⚠️ metadata items in `REFERENCE_AUDIT.md` §4 |
| A3 | Dev STOP: YOLO higher coverage at the dev-calibrated 0.05 FP/frame budget; RF-DETR higher coverage at original thresholds with many-fold FP | DEV | `docs/stop_reeval_server_v2.md`; `RC/stop_reeval/server_v2/operating_points.csv`, `operating_point_comparison.csv` | `continuation/stop_eval/run_stop_reeval_v2.py`, `compare_detectors.py`, `calibrate.py` | ✅ |
| A4 | Dev STOP: spurious boxes mostly real ego-irrelevant signage | DEV | `RC/stop_gt_check/STOP_GT_CHECK.md` | code and location rule as documented in `STOP_GT_CHECK.md`; S7 §3 split reproduces it | ⚠️ location-based attribution |
| A5 | Dev lane: UFLD-v2 fog removes far outputs, not accuracy | DEV | `RC/lane_eval/l1/REPORT.md`, `analysis/summary_common55.csv`, `reliable_range.csv` | `continuation/lane_eval/run_l1_full.py`, `l1_analyze.py` | ✅ |
| A6 | Dev lane: CLRNet/LaneATT keep far outputs (straight route; B3/B2 equally correct) | DEV | `RC/lane_baselines/SECTION5_FULL_EVALUATION_REPORT.md` | `continuation/lane_baselines/run_clrnet.py`, `run_laneatt.py`, `full_compare.py` | ⚠️ scope to the straight route (C3) |
| A7 | Lane clear-weather gate (consistent criteria; UFLD sole pass) | DEV | `docs/lane_eval_v1.md` §4 | `continuation/lane_eval/run_lane_v1.py`, `methods.py`, `metrics.py` | ✅ after the text fix (`MANUSCRIPT_TEXT_CORRECTIONS.md` §3) |
| A8 | Remove the 13.89× claim | DEV | `docs/lane_eval_v1.md` §6 | — | ✅ text fix §2 |
| A9 | Fourier anomaly is in the images; corrected pipeline description | DEV | `RC/fourier_ablation/ablation_table.csv`, `reproduction_check.json`, `brightness_sensitivity_summary.csv` | `monitor/spectrum.py`; `continuation/fourier_ablation/fourier_ablation.py` | ✅ text fix §1 |
| A10 | Dev monitoring: image-only = fog detector; decision coupling; same warning differs by task | DEV | `RC/monitoring/m0/report/M0_REPORT.md`; `RC/monitoring/m0_ext/`; `RC/stop_monitoring/SECTION7_COMPLETION_REPORT.md`, `eval_run_3/metrics.csv` | `continuation/monitoring/m0.py`, `m0_report.py`; `continuation/monitoring_ext/*.py`; `continuation/stop_monitoring/stop_features.py`, `stop_eval_ext.py` | ⚠️ must say "development route only; not validated on independent scenes" |
| A11 | STOP energy/Mahalanobis implemented (dev) | DEV | `RC/stop_monitoring/eval_run_3` (= run 4) | `continuation/stop_monitoring/` | ✅ (`SECTION7_MONITORING_RECONCILIATION.md`) |
| A12 | **H-L1** UFLD fog loss on 21 routes / 6 towns; CLRNet, LaneATT not rejected | **CONF** | `RC/m1v2_1a_lane_eval/analysis/lane_results.json` → `H-L1` | `continuation/m1v2_1a_eval/analyze_lane_v21a.py` (sha `fd0911d8`), plan `frozen/analysis_plan.json` (`070370a9`) | ✅ |
| A13 | **H-L2** UFLD loss > CLRNet, LaneATT | **CONF** | same → `H-L2` | same | ✅ |
| A14 | UFLD fog loss = output withdrawal; CLRNet gain = availability; LaneATT opposing effects | EXPL | `RC/section8_followup/lane/T2…T7`, `lane_failure_summary.json` | `RC/section8_followup/code/lane_failure_types.py`, `lane_b3_discriminative.py` | ✅ (label EXPL; discriminative n = 181) |
| A15 | **H-S1** YOLO < RF-DETR 25-40 m miss at fpb_0.05; not at original | **CONF** (+ secondary DESC) | `RC/m1v2_1_stop_acq/analysis/stop_results.json` → `hypotheses.H-S1`, `secondary_original_op_descriptive` | `continuation/m1v2_1_stop_acq/analyze_stop_v21a.py` (`a314e75e`), plan `frozen/analysis_plan.json` (`54daab10`) | ⚠️ mandatory caveats: operating point, Holm margin 0.003, FP mismatch 3.4× |
| A16 | **H-S2** not confirmed (either detector) | **CONF** | same → `H-S2_yolo`, `H-S2_rfdetr` | same | ✅ |
| A17 | **H-S3** not confirmed (median 0.96, Holm 0.117) | **CONF** | same → `H-S3` | same | ✅ |
| A18 | SG2: 2/16 excluded (j15186, j14758); r1 zero-flip variant 8/16 → would be descriptive | CONF eligibility + sensitivity | `RC/m1v2_1_stop_acq/analysis/SG2_flips.csv`; `stop_results.json` → `SG2` | same | ⚠️ must appear in Limitations |
| A19 | Matched-FP YOLO vs RF-DETR is budget-dependent | EXPL | `RC/section8_followup/stop/stop_fp_matched_results.json`, `stop_fp_matched_table.csv` | `RC/section8_followup/code/stop_fp_matched.py` | ✅ (label EXPL, in-sample) |
| A20 | HSV, template baselines do not transfer | DESC | `stop_results.json` → `descriptive`; `template_descriptive.json`; `evidence/template_lfs/verification.json` | `analyze_stop_v21a.py`; `template_baseline_v21a.py` | ✅ |
| A21 | Amendments D-1 to D-5, A-L/A-S re-init, A-G GT source, A-T template, incident I-1 | — | S8 §6; `RC/m1v2_r2/DEVIATIONS.md`; `RC/m1v2_1_stop_acq/protocol/DEVIATIONS.md`; amendments in `RC/m1v2_1a_lane/protocol/`, `RC/m1v2_1_stop_acq/protocol/` | — | ✅ (D-3 outcome-aware: disclose) |
| A22 | First M1-Lane attempt failed VB1 (history) | EXPL | `RC/m1_lane/STATUS.json`; `RC/m1_lane_posthoc/M1_LANE_POSTHOC_REPORT.md` | `continuation/m1lane/pipeline.py`, `continuation/m1lane_posthoc/` | ✅ |
| A23 | Independent-scene monitoring not validated | limitation | S8 §2.1 L-G7 "not applicable" | — | ✅ (must be stated) |

## B. Tables (proposed manuscript tables)

| Table | Content | Source | Code | Status |
|---|---|---|---|---|
| T1 | Lane clear-weather gate (consistent criteria) | `docs/lane_eval_v1.md` §4 (replacement in `MANUSCRIPT_TEXT_CORRECTIONS.md` §3) | `continuation/lane_eval/run_lane_v1.py` | ✅ |
| T2 | Dev STOP operating points (thresholds, calibration recall, FP/frame) | `RC/stop_reeval/server_v2/operating_points.csv` | `continuation/stop_eval/calibrate.py` | ✅ |
| T3 | Dev lane availability / conditional error by fog (UFLD) | `RC/lane_eval/l1/REPORT.md`; `docs/lane_eval_v1.md` §2 | `continuation/lane_eval/` | ✅ |
| T4 | Dev monitor AUROC by family | `RC/stop_monitoring/report/auroc_pooled_and_bands.csv`, `fog_x_band_median_auroc.csv`; `RC/monitoring/m0_ext/report/` | `continuation/stop_monitoring/s7_summary.py`; `continuation/monitoring_ext/m0_ext_eval.py` | ⚠️ DEV only |
| T5 | Section 8 gates (L-G0..L-G7, SG1..SG5, S-INIT, SG2) | S8 §2 (`section8_validation/SECTION8_INDEPENDENT_SCENE_REPORT.md`) | analysis scripts above | ✅ |
| T6 | H-L1/H-L2 and H-S1/H-S2/H-S3 (both operating points) | `FINAL_CONSOLIDATION_V2.md` §2 | analysis scripts above | ✅ |
| T7 | Amendments and deviations (timing, blindness, impact) | S8 §6 | — | ✅ |
| T8 (EXPL) | Failure-type composition by model and fog | `RC/section8_followup/lane/T2_inband_far_failure_types_by_model_fog.csv` | `lane_failure_types.py` | ✅ |
| T9 (EXPL) | Matched-FP comparison | `RC/section8_followup/stop/stop_fp_matched_table.csv` | `stop_fp_matched.py` | ✅ |

## C. Figures

| Figure | File | Source data | Code | Class | Status |
|---|---|---|---|---|---|
| Original Figs. 1-8 | `results/final/paper_figures_v2/*.pdf` | `results/final/…` | `make_paper_figures_v2.py`, `analysis/extract_paper_detector_examples.py` | DEV | ⚠️ re-check captions against C3/C6/C8; Figs. 2/4 need PNG frames (LFS) |
| Fourier ablation / brightness | `RC/fourier_ablation/figures/` | `RC/fourier_ablation/*.csv` | `continuation/fourier_ablation/fourier_ablation.py` | DEV | ✅ |
| Dev monitoring risk-coverage, missed-failure examples | `RC/monitoring/m0_ext/report/figures/`; `RC/stop_monitoring/report/risk_coverage_stop.png` | m0_ext / stop_monitoring outputs | `continuation/monitoring_ext/ext_figures.py`; `continuation/stop_monitoring/s7_summary.py` | DEV | ✅ |
| **P1** route-level H-L1 effects | `RC/paper_preparation/figures/P1_lane_route_effects.{pdf,png}` | `m1v2_1a_lane_eval/analysis/route_correctness_inband_far_*.csv`, `lane_results.json` | `RC/paper_preparation/code/make_figures.py` | CONF statistic | ✅ |
| **P2** failure-type decomposition | `…/P2_failure_type_decomposition.{pdf,png}` | `section8_followup/lane/T2_…csv` | `make_figures.py` | EXPL | ✅ |
| **P3** availability vs conditional correctness (+ CLRNet discriminative cells) | `…/P3_availability_vs_conditional_correctness.{pdf,png}` | `section8_followup/lane/T2_…csv`, `T7_…csv` | `make_figures.py` | EXPL | ✅ |
| **P4** STOP miss vs FP tradeoff + matched-FP D | `…/P4_stop_miss_vs_fp_tradeoff.{pdf,png}` | `section8_followup/stop/curve_*.csv`, `stop_fp_matched_results.json`; frozen points from `m1v2_1_stop_acq/analysis/stop_labels_v21a.csv.gz` (asserted equal to frozen H-S1) | `make_figures.py` | curves EXPL; markers frozen | ✅ |

## D. Remaining actions before submission

| # | Action | Needs approval? | Status |
|---|---|---|---|
| D1 | Rewrite the manuscript using `FINAL_CONSOLIDATION_V2.md` §3 and `MANUSCRIPT_TEXT_CORRECTIONS.md` | no | ❌ not started (by instruction) |
| D2 | Resolve the metadata items in `REFERENCE_AUDIT.md` §4 (IEEE Xplore / proceedings pages) | no | ❌ |
| D3 | Add the missing references (`RELATED_WORK_CORRECTIONS.md` §5) | no | ❌ |
| D4 | Limitations section: H-S1 (operating point, Holm margin, FP mismatch), SG2 zero-flip sensitivity, no independent-scene monitoring, single weather family, CARLA only, curvature floor, B3 discriminative n = 181, RF-DETR package version unrecorded | no | ❌ |
| D5 | Refresh the archive (the 20261119 archive predates v2 and this package) with hash verification | **yes** | ❌ |
| D6 | Decide on committing the continuation code and results (never pushed) | **yes** | ❌ |
| D7 | Tier B image-level reproduction (optional) | **yes** (compute) | ❌ optional |
| D8 | Optional visual inspection (CLRNet fog-0 wrong outputs on I045/I046; j15186 fog-0 A/B frames) | **yes** | ❌ optional |
| D9 | Leftover logger PID 3417593 | done | ✅ stopped 2026-11-23 17:33:52 UTC (`evidence/logger_stop/`) |
