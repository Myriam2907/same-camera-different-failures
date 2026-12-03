# Master results report

2026-11-26 (UTC). All major tables, figures and statistics of V4.2 with their source files. Source paths are relative to `~/Do_with_collected_data/scdf/results_continuation/` ("RC") unless they start with `FINAL_RESEARCH_PACKAGE/` (local copies in `evidence_copies/`).
Status column: **RE-DERIVED** (recomputed in this package, `verification/VERIFICATION_RESULTS.csv`), **READ** (read from the frozen primary output), **CARRIED** (from an earlier report; not re-derived in this package; V4.1 audit status in `collaborator_review/VERIFICATION_MATRIX.csv`).
Class: CONF / EXPL / DEV as in the manuscript.

## 1. Inventory of manuscript tables and figures

### Main paper
| Item | Content | Class | Primary source | Status |
|---|---|---|---|---|
| Table 1 `tab:design` | stages, scenes, render counts | — | `m1v2_1a_lane/renders/` counts; `m1v2_1_stop_acq/analysis/completeness.csv`; `collaborator_review/data/A3_*` | RE-DERIVED (arithmetic), READ (file counts) |
| Table 2 `tab:lanegate` | clear-weather lane gate | DEV | `docs/lane_eval_v1.md` §4 | CARRIED |
| Table 3 `tab:stop` | R_sign, coverage, sustained range | DEV | `tier_a_server/tier_a_comparison.csv`; `stop_reeval/server_v2/summary_by_operating_point.csv` | coverage (28) and sustained (14) values READ in audit; R_sign CARRIED |
| Table 4 `tab:monitor` | monitor AUROCs, false alarms | DEV | `stop_monitoring/eval_run_4/metrics.csv`; `stop_monitoring/report/alerts_alpha005.csv` | READ (audit) |
| Table 5 `tab:conf` | H-L1, H-L2, H-S1–H-S3 | CONF | `m1v2_1a_lane_eval/analysis/lane_results.json`; `m1v2_1_stop_acq/analysis/stop_results.json` | **RE-DERIVED** (Holm, sign tests, counts) + READ (CIs) |
| Table 6 `tab:fptransfer` | spurious boxes per frame | EXPL | `m1v2_1_stop_acq/inference/stop_*_pass1.csv` via `collaborator_review/code/a1_*` | RE-DERIVED (audit, raw boxes) and READ again here |
| Table 7 `tab:imon` | IMON-1 summary | CONF (M-H2) / EXPL | `independent_monitoring/analysis/*.csv` | M-H1, M-H2, M-H4 **RE-DERIVED**; M-H3, pooled CIs READ |
| Table 8 `tab:claims` | conclusions and scope | — | this report §6 | — |
| Fig. 1 | fog progression | DEV | `results/final/paper_figures_v2/` | CARRIED |
| Fig. 2 | UFLD availability/accuracy (dev) | DEV | `lane_eval/l1/` | CARRIED |
| Fig. 3 | finest-strata AUPRC | DEV | `monitoring/m0/report/figures/finest_strata_auprc.csv` (sha `11f982a0`) | 11 values READ (audit); PDF not re-rendered here |
| Fig. 4 (`fig:p1`) | route-level fog loss | CONF stat | `m1v2_1a_lane_eval/analysis/route_correctness_inband_far_*.csv`; `paper_preparation/code/make_figures.py` | CARRIED (numbers in text checked) |
| Fig. 5 (`fig:p2`) | failure-type decomposition | EXPL | `section8_followup/lane/T2_*.csv` | CARRIED |
| Fig. 6 (`fig:p4`) | STOP miss vs spurious boxes; matched D | EXPL | `section8_followup/stop/*` | CARRIED (text numbers checked) |

### Supplement
S1 gates (READ: `lane_results.json`, `stop_results.json`); S2 amendments (CARRIED + C15 fix); S3 SG2 exclusions (READ: `stop_results.json`); S4 sensitivity (READ: `lane_results.json` `sensitivity_descriptive`: 0.275, 0.394, 0.341 for UFLD — matches); S5 distance (CARRIED; source `lane_results.json` `by_distance_fog_inband`, not re-checked cell by cell); S6 tiers (READ: `lane_results.json` `by_tier_mean_d`: 0.355/0.439/0.702/0.267/0.033 for UFLD — matches); S7 STOP bands (CARRIED; `stop_results.json` `descriptive.miss_by_band_fog` holds the source, not re-checked cell by cell); S8 H-S2/H-S3 both operating points (READ and RE-DERIVED for fpb); S9–S11 failure types (CARRIED); S12 matched FP (CARRIED + audit-checked values at 0.02, 0.30); S13–S14 monitors (CARRIED; S14 values in audit); S15–S18 development tables (CARRIED); S19 claim map; **S20–S23 and Figs. S9–S11 IMON-1** (generated from `independent_monitoring/analysis/*.csv` by `code/gen_imon_supp.py`; READ). Figures S1–S8: CARRIED/re-plots from V4.1.

## 2. Confirmatory results (RE-DERIVED unless stated)

### Lane (21 routes, 6 towns; session A; in-band 21–30 m)
| Test | Effect [95 % route-bootstrap CI] | +/0/− | raw p (one-sided) | Holm p | Decision |
|---|---|---|---|---|---|
| H-L1 UFLD-v2 | +0.346 [0.164, 0.523] | 16/2/3 | 9.86×10⁻⁴ | 0.0030 | rejected |
| H-L1 CLRNet | −0.124 [−0.212, −0.047] | 5/5/11 | 0.998 | 0.998 | — |
| H-L1 LaneATT | +0.008 [−0.106, 0.116] | 9/3/9 | 0.444 | 0.887 | — |
| H-L2 UFLD − CLRNet | +0.470 [0.287, 0.651] | 17/0/4 | 7.0×10⁻⁵ | 1.4×10⁻⁴ | rejected |
| H-L2 UFLD − LaneATT | +0.338 [0.165, 0.511] | 16/1/4 | 6.4×10⁻⁴ | 6.4×10⁻⁴ | rejected |
Holm recomputed from the raw p (3 and 2 tests) ✓. Raw p for 2²¹ sign flips and CIs READ from `lane_results.json` (per-route values are not stored there; recomputing them needs the route table on the server). UFLD leave-one-town-out means 0.299–0.392 (all positive) ✓; LaneATT's sign flips under leave-out of Town06 and Town07 (`loto_same_sign_all` false).
Gates (READ): L-G3 167/168 pairs (I116_Town06_straight excluded: 2 flips/12 failure cells = 16.7 % > 5 %), L-G4 identical, L-G5 pass 3/3, L-G6 21 routes/6 towns; stopping rule (> 25 %) not triggered (3.6 %).
Descriptive (READ): availability fog 0 → 90: UFLD 0.634→0.383, CLRNet 0.779→0.866, LaneATT 0.452→0.453; sensitivity of mean d: τ = 0.15: 0.275/−0.059/0.008; τ = 0.50: 0.394/−0.090/−0.056; row-scaled 0.341/−0.130/0.008 (UFLD/CLRNet/LaneATT); out-of-band clear far correctness 0.106/0.079/0.014.

### STOP (14 encounters; 11 primary; 5 towns; session A)
| Test | Effect [95 % CI] | +/0/− | raw p (two-sided) | Holm p | Decision |
|---|---|---|---|---|---|
| H-S1 fpb_0.05 | +0.192 [0.096, 0.297] | 10/3/1 | 0.0117 | 0.0469 | rejected (YOLO lower) |
| H-S1 original | +0.008 [−0.014, 0.027] | 6/6/2 | 0.289 | 1.0 (within secondary) | — |
| H-S2 YOLO fpb | +0.047 [−0.024, 0.142] | 4/8/2 | 0.6875 | 1.0 | — |
| H-S2 RF-DETR fpb | +0.068 [−0.104, 0.234] | 6/4/4 | 0.754 | 1.0 | — |
| H-S3 fpb (9 enc.) | median 0.963 | 8/0/1 | 0.0391 | 0.117 | — |
Re-derived here: all raw exact sign tests, the 4-test Holm family (0.046875, 1, 1, 0.1171875), the mean differences, the counts, and the "what-if" Holm 0.0859 (one positive encounter turned into a tie; the V4.1 value 0.084 was a rounding error). Thresholds (READ): YOLO 0.041 / 0.034, RF-DETR 0.043 / 0.292. SG2: 14/16 pass (j15186 and j14758 fail; 12.5 % < 25 %); zero-flip sensitivity fails 8/16 → STOP would be descriptive (READ `SG2.sensitivity_r1_code_failing_units`).

## 3. Spurious boxes and definitions (READ from `collaborator_review/data/A1_independent_fp_definitions_summary.csv`; ratios RE-DERIVED)

| Detector, op | Accepted | Hit boxes | Dup. hits | IoU 0.1–0.5 | SPUR | on a projected sign | One-to-one FP | SPUR/frame | SFR | non-signage/frame |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLO fpb (0.034) | 3,547 | 2,285 | 3 | 1 | 1,261 | 746 | 1,265 | 0.429 | 0.263 | 0.175 |
| RF-DETR fpb (0.292) | 2,282 | 1,906 | 0 | 3 | 373 | 340 | 376 | 0.127 | 0.111 | 0.011 |
| YOLO original (0.041) | 3,415 | 2,263 | 2 | 1 | 1,151 | 710 | 1,154 | 0.391 | 0.249 | 0.150 |
| RF-DETR original (0.043) | 11,552 | 2,980 | 409 | 643 | 7,929 | 3,167 | 8,981 | 2.697 | 0.660 | 1.620 |
YOLO/RF-DETR SPUR ratio 3.38; non-signage ratio 15.6. Development route: one-to-one FP 0.083/frame (both detectors) at fpb; pilot 5 boxes/119 frames = 0.042.

## 4. Matched spurious-box comparison (EXPL; READ from `section8_followup/stop/stop_fp_matched_*`, S Table S12)
D = RF-DETR − YOLO 25–40 m miss rate (positive: YOLO misses less), thresholds chosen on the evaluation scenes. SPUR definition: −0.147 (0.01), −0.156 (0.02), −0.196 (0.05), −0.084 (0.10), −0.041 (RF-DETR frozen, 0.127), +0.044 (0.20), +0.079 (0.30), +0.076 (YOLO frozen, 0.429), +0.072 (0.50); recalibrated CIs exclude zero only at 0.02 and 0.5; no unadjusted sign test < 0.05. Non-signage definition: −0.042, −0.038 (0.01, 0.02); +0.069, +0.071, +0.066, +0.064, +0.055 (0.05–0.5); fixed-threshold CIs exclude zero from 0.05 (unadjusted, in-sample).

## 5. Development-route monitoring (DEV; READ in audit unless stated)
| Monitor | YOLO AUROC | RF-DETR AUROC | False alarms (α = 0.05, over both targets) |
|---|---|---|---|
| RMS contrast | 0.88 | 0.68 | 85–86 % |
| Fourier (pooled) | 0.93 | 0.78 | 83–84 % |
| NIQE | 0.75 | 0.63 | 56–58 % |
| BRISQUE | 0.31 | 0.45 | 3–5 % |
| max. confidence | 1.00 | 1.00 | 4–20 % |
| energy | 0.95 | 0.99 | 4–20 % |
| Mahalanobis | 0.89 | 0.66 | 85–86 % |
| track loss | 0.57 | 0.60 | — |
| distance oracle | 0.91 | 0.92 | — |
(STOP miss, 25–40 m band, detectors at fpb.) Lane: missing-output indicator = lane reach = failure label (TP/FP/FN/TN at 25 m 191/0/0/1,734; AUPRC = AUROC = 1.000); UFLD existence probability AUPRC 0.943 pooled at 25 m (0.91–0.99 over strata), AUROC 0.993. STOP: no-box baseline 855/859 (YOLO) and 1,102/1,102 (RF-DETR) misses; frame-level confidence AUROC 0.136/0.220 for spurious frames among frames with a box; box-level 0.902/0.899. Clear-weather realised alert rates 0.0–10.3 % (nominal 5 %). Risk–coverage (lane 25 m, fog 90): AURC 0.115 (existence probability), 0.106 (perfect), 0.26–0.40 (four primary image scores), 0.41 (random).

## 6. IMON-1: independent-scene monitoring (frozen 2026-11-26 16:43:33 UTC; 21 routes, 14 encounters)

| Statistic | Value | Source file | Status |
|---|---|---|---|
| M-H2 RF-DETR fpb (CONF) | mean 0.8517 [0.802, 0.897]; 11/11 > 0.5; p = 4.88×10⁻⁴; Holm 4.88×10⁻⁴ | `T_S2_box_level_per_encounter.csv`, `M_H2_summary.csv` | RE-DERIVED |
| M-H2 YOLO fpb (CONF) | mean 0.8415 [0.798, 0.881]; 12/12; p = 2.44×10⁻⁴; Holm 4.88×10⁻⁴ | same | RE-DERIVED (SUMMARY.md prints 0.842; CSV 0.8415) |
| M-H2 original (EXPL) | RF-DETR 0.859 (14/14), YOLO 0.840 (12/12) | `M_H2_summary.csv` | READ |
| M-H2 pooled | 0.849 [0.809, 0.889] (RF-DETR), 0.828 [0.769, 0.871] (YOLO); not on other sign 0.949 (33 boxes) / 0.917 | `pooled_stop.csv` | READ |
| M-H1 RF-DETR fpb | +0.0007 [0.000, 0.0022]; criterion met | `M_H1_per_encounter.csv`, `M_H1_summary.csv` | mean RE-DERIVED |
| M-H1 YOLO fpb | +0.0266 [0.0054, 0.0596]; not met | same | mean RE-DERIVED |
| M-H1 RF-DETR original | +0.122 [0.041, 0.233], 8 encounters | `M_H1_summary.csv` | READ |
| Pooled STOP miss AUROC, no-box / max-conf | YOLO 0.976 / 0.993; RF-DETR 0.999 / 1.000 | `pooled_stop.csv` | READ |
| M-H3 within fog, image minus oracle | −0.26 to −0.64 (≥ 3 units), all CIs < 0; e.g. STOP RF-DETR contrast −0.435 [−0.577, −0.314]; UFLD contrast −0.280 [−0.377, −0.162] | `M_H3_within_fog_vs_oracle.csv` | READ; range and CI sign RE-DERIVED |
| M-H4 clear rates α = 0.05 | lane 5.9/9.5/9.2 %; STOP 7.6/11.4/18.6 % (contrast/dark/spectral) | `M_H4_clear_alert_rates.csv` | RE-DERIVED from alert counts |
| Frame-level confidence, spurious frame given box | YOLO 0.239, RF-DETR 0.211 (fpb) | `pooled_stop.csv` | READ |
| Per-route UFLD missing AUROC pooled over fogs (contrast) | 0.751 [0.662, 0.834] (18 eligible routes) | `per_unit_summary_pooled_over_fogs.csv` | READ |
| Counts | lane missing 7,501/5,799/382 (UFLD/LaneATT/CLRNet); wrong given output 86/535/1,265; STOP misses fpb 658 (626 no box) / 1,034 (1,032) | `target_counts.json` | READ |
False-alert rates by fog and the pooled AUROC table are S Tables S21 and S23. Realised clear-weather alert rates exceed the 2–10 % criterion for STOP dark channel and spectral monitors.

## 7. Audit quantities used in V4.2 (collaborator_review/data; READ unless stated)
Lane reach confusion matrices (rows 25/23/21/19 m): 191/0/0/1,734; 43/0/0/2,022; 43/0/0/2,162; 2/0/0/2,343. Alert-budget reproduction of all 27 monitor×target pairs (exact). Independent in-band failure types (fog 0 / 30 / 90, missing/wrong): UFLD 496/64, 1,331/3, 1,240/0; CLRNet 96/205, 111/196, 0/185; LaneATT 852/30, 761/52, 1,019/94. STOP 25–40 m misses (826 frames per detector×op): RF-DETR fpb 184 (182 no box), YOLO fpb 28 (28/0). Render counts (RE-DERIVED arithmetic): 28×450 = 12,600; 16×30×9 = 4,320; 4,320 + 960 + 144 + 144 = 5,568; 14×30×7 = 2,940.

## 8. Source-file hash anchors
Lane protocol `491ba214`, STOP protocol `db17531c`, lane amendment `91a33c23`, STOP acquisition amendment `3920b4e7`, lane plan `070370a9`, STOP plan `54daab10`, encounter list `68926b01`, lane results `ad1a82f4`, STOP results `83b328c1`, analysis code `fd0911d8` (lane), `a314e75e` (STOP), `m0.py dcdc9d56`, IMON-1 protocol `1e471710`, IMON-1 code `5836ab63` → `7a1edcd4`. Full hash lists: `REPRODUCIBILITY_GUIDE.md` §4. Local copy of `lane_results.json` / `stop_results.json` taken for verification: see `verification/EVIDENCE_COPY_HASHES.txt`.
