# Same Camera, Different Failures: comprehensive research report

2026-11-26 (UTC). Covers the whole project from the original course study to V4.2. Paths are relative to the server repository `~/Do_with_collected_data/scdf` (branch `continuation/phase2`, never pushed, nothing committed for the continuation) unless marked "local".
**Provenance of statements.** *[R]* = re-read or recomputed in this package; *[F]* = read from a frozen output or report in this package; *[N]* = carried from the project's session notes and earlier reports and **not re-read here** (their primary files are named so they can be checked). Nothing below is invented; where the record is silent it says so.

## 1. Question, design and claims

**Question.** When several perception tasks read the same camera, can an image-level monitor tell which outputs to distrust, or are model-dependent and task-specific signals needed? Three research questions: RQ1 do lane and STOP perception fail at the same fog level, and does it depend on task, model, operating point and range; RQ2 which monitor families predict each task's failures, at what false-alert cost and why; RQ3 do the task-level findings hold on independent scenes under frozen protocols.
**Stressor.** CARLA 0.9.16 fog only (`fog_density` 0, 15, 30, 45, 60, 75, 90; `fog_distance` 0; `fog_falloff` 0.2; ClearNoon base, wind 0), 1280×720, 90° FOV, histogram auto-exposure, frozen and replayed camera poses *[R: M §4.1]*. Rain and low light are out of scope. Fog changes the whole camera pipeline response, not only visibility (Fog45 is visibly darker than Fog30).
**Evidence classes.** CONF (pre-specified, independent scenes, Holm), EXPL (post hoc), DEV (development route; never independent).
**Headline conclusions as supported** (details in `MASTER_RESULTS_REPORT.md`):
1. *DEV:* at original thresholds classical STOP detectors (HSV, template) fail at Fog15–30 while YOLO26s and RF-DETR-L do not; clear-weather accuracy does not predict robustness.
2. *CONF:* UFLD-v2 loses far-lane correctness under fog on eligible in-band cells of 21 routes in 6 towns (d = +0.346, Holm 0.003) and more than CLRNet/LaneATT (Holm ≤ 6.4×10⁻⁴). *EXPL:* the loss is withdrawal of output; surviving outputs stay correct.
3. *CONF:* at the primary pre-specified thresholds YOLO26s misses fewer 25–40 m STOP signs than RF-DETR-L (Holm 0.047), not at the secondary ones; the primary thresholds give YOLO 3.4× RF-DETR's spurious boxes on the new scenes; *EXPL:* at matched rates the ranking is budget-dependent and not significant. H-S2, H-S3 not confirmed.
4. *DEV + EXPL (IMON-1):* image-only monitors detect fog, not task failure (replicated within fog on independent scenes); confidence adds nothing (RF-DETR) or 0.03 AUROC (YOLO) beyond the accept/reject decision for misses; lane reach is a restatement of the label; **CONF (M-H2):** box-level confidence separates correct from spurious boxes (AUROC 0.84–0.85).
Nothing here concerns driving safety or real fog.

## 2. Pipeline

| Stage | What | Where (code, outputs) |
|---|---|---|
| A. Recording (original study) | CARLA route with one STOP sign (Town10HD_Opt), 181 frozen poses at 0.5 m (90 m approach), 5 lateral-phase variants (±0.75 m) → 35 recordings × 7 fogs | original repo `same-camera-different-failures-main`; `results/final/` *[N]* |
| B. Task evaluation (development) | lane: UFLD-v2 (+3 classical candidates); STOP: HSV, template, YOLO26s, RF-DETR-L; failure rules (R_sign < 0.50 etc.) | `final_*_trials.py`, `ufld_*`, `results/final/` *[N]* |
| C. Reproduction / audit (phase 1–2b) | Tier A: 24/24 checks, 18 original-code outputs bit-identical on Windows and server; Fourier ablation; STOP GT check; related-work verification | `results_continuation/tier_a_server/`; `fourier_ablation/`; `stop_gt_check/`; `docs/phase1_audit.md` *[F: FINAL_CONSOLIDATION_V2 §1]* |
| D. Lane baselines | CLRNet R18, LaneATT R18 on the development route (3,045 frames; CPU NMS port verified on an idle GPU) | `lane_baselines/SECTION5_FULL_EVALUATION_REPORT.md` *[F]* |
| E. Monitoring M0 and extensions (development) | ~35 scores × 8 targets, leave-one-variant-out clear calibration, AUROC/AUPRC, alert budgets, risk–coverage; STOP energy/Mahalanobis (eval_run_3/4) | `monitoring/m0/`, `monitoring/m0_ext/`, `stop_monitoring/` *[F]* |
| F. Independent scenes | M1 v1 (failed gate) → M1 v2 pilot (no-go) → r1, r2 remediation → v2.1 execution → v2.1a lane re-acquisition and STOP acquisition → frozen analyses | `m1_lane`, `m1v2*`, `m1v2_1*`, `m1v2_1a_*` *[F/N]* |
| G. Section 8 follow-ups | failure-type split, CLRNet curvature check, matched spurious-box comparison, validation report | `section8_followup/`, `section8_validation/` *[F]* |
| H. Collaborator audit | read-only verification of V4.1 items P0-1…P2-10 | `collaborator_review/` *[F, partly R]* |
| I. IMON-1 | CPU-only independent-scene monitoring under a frozen protocol | `independent_monitoring/` *[F, M-H1/H2/H4 R]* |
| J. This package | V4.2, reports, independent re-derivation | `FINAL_RESEARCH_PACKAGE/` |

## 3. Datasets and scenes

| Set | Content | Counts | Role |
|---|---|---|---|
| Development route | Town10HD_Opt, one route/one STOP sign; 5 variants × 7 fogs | 35 recordings × 181 poses; joint monitoring frame set 3,045 (10.5–51.7 m); STOP evaluation 4,158 eligible frames; 17,096 detector-frames in the re-evaluation (226 border-clipped excluded) | benchmark, models, operating points, monitor design (DEV) |
| Independent lane | 28 routes (22 confirmatory, 4 descriptive, 2 calibration) in 6 towns (Town03/04/05/06/07/10HD); tiers curve, strong curve, junction, mild curve, straight; 50 poses at 1 m | 12,600 PNG (28 × 450: 7 fogs session A + fogs 0/60 session B); 21 retained confirmatory routes (after L-G3 excludes I116_Town06_straight): Town03 3, Town04 7, Town05 4, Town06 5, Town07 1, Town10HD 1 | H-L1/H-L2 (CONF), failure types (EXPL), IMON-1 |
| Independent STOP | 16 encounters (12 primary) screened in Town05/07/12/13/15; 30 poses over 8–60 m | 4,320 RGB (3,360 A + 960 B) + 960 segmentation; 14 retained after SG2 (11 primary, 3 ROI-only; Town05 2, Town07 2, Town12 5, Town13 4, Town15 1) = 2,940 evaluated frames per detector | H-S1–H-S3 (CONF), matched FP (EXPL), IMON-1 |
Routes/encounters were selected from map geometry alone before any image was rendered, with fixed seeds *[N]*. In-band cell: |heading| ≤ 10°, at 21/25/30 m (1,844 cells per model and fog; 12,908 per model).

## 4. Models

| Task | Model | Training / settings | Operating point |
|---|---|---|---|
| Lane | UFLD-v2 | CULane; unmodified | existence argmax; availability = both ego boundaries at the row |
| Lane | CLRNet R18 | CULane; unmodified; CPU NMS port (equivalence verified) | — |
| Lane | LaneATT R18 | CULane; unmodified | — |
| Lane (dev candidates) | LSD, Hough+Canny, polynomial | classical | fail the clear-weather gate (Table 2) |
| STOP | HSV, masked template | tuned on the development route | descriptive only on new scenes (do not transfer) |
| STOP | YOLO26s | COCO STOP class; unmodified | original 0.041; fpb_0.05 0.034 |
| STOP | RF-DETR-L | COCO; unmodified (package version unrecorded) | original 0.043; fpb_0.05 0.292 |
Correctness: lane perpendicular centre error ≤ τ = 0.30 m (sensitivities 0.15, 0.50, row-scaled) with geometric validity; STOP IoU ≥ 0.5 with the ego-sign box. No model was trained or tuned on CARLA data. Monitors: no monitor is trained on failure labels; some use pretrained components (detector outputs, NIQE, BRISQUE) or clear-frame reference statistics (z-normalisation, spectral reference, Mahalanobis Gaussian).

## 5. Experiments in time order, with failed gates and amendments *[N unless marked]*

| # | Experiment | Outcome | Evidence |
|---|---|---|---|
| 1 | Original study (development route) | results reproduced (Tier A 24/24) but several claims needed correction: operating points, lane gate rule, Fourier description, unrecoverable 13.89× ratio | `docs/phase1_audit.md`; `paper_preparation/MANUSCRIPT_TEXT_CORRECTIONS.md` |
| 2 | **M1-Lane v1** (first independent lane attempt, commit `d68e1319`) | **STOPPED_GATE_FAIL at VB1**: 33 label flips = 5.85 % of failures > 5 %; Town07 render instability, cause unknown (wind 0, so not wind) | `m1_lane/STATUS.json`; `m1_lane_posthoc/` |
| 3 | **M1 v2 pilot** | auto verdict NO-GO: PG4 (Town07 35 m chord width), PG6 degenerate; STOP S_Town07_j169 failed pixel repro; no STOP stability gate | `m1v2/PILOT_REPORT.md` |
| 4 | **r1 remediation** | revised gates pass (PG4r perp width 0.961–1.000; PG6r on offset poses); STOP n = 3 provisional → full v2 still NO-GO | `m1v2_r1/REMEDIATION_REPORT.md` |
| 5 | **r2 final design** | 9/9 unreconstructable routes recovered; large maps Town12/13/15 give many STOP junctions; lane: 37/37 G1; protocols frozen 2026-11-19 22:42 UTC (lane sha `491ba214`, STOP `db17531c`); deviations D-1 to D-4 (D-3 outcome-aware) | `m1v2_r2/R2_REPORT.md`, `DEVIATIONS.md` |
| 6 | **v2.1 lane acquisition** | **L-G3 pixel gate failed 15/28 routes** (all at fog 0) → lane would be descriptive; root cause: CARLA sky clouds depend on simulated time since `load_world`; workers rendered different job lists | `m1v2_1_lane` audit, `D3_AUDIT.md`, scratch evidence |
| 7 | Lane diagnostic | reload per batch → 8/8 A-vs-B pass (p95 2.4–4.1×10⁻⁴ vs 2–12×10⁻³) | `m1v2_1a_lane_reload_diag/` |
| 8 | **v2.1a lane re-acquisition** (amendment `91a33c23`; S-INIT gate ≤ 0.10 s) | 252/252 batches; 12,600 PNG; L-G2 pass, S-INIT 0.05–0.10 s, L-G3 pixel 56/56 | `m1v2_1a_lane/` |
| 9 | **v2.1 STOP screen** | 16 encounters (12 primary), 5 towns, 11 expansion attempts; incident I-1 (CARLA server hang, watchdog 900 s) → j4277 technical exclusion | `m1v2_1_stop_screen/`, `INCIDENT_I1.md` |
| 10 | STOP acquisition + D-5 | 144/144 batches; pose check initially failed for Town12/13 (origin rebasing, residual ≤ 3.2×10⁻⁴ m) → deviation D-5 (frame-corrected check; images unaffected) | `m1v2_1_stop_acq/protocol/DEVIATIONS.md` |
| 11 | **Lane evaluation (CONF)** | L-G3 labels 167/168 (**I116_Town06_straight fails**: LaneATT fog 0, 2/12 flips = 16.7 % > 5 %) → 21 routes; L-G4 byte-identical; L-G5 pass; H-L1/H-L2 results | `m1v2_1a_lane_eval/analysis/lane_results.json` *[F, R]* |
| 12 | **STOP evaluation (CONF)** | SG2 fails j15186 and j14758 (12.5 % < 25 % rule) → 14 encounters; sensitivity zero-flip rule would fail 8/16 → descriptive; H-S1–H-S3 | `m1v2_1_stop_acq/analysis/stop_results.json` *[F, R]* |
| 13 | Section 8 follow-up (EXPL) | UFLD loss = 100 % missing output; CLRNet "gain" = availability (83 %); LaneATT opposing effects; matched-FP budget-dependent | `section8_followup/SECTION8_FOLLOWUP_REPORT.md` |
| 14 | Collaborator audit | corrections C1–C25; no hypothesis decision changes | `collaborator_review/` |
| 15 | IMON-1 | freeze 2026-11-26 16:43:33 UTC; 170 s CPU; amendment A1 (technical); M-H2 supported | `independent_monitoring/` |
Other deviations/amendments (full list in S Table S2): A-G (lane GT recomputed from rendered route files; 3/2,294 in-band cells changed), A-D (strict per-fog label-flip rule; "not evaluable" for zero-variance calibration route), A-S (STOP re-init), A-T (template baseline, LFS object hash-verified), D-1/D-2/D-4, I-1.
**Gate failures that shaped the study:** M1-Lane v1 VB1; M1 v2 pilot PG4/PG6; v2.1 L-G3 pixel (sim-time sky); L-G3 label I116; SG2 j15186/j14758; D-5 pose check. All are reported in the manuscript or its supplement.

## 6. Results (summary; full tables in `MASTER_RESULTS_REPORT.md`)

**Development route.** Template fails at Fog15, HSV at Fog30 (R_sign < 0.50); YOLO/RF-DETR stay above 0.50 through Fog90. At the original thresholds RF-DETR has higher coverage with 7–106× YOLO's false-positive boxes; at fpb 0.05 YOLO has higher coverage in every fog (35/35 paired trials) *[F]*. UFLD-v2 25 m availability 84.7 % (Fog30), 88.7 % (Fog75), 57.8 % (Fog90); every failure at 25 m is a missing boundary (139 right, 52 both, 0 wrong). CLRNet/LaneATT keep outputs on this straight route, where straight continuation and a map prior are also 100 % correct. Fourier Fog30>Fog45 anomaly survives every ablation (Spearman 0.994 for the originally described order).
**Monitoring, development route.** Image-only monitors detect fog; within fog×distance strata no deployable monitor beats the distance oracle for STOP misses; confidence/energy rank misses almost perfectly (AUROC 0.95–1.00) but equal the no-box baseline (0.998/1.000); lane reach ≡ label; at clear-calibrated α = 0.05 contrast/dark/spectral alarm on 100 % of non-failure lane frames from fog 15.
**Independent scenes.** See `MASTER_RESULTS_REPORT.md` §2–§5.

## 7. Scientific conclusions and their scope

| Conclusion | Class | Scope / what it does not say |
|---|---|---|
| Failure point depends on detector, operating point and range | DEV | one route; original thresholds |
| UFLD-v2 far-lane fog loss; larger than CLRNet's and LaneATT's | CONF | eligible in-band cells (|heading| ≤ 10°, 21–30 m), 21 routes/6 towns; not sharp curves; CARLA |
| Loss = missing output | EXPL | post-hoc split; also seen on the development route |
| CLRNet's apparent gain = availability, worse where curvature matters | EXPL | 181 cells, 3 routes dominate; cause unknown |
| YOLO26s < RF-DETR-L miss at 25–40 m | CONF at fpb only | margin 0.003; 3.4× spurious-box mismatch; not at original thresholds |
| Matched-rate ranking budget-dependent | EXPL | in-sample thresholds; definition-dependent crossover |
| Image-only monitors do not beat the distance oracle within fog | DEV, replicated EXPL | contrast, dark channel, spectral only |
| Confidence ≈ accept/reject decision for misses | DEV, replicated EXPL | RF-DETR exact at fpb; YOLO +0.027 |
| Box-level confidence separates correct/spurious boxes | CONF (M-H2) | 14 encounters; frame-level confidence does not |
| Alert budgets calibrated on clear weather do not transfer to fog | DEV + EXPL | lane near-constant alarms; STOP 22–78 % at fog ≥ 45 |

## 8. Limitations (consolidated)
Simulation only, one weather factor, histogram exposure; models trained on real data; operating-point dependence of H-S1 (Holm margin 0.003, one-flip SG2 rule, a zero-flip rule makes STOP descriptive); 14 encounters (9 on two large maps), 21 routes (Town04 has 7); FP definition and signage type unresolved; oracle sign unresolved; monitors needing re-inference untested; lane confidence-based wrong-output monitoring untested; internal (not external) pre-specification; CARRIED rows not re-derived; PDFs not compiled in this session.

## 9. Open items and decisions
See `FINAL_CHANGE_LOG.md` §5 and `FINAL_VERIFICATION_REPORT.md` §5.
