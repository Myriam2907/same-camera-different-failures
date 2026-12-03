# Same Camera, Different Failures: pre-manuscript consolidation

Date 2026-11-19. Branch `continuation/phase2` (HEAD d68e1319 + uncommitted post-hoc work; no push).
Server repo `~/Do_with_collected_data/scdf`; all paths below are relative to it unless absolute.

**Status labels:**
- **DEV-FROZEN:** protocol frozen before evaluation, development route.
- **DEV-POSTHOC:** a correction or extension defined after seeing related results, development route.
- **EXPLORATORY:** post-hoc on new scenes after a failed gate.
- **DIAGNOSTIC:** not a frozen-protocol result.

No result here is independent validation, except the M1-Lane material, which is exploratory because its gate failed.

## 1. Source-traceable results matrix (plan sections 1-8)

| § | Claim / result | Exact numbers (denominators) | Protocol / calibration | Status | Sources | Main limitations |
|---|---|---|---|---|---|---|
| 1 | Saved results reproduce the manuscript | Tier A 24/24 checks; 18 original-code outputs bit-identical; Windows and server identical | CSV-only mirror sandbox, SHA-checked scripts | DEV-FROZEN | `continuation/repro/tier_a.py`, `results_continuation/tier_a_server/tier_a_comparison.csv`, `docs/phase1_audit.md` | image-level Tier B (HSV/YOLO rerun) not run; the 13.89× polynomial claim is unrecoverable (`docs/lane_eval_v1.md` §6) |
| 2 | No verified prior work answers the shared-camera multi-task monitoring question | 27 references verified + 8 closest; full-text check in §6 below | DOI / arXiv / proceedings | DONE (abstract level) + full-text check §6 | `docs/related_work_section2.md` | comparison cells from abstracts until §6 is integrated |
| 3 | At the manuscript thresholds RF-DETR has higher coverage at many-fold FP boxes; at a common 0.05 FP/frame budget YOLO has higher coverage and longer sustained range | 35 recordings × 5 trials; 17,096 detector-frames, 226 border-clipped excluded (v2); YOLO beats RF-DETR in 35/35 paired trials at fpb 0.05; RF-DETR Fog45 rebound (recall 0.823) collapses to 0.529 at fpb 0.05 | Calibration on pilot clear recording only (frozen 2026-11-17T19:37Z); thresholds YOLO 0.041 / 0.034, RF-DETR 0.043 / 0.292; IoU ≥ 0.5 one-to-one; v2 eligibility frozen 2026-11-17T20:06Z | DEV-POSTHOC (v2 eligibility) | `docs/stop_reeval_server_v2.md`, `results_continuation/stop_reeval/server_v2/` (`operating_point_comparison.csv`, `figures/pr_curves.*`, `range_first_vs_fp.*`, `distance_coverage_*`) | pilot = trial-3 poses (in-sample); FPs scored only on sign-visible frames; HSV/Template not sweepable; trials not independent |
| 3 | STOP GT completeness | Ego-applicable sign fully labelled. Spurious boxes are facade/fog FPs (RF-DETR original: 51 % + 26 % of 8,646) **and real non-applicable signage**: rear of a cross-street STOP sign + yield sign = 91 % (YOLO@0.041, 289/318), 88 % (YOLO@0.034), 21 % (RF-DETR@0.043), 78 % (RF-DETR@0.292, 271/349) | location clustering + visual crops; CARLA inventory: 3 STOP actors at the junction | DEV-POSTHOC check | `results_continuation/stop_gt_check/STOP_GT_CHECK.md` (+ crops) | attribution by location, spot-checked visually, not box by box |
| 4 | UFLD-v2 lane: fog removes far outputs, not accuracy | 3,045 frames, 54,810 cells; 25 m availability Fog30 / 75 / 90 = 0.847 / 0.887 / 0.578; every available output corridor-correct (τ 0.15-0.50 m); reliable range (q 0.9, τ 0.30) 25 m except Fog30 23, Fog75 23, Fog90 19 m | L1 protocol frozen 2026-11-17T21:51Z; eligibility map-only (v1 frozen 20:34Z); strict cross-env S3 FAILED, revised check passed | DEV-FROZEN (L1) | `results_continuation/lane_eval/l1/REPORT.md`, `analysis/summary_common55.csv`, `reliable_range.csv` | 25 m = grid ceiling; 3 independent availability levels beyond 19 m (anchor sharing); new env is reference |
| 5 | Two more functioning lane models; UFLD's far loss is model-specific | CLRNet R18 and LaneATT R18: clear gate PASS (cond. MAE 4.89 / 3.69 px vs trivial 43.0; n = 435); availability = correctness 1.00 at every fog, row and trial (3,045 frames); reliable range ≥ 25 m everywhere; two passes identical; NMS CPU port = CUDA (305/305; 292/305 + 13 duplicate-tie swaps) | protocols frozen before inference (2026-11-18T22:08Z / 22:12Z), a-priori crop, GT-free ego rule | DEV-POSTHOC baselines | `results_continuation/lane_baselines/SECTION5_FULL_EVALUATION_REPORT.md`, `full_eval/` | straight route: far correctness also achieved by straight continuation (B3) and a map prior (B2) → not evidence of far visibility; CULane models on CARLA; CondLaneNet blocked (THC) |
| 6 | Fourier Fog30 anomaly is in the images, not the score formulation | O reproduces frozen distances (3,045 positions, rel. diff 1e-13) and the 20-26 m window; Fog30 > Fog45 in 5/5 trials for all 5 variants; brightness-matched gain explains ~22 % of the clear→Fog30 distance | one change at a time; samples 51-137 only (LFS) | DEV-POSTHOC | `results_continuation/fourier_ablation/` (`ablation_table.csv`, `brightness_sensitivity_*`, `reproduction_check.json`), `docs/phase2b_completion_report.md` | 87 of 181 positions (threshold 2.771e-6 vs saved 2.807e-6); 8-bit transforms ≠ camera exposure |
| 7 | Image-only monitors detect fog, not failure; model signals are decision-coupled | M0 labels: lane_fail_25 191/1,925; lane_fail_21 43/2,205; stop_miss YOLO 859/3,045, RF-DETR 1,102/3,045; stop_spur YOLO 211/3,045, RF-DETR 266/3,045. Image-only within fog strata: AUROC 0.28-0.57 at lane Fog30 (distance oracle 0.73); clear-budget alarms 56-86 % of non-failures. Existence p 0.98-1.00; STOP max-conf 1.00 for misses (decision variable) | clear LOO-by-trial calibration; support ≥ 30/30; M0 frozen 2026-11-17T22:15Z; extensions (NIQE, BRISQUE, MSP, energy, Mahalanobis, Fourier variants) post-hoc, regression vs M0 exact | DEV-FROZEN (M0) + DEV-POSTHOC (m0_ext) | `results_continuation/monitoring/m0/report/M0_REPORT.md`, `monitoring/m0_ext/run_1/`, `report/` | one route; labels UFLD-specific (§3 below); spurious-STOP labels mostly non-applicable signage (§1 row 3) |
| 8 | Independent scenes (lane) | M1-Lane 13,500 renders, 16 routes, 5 towns. **Frozen gate VB1 FAILED** (33 flips = 5.85 % of failures > 5 %). Exploratory evaluate (frozen code, redirected): 33,411 eval cells, 4,007 failures; failures 99.7 % missing outputs; image-only 0/18 fog × distance strata with CI > 0.5 | M1 protocol frozen 2026-11-18T02:25Z; post-hoc variants Town07 included / excluded, deterministic | **EXPLORATORY** | `results_continuation/m1_lane/STATUS.json`, `m1_lane_posthoc/M1_LANE_POSTHOC_REPORT.md` | VB1 fail stands; Town07 (only unseen town) render-unstable: time-varying vegetation render state, **cause unknown** (renders used wind 0); route-cluster bootstrap over 11-12 routes |
| 8 | Independent scenes (STOP) | not feasible: 9 independent physical-STOP intersections in 2 towns outside the development junction | inventory | NOT DONE (documented) | `results_continuation/m1_feasibility/M1_FEASIBILITY_REPORT.md`, `docs/m1_lane_pilot_design.md` §7 | asset limitation |
| 9 | Learned monitor | not built; documented decision | — | optional, DONE as decision | `docs/monitoring_m0.md` | — |

## 2. Integrated lane findings: three quantities kept separate
1. **Output availability:** does the model report both ego boundaries at a distance?
   - UFLD-v2 loses far outputs under fog (25 m: down to 0.578 at Fog90).
   - CLRNet and LaneATT do not (1.00 everywhere) on this straight route.
2. **Geometric correctness, given output:**
   - Every available output of all three models is a correct corridor (τ 0.15 m), with centre error 3-8 cm.
   - Fog does not degrade geometry for any model.
   - At matched poses, positions move ≤ 1 px between clear and fog.
3. **Evidence of far-lane visibility:** not established for any model in fog.
   - Far-masking shows far image content is used in clear weather (masking beyond 15 m: 25 m correctness 8 % / 0 % / 0 %).
   - But on this straight road, straight continuation of each model's own 9-12 m output (B3) is 100 % correct at
     25 m in every fog, and a map prior (B2) is also 100 %.
   - The far-range metric therefore cannot separate perception from continuation here.

**Wording for the paper:**
- "Under fog, UFLD-v2 increasingly withholds its far lane estimate, while CLRNet and LaneATT keep producing far
  estimates that remain geometrically correct on this straight route."
- "Lane range under fog is a property of the model's output decision. Whether far estimates in fog are supported by
  visible markings cannot be determined on a straight route."

## 3. Monitoring labels reinterpreted (M0, m0_ext, M1 exploratory)
- **Lane labels are UFLD-specific output failures.** `lane_fail_{19..25}` derive from UFLD-v2 L1 outputs. 100 % of
  dev-route failures are missing outputs (139 right, 52 both, 0 wrong geometry). With CLRNet or LaneATT there are no
  lane failures on this route, so these labels mean "UFLD withheld its output", not "the lane was unreliable".
- **Decision-coupled signals (not independent predictors):**
  - UFLD existence probability (AUROC 0.98-1.00), existence energy (0.93-1.00) and reach;
  - STOP maximum confidence for misses (1.00; misses are absences of an accepted box);
  - UFLD width instability is partly definitional (defined as 1 when output is missing).
- **Independent predictors:**
  - Image-only (contrast, dark channel, Fourier, NIQE, BRISQUE): no reliable within-stratum value. BRISQUE rates fog
    as better quality, and its orientation flips between strata.
  - Model-dependent, not the decision variable: Mahalanobis features behave as a fog detector (85 % false alarms).
    UFLD row-logit energy reaches AUROC 0.79-0.84 within fog strata, but it is model internal and adjacent to the
    decision.
  - Task-specific consistency: weak on lane (0.52-0.61); STOP "unsupported box" 0.63 for spurious boxes.
- **Spurious-STOP labels:** 92 % (YOLO) / 80 % (RF-DETR) of failure frames contain a box on the rear of a
  cross-street STOP sign or a yield sign. The labels therefore encode a GT-definition-dependent event near the
  junction.
- **Same warning, different meaning:** Fourier pooled AUROC is 0.79 for RF-DETR misses vs 0.33 for RF-DETR spurious
  boxes. This stands, with the caveat above on what "spurious" means.

## 4. M1-Lane status (preserved)
- **Frozen:** `STOPPED_GATE_FAIL` at VB1. VA1-VA3, VB2, VB3 and label implementation pass. All data preserved
  (checksums unchanged across all later work).
- **Exploratory only:** Town07 included vs excluded (metric values change ≤ 0.04 AUROC; supported strata 29 vs 23).
- **Town07:** time-varying render state on roadside vegetation, cause unknown (correction applied 2026-11-19).
  Unseen-town generalisation is unsupported (n = 1 route, unstable).

## 5. Corrections applied or required (no frozen file modified)

| Claim | Correction | Where applied |
|---|---|---|
| Town07 "wind-animated foliage" | cause unknown; wind = 0 | `m1_lane_posthoc/M1_LANE_POSTHOC_REPORT.md` (dated note); `docs/phase2b_completion_report.md` |
| "Spurious STOP = nothing there" | mostly non-applicable real signage at the common budget | `stop_gt_check/STOP_GT_CHECK.md`; manuscript to state |
| Lane far-range loss as a fog property | UFLD-specific | §2 above |
| Fourier normalisation description | paper text ≠ code (code normalises 2-D log-power before radial mean); conclusions unchanged (A4 Spearman 0.994) | manuscript to fix |
| 13.89× polynomial ratio | unrecoverable; remove | manuscript to fix |
| Manuscript lane gate | inconsistent criteria across methods; with consistent criteria UFLD still the sole classical-vs-learned pass (now three learned pass) | manuscript to fix |

## 6. Related work: full-text verification (10 closest papers read in full; `docs/related_work_section2.md` §2.1b)

| Claim | Verdict | Evidence | Revised claim |
|---|---|---|---|
| C1 no prior multi-task, shared-camera monitor comparison | **needs revision** | Sun et al. (2110.02549) predicts per-task failures for several tasks from one image (incl. Foggy Cityscapes), with a trained monitor and no image-quality monitors. Keser and Becker compare input vs model-dependent monitors for one task with OOD/degradation labels | "no prior work compares untrained image-level, model-dependent and task-consistency monitors as per-task failure predictors for heterogeneous driving tasks sharing one camera" |
| C2 controlled fog | **narrow** | graded fog exists in Foggy Cityscapes, Becker (5 severities), Zhang (Automold); fog is injected in SelfOracle/ThirdEye/Grewal | new: pose-matched 7-level CARLA sweep, fog × distance strata, per-task failure labels |
| C3 image-quality-for-detection is task-specific | **supported**; details corrected | trained on detector-performance labels (YOLOv3; mean of 3 detectors; YOLOv4/DINO). Kong finds BRISQUE/BLIINDS-II correlate poorly with detection accuracy | wording in §2.2 |
| C4 AD-testing input-vs-model comparisons are single-task | **supported** | one steering ADS in Udacity, system-level failures. SelfOracle alone has no model-level monitor; ThirdEye/Grewal compare against it; Grewal finds UQ stronger | wording in §2.2 |

**Net effect:** the contribution is narrower but intact. Cite Sun et al. and Keser et al. as closest prior work.
Kong et al.'s NR-IQA result corroborates our NIQE/BRISQUE finding. Rahman 2019 is the closest STOP-specific work.
Two items are preprints (Keser, Becker) and Sun et al.'s venue is unverified: check them before citing.

## 7. Completion checklist against the plan

| Plan item | Required? | Status |
|---|---|---|
| §1 setup guide, result map, dependency list | required | DONE (Tier B image rerun not done) |
| §2 related work, contribution, baselines | required | DONE; full-text check §6 |
| §3 PR, range-vs-FP, operating-point table, distance coverage, explanation, GT completeness | required | DONE (HSV/Template PR not sweepable; FPs off-approach unscorable) |
| §4 availability / error vs distance, distance × fog, reliability requirements and sensitivity | required | DONE (dev route; 25 m ceiling) |
| §5 ≥ 3 functioning lane models with wrappers, clear validation, examples, same metrics | required | DONE (UFLD, CLRNet, LaneATT); CondLaneNet blocker documented |
| §6 Fourier ablation, brightness plots, failure detection of variants, exposure statement | required | DONE (samples 51-137) |
| §7 monitor-by-task comparison, curves, missed-failure examples, NR-IQA, published uncertainty baseline, no-output handling | required | DONE for lane; STOP energy/Mahalanobis not implemented (needs detector re-run); MC-Dropout not done |
| §8 inventory, splits, new recordings, held-out results, generalisation comparison | required | PARTIAL: lane exploratory after VB1 fail; STOP infeasible (documented) |
| §9 learned monitor | optional | decision documented |
| §10 manuscript, traceable figures, commands, readiness | required | NOT STARTED (by instruction); traceability prepared here |
| Archives | — | **refreshed and verified 2026-11-19**: `~/Do_with_collected_data/archives/scdf_continuation_20261119/` (298 MB, 2,040 files, SHA-256 `abdc477a…6bd0`; all files re-verified after extraction; git bundle valid; 6 env exports incl. scdf-iqa / scdf-clrnet / scdf-laneatt). Local copy in `project/archives/scdf_continuation_20261119/` (`sha256sum -c` OK). Previous archive `…20261118` kept and re-verified. Excluded: renders, raw frame PNGs, regenerable diff maps, and the live `m1_lane_pilot/logs/gpu_samples.csv` (appended by the leftover logger). This document's archived copy predates this row. |

## 8. Proposed manuscript outline
1. **Introduction.** One camera, several tasks: does an image-level warning tell us which output to distrust? Fog as
   a controlled stressor. Contributions (revised; §6).
2. **Related work.** Runtime perception monitoring; image quality vs detection; input- vs model-level monitors in AD
   testing; robustness benchmarks; selective prediction.
3. **Setup.** CARLA frozen-pose fog sweep (35 recordings, matched poses, 5 lateral variants); tasks; models (STOP:
   HSV, template, YOLO, RF-DETR; lane: UFLD-v2, CLRNet, LaneATT); GT and eligibility; what is development vs new-scene
   data.
4. **Evaluation protocol.** Failure definitions per task; availability vs conditional accuracy; operating points
   (original vs common FP budget); reliability range rule; monitor families and information access; calibration on
   clear only; metrics (AUROC/AUPRC with prevalence, risk-coverage, alert budgets); strata; frozen protocols and
   post-hoc labels.
5. **Results: task behaviour under fog.**
   - 5.1 STOP: operating-point dependence; GT and FP semantics.
   - 5.2 Lane: availability vs geometry across three models; the straight-route limitation.
   - 5.3 Image statistics and the Fourier/exposure anomaly (ablation).
6. **Results: monitoring.** Image-only monitors measure fog; decision coupling of model signals; the same warning
   means different things per task; NR-IQA and published uncertainty baselines; missed failures.
7. **New scenes (exploratory).** M1-Lane design, the failed VB1 gate and the Town07 instability; exploratory
   sensitivity results; what does and does not generalise.
8. **Discussion and limitations.** Single route and town for the main results; simulator rendering; perception
   reliability ≠ driving safety; label dependence on model and GT definition; no causal exposure claim.
9. **Conclusion.**

Appendix: reproducibility (commands, environments, protocol hashes, archive), full tables.

## 9. Prioritised remaining blockers before / while writing

| # | Blocker | Importance | Effort | Grading risk |
|---|---|---|---|---|
| 1 | Manuscript rewrite (§10) integrating corrections §5 and the wording in §2-3 | highest | high | highest |
| 2 | Integrate the related-work full-text check into §2 and the contribution claims | high | low | high |
| 3 | Independent-scene evidence: either report M1 as exploratory (acceptable) or a pre-registered M1-Lane v2 with curved/junction routes, which would also test far-lane visibility | high | high (GPU, rendering) | medium |
| 4 | STOP energy/Mahalanobis baselines (detector re-run, GPU) or justify omission (MSP present) | medium | medium | medium |
| 5 | Tier B image-level detector reproduction (HSV/YOLO on one recording) | low-medium | low | low-medium |
| 6 | Commit or otherwise publish the continuation code/results to a shared location (currently server + two archives only; no push without approval) | medium | low | medium |
| 7 | Stop the leftover pilot GPU logger (PID 3417593) | low | trivial | low |
