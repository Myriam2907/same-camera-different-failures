# Same Camera, Different Failures: final consolidation v2 (paper-ready evidence)

- **Date:** 2026-11-23 (UTC).
- **Supersedes, without modifying:** `docs/FINAL_CONSOLIDATION.md` (sha256 `7396772e…`, written 2026-11-18 22:45 UTC). That file is preserved unchanged and remains the record of the pre-Section-8 state.
- **Server repo:** `~/Do_with_collected_data/scdf`, branch `continuation/phase2`. Nothing committed or pushed.
- **Paths:** relative to the repo root.
- **Scope:** built only from existing frozen outputs and the Section 8 follow-up. No render, inference or retraining was done for this package.

## 0. Evidence classes used throughout

| Label | Meaning |
|---|---|
| **CONFIRMATORY** | Pre-registered hypothesis on independent scenes, frozen protocol and analysis plan, family-wise α = 0.05 (Holm). Only Section 8 H-L1/H-L2 and H-S1/H-S2/H-S3 carry this label. |
| **EXPLORATORY** | Post-hoc analysis of frozen outputs (independent scenes or development route). Effect sizes and unadjusted p are descriptive; no confirmatory claim. |
| **DESCRIPTIVE** | Tables or rates reported without a hypothesis test, including the development-route results and baselines that do not transfer. |
| DEV-FROZEN / DEV-POSTHOC | Development route (Town10HD, one route, 35 recordings, 5 non-independent lateral-phase trials); protocol frozen before evaluation / defined after related results. **Never independent validation.** |

**Mandatory limitations** (carried into every relevant claim below and into the manuscript):
1. **H-S1** is significant only at the pre-registered fpb_0.05 thresholds:
   - Holm p = 0.047, with a margin of 0.003.
   - It is not significant at the original thresholds.
   - Those thresholds give YOLO 3.4× RF-DETR's spurious-box rate on the new scenes.
   - At empirically matched FP rates (exploratory) the ranking is budget-dependent and not significant.
2. **SG2 sensitivity:** STOP is confirmatory under the frozen ≤ 1-flip rule (2/16 excluded). A zero-flip rule would exclude 8/16 (50 % > 25 %), and all STOP results would then be descriptive.
3. **Monitoring** (image-only, model-dependent, task-specific monitors) was evaluated only on the development route. **No monitor was validated on the independent scenes** (L-G7 / Q3 not run).

## 1. Source-traceable results matrix (plan sections 1-8)

| § | Claim (corrected wording) | Exact numbers | Class | Primary source | Limitations |
|---|---|---|---|---|---|
| 1 | Saved results reproduce the original manuscript's numbers. | Tier A 24/24 checks; 18 original-code outputs bit-identical on Windows and server. | DEV-FROZEN | `results_continuation/tier_a_server/tier_a_comparison.csv`; `docs/phase1_audit.md` | Tier B image-level rerun not done; the 13.89× ratio is unrecoverable (§5 of `MANUSCRIPT_TEXT_CORRECTIONS.md`). |
| 2 | No verified prior work compares untrained image-level, model-dependent and task-consistency monitors as per-task failure predictors for heterogeneous driving tasks sharing one camera. Closest: Sun et al. (ICRA 2022, trained multi-task monitor) and Keser et al. (BMVC 2025, input vs model monitors, OOD labels). | Related-work list verified at metadata level (2026-11-18); 10 closest read in full; manuscript and new references audited 2026-11-23. | DONE | `docs/related_work_section2.md`; `paper_preparation/RELATED_WORK_CORRECTIONS.md`; `paper_preparation/REFERENCE_AUDIT.md` | Some metadata unverified (see `REFERENCE_AUDIT.md`). |
| 3 | **Development route:** with thresholds calibrated on the development pilot, YOLO26s has higher coverage than RF-DETR-L at the common 0.05 FP/frame budget (35/35 paired trials). At the original thresholds RF-DETR has higher coverage at many-fold more FP boxes. | 17,096 detector-frames; RF-DETR Fog45 rebound 0.823 → 0.529 at fpb 0.05. | DEV-POSTHOC | `docs/stop_reeval_server_v2.md`; `results_continuation/stop_reeval/server_v2/` | Pilot = trial-3 poses (in-sample); FPs scored only on sign-visible frames. |
| 3 | **Development route:** most spurious STOP boxes are real, ego-irrelevant signs (rear of a cross-street STOP sign, a yield sign). | YOLO@0.041 91 %, YOLO@0.034 88 %, RF-DETR@0.043 21 %, RF-DETR@0.292 78 %. | DEV-POSTHOC | `results_continuation/stop_gt_check/STOP_GT_CHECK.md` | Attribution by location (visually spot-checked). On new scenes this is descriptive only (H-S3 not confirmed; §8 below). |
| 4 | **Development route:** for UFLD-v2, fog removes far outputs rather than degrading their accuracy. | 25 m availability Fog30 / 75 / 90 = 0.847 / 0.887 / 0.578; every available output corridor-correct. | DEV-FROZEN (L1) | `results_continuation/lane_eval/l1/REPORT.md` | 25 m grid ceiling. Generalises to independent routes for UFLD only (§8, EXPLORATORY F1). |
| 5 | **Development route:** CLRNet R18 and LaneATT R18 pass the clear gate and keep far outputs in fog on the straight route. On that straight route, straight continuation (B3) and a map prior (B2) are also 100 % correct at 25 m, so far correctness there is not evidence of far visibility. | availability = correctness 1.00 at every fog, row and trial (3,045 frames). | DEV-POSTHOC | `results_continuation/lane_baselines/SECTION5_FULL_EVALUATION_REPORT.md` | **Scope:** straight development route only. On independent routes, CLRNet/LaneATT availability is 0.45-1.00 and correctness-given-output is 0.87-0.97 (§8). |
| 6 | The Fourier Fog30 > Fog45 anomaly is in the images, not in the score formulation. The described pipeline is corrected (normalise the 2-D log-power before radial averaging). | O reproduces frozen distances (rel. diff 1e-13); Fog30 > Fog45 in 5/5 trials for all 5 variants; paper-order variant A4 Spearman 0.994 vs O. | DEV-POSTHOC | `results_continuation/fourier_ablation/`; `docs/phase2b_completion_report.md` | 87 of 181 positions (LFS); 8-bit transforms ≠ camera exposure. |
| 7 | **Development route only:** image-only monitors detect fog, not failure. Model-dependent scores split into decision-coupled scores (MSP, energy) and fog-detector-like scores (Mahalanobis). STOP energy and Mahalanobis **were implemented** (see `SECTION7_MONITORING_RECONCILIATION.md`). | Energy miss AUROC 0.93-1.00 (decision-coupled); Mahalanobis 0.56-0.89 with 83-87 % false alarms at α = 0.05; image-only 0.49-0.96, unstable across strata. | DEV-FROZEN (M0) + DEV-POSTHOC | `results_continuation/monitoring/m0/report/M0_REPORT.md`; `monitoring/m0_ext/`; `results_continuation/stop_monitoring/SECTION7_COMPLETION_REPORT.md`, `eval_run_3` (= `eval_run_4`) | **Not validated on independent scenes.** One route; labels model-specific; ~35 scores × 8 targets (exploratory multiplicity). |
| 8 | **Independent scenes, lane (CONFIRMATORY):** UFLD-v2's in-band far-lane correctness drops under fog (H-L1), and more than CLRNet's and LaneATT's (H-L2). | 21 routes / 6 towns; UFLD d = +0.346 [0.164, 0.523], Holm p = 0.003; UFLD − CLRNet +0.470 (Holm 1.4e-4); UFLD − LaneATT +0.338 (Holm 6.4e-4). CLRNet d = −0.124 and LaneATT +0.008, both not rejected. | **CONFIRMATORY** | `results_continuation/m1v2_1a_lane_eval/analysis/lane_results.json`; `section8_validation/SECTION8_INDEPENDENT_SCENE_REPORT.md` | Restricted to in-band cells (\|heading\| ≤ 10°) at 21-30 m; the curvature floor makes sharp curves untestable. |
| 8 | **Independent scenes, lane (EXPLORATORY):** UFLD's fog loss is withdrawal of output; its surviving outputs stay correct. CLRNet's apparent gain is mostly more outputs, and it is less accurate in fog where curvature matters. LaneATT's null d hides opposing effects. | UFLD Δ missing +0.394, correct-given-output 0.953 → 1.000. CLRNet 83 % of d from availability; discriminative cells 0.845 → 0.768. | EXPLORATORY | `section8_followup/SECTION8_FOLLOWUP_REPORT.md` §1; `section8_followup/lane/` | Discriminative cells n = 181, 3 routes dominate. |
| 8 | **Independent scenes, STOP (CONFIRMATORY):** see the §2 table. | 14 encounters (11 PRIMARY) / 5 towns after SG2. | **CONFIRMATORY** | `results_continuation/m1v2_1_stop_acq/analysis/stop_results.json` | Limitations 1-2 above. |
| 8 | **Independent scenes, STOP (EXPLORATORY):** at empirically matched FP rates the YOLO/RF-DETR ranking depends on the FP budget. | RF-DETR misses less at ≤ 0.1 FPB (mean D −0.08 to −0.20, 10-11 of 14 encounters); YOLO misses less at ≥ 0.3 (+0.07 to +0.08). No sign test p < 0.05. | EXPLORATORY | `section8_followup/stop/stop_fp_matched_results.json` | In-sample thresholds (LOEO gives the same pattern). |
| 8 | HSV and template STOP baselines do not transfer to the independent scenes. | HSV misses 39-61 % at 8-15 m and ≥ 94 % beyond; template ≥ 88 % everywhere. | DESCRIPTIVE | `m1v2_1_stop_acq/analysis/stop_results.json`, `template_descriptive.json` | Not fog comparisons. |
| 8 | First M1-Lane attempt (v1) failed its frozen stability gate VB1 and is reported as history. | VB1: 33 flips = 5.85 % of failures > 5 %. | EXPLORATORY (history) | `results_continuation/m1_lane/STATUS.json`; `m1_lane_posthoc/M1_LANE_POSTHOC_REPORT.md` | Town07 vegetation instability: cause unknown. |
| 9 | Learned monitor not built (documented decision). | — | DONE (decision) | `docs/monitoring_m0.md` | — |

## 2. Section 8 confirmatory results (independent scenes)

| Hypothesis | Statistic | Result | Holm p | Decision |
|---|---|---|---|---|
| H-L1 UFLD-v2 | route d (fog 0 − mean fog 60/75/90), in-band 21-30 m; one-sided sign-flip | +0.346 [0.164, 0.523]; 16+/2 0/3− | 0.0030 | H0 rejected (fog loss) |
| H-L1 CLRNet | same | −0.124 [−0.212, −0.047]; 5/5/11 | 0.998 | not rejected (descriptively *higher* in fog) |
| H-L1 LaneATT | same | +0.008 [−0.106, 0.116]; 9/3/9 | 0.887 | not rejected |
| H-L2 UFLD − CLRNet | route difference of d | +0.470 [0.287, 0.651]; 17/0/4 | 1.4e-4 | rejected |
| H-L2 UFLD − LaneATT | same | +0.338 [0.165, 0.511]; 16/1/4 | 6.4e-4 | rejected |
| **H-S1 @ fpb_0.05 (primary)** | Δ = RF-DETR − YOLO miss rate at 25-40 m (mean over 7 fogs); two-sided exact sign test | +0.192 [0.096, 0.297]; 10 vs 1, 3 ties | **0.047** | H0 rejected: YOLO lower, **at these thresholds only** |
| H-S1 @ original (secondary) | same | +0.008 [−0.014, 0.027]; 6 vs 2, 6 ties | 1.0 | not significant |
| H-S2 YOLO / RF-DETR | fog 60/75/90 − fog 0 miss rate, 25-40 m | +0.047 / +0.068 (CIs include 0) | 1.0 / 1.0 | not rejected |
| H-S3 | share of spurious boxes on ego-irrelevant signage − 0.5 (PRIMARY, ≥ 5 spurious frames) | median 0.963 (9 encounters, 8 vs 1) | 0.117 | not rejected |

**H-S1 hypotheses and the meaning of "rejected":**
- H0: among encounters with Δ ≠ 0, positive and negative signs are equally likely.
- H1: two-sided. The protocol states the expected direction (YOLO lower), but the frozen test is two-sided.
- "Rejected" means the per-encounter direction is too consistent for the symmetric null at family-wise α = 0.05, at the two pre-registered thresholds.
- It does not establish a magnitude beyond the CI, a ranking at other thresholds or at matched FP rates, or transfer beyond these CARLA assets.

## 3. Corrected claims C1-C19 (manuscript wording)

The audit is in `section8_followup/SECTION8_FOLLOWUP_REPORT.md` §3. The wording below is final for the manuscript.

| # | Replace | With |
|---|---|---|
| C1 | "No result is independent validation, except M1-Lane (exploratory)" | "Development-route results are not independent validation. Section 8 reports confirmatory independent-scene results under frozen protocols for lane (M1 v2.1a) and STOP (M1 v2.1); the first M1-Lane attempt failed its stability gate and is reported as exploratory history." |
| C2 | "Independent STOP scenes not feasible" | "Small-map STOP inventory was insufficient; using the large maps (Town12/13/15) plus Town05/07, 14 independent STOP encounters in 5 towns passed screening and the blind SG2 stability gate." |
| C3 | "Availability = correctness 1.00 for CLRNet/LaneATT"; "fog does not degrade geometry for any model" | "On the straight development route, all available outputs of all three models were geometrically correct. On 21 independent routes, UFLD-v2's outputs that survive fog remain correct (≥ 95 %), whereas LaneATT's conditional correctness declines in heavy fog and CLRNet's varies by route (exploratory)." |
| C4 | "UFLD-v2 increasingly withholds…, while CLRNet and LaneATT keep producing far estimates…" | "Under fog, UFLD-v2 withholds its far lane estimate rather than producing wrong ones, on the development route and on 21 independent routes (H-L1 confirmatory; the failure-type split is exploratory). CLRNet keeps producing far estimates in fog; LaneATT's far availability also falls at 30-35 m in heavy fog." |
| C5 | "Far-range loss is UFLD-specific" | Keep, citing H-L2. Add: "CLRNet's far in-band correctness is higher under fog (descriptive); this is driven by output availability, and on curve-dependent cells CLRNet becomes less accurate in fog." |
| C6 | "At a common 0.05 FP/frame budget YOLO has higher coverage" | Dev: keep, as "calibrated on the development pilot". New scenes: "With thresholds calibrated on the development route, YOLO26s missed fewer 25-40 m STOP signs than RF-DETR-L (H-S1, 10/11 non-tied encounters, Holm p = 0.047). These thresholds did not transfer: on the new scenes YOLO produced 3.4× more spurious boxes per frame. When FP rates were matched empirically (exploratory), RF-DETR missed fewer signs at low FP budgets and YOLO at high budgets, with no significant difference." |
| C7 | "At the manuscript thresholds RF-DETR has higher coverage at many-fold FP boxes" | "At the original thresholds RF-DETR-L detects more distant (40-60 m) STOP signs than YOLO26s at about seven times the spurious-box rate; at 25-40 m the two do not differ (independent scenes, descriptive)." |
| C8 | "Spurious STOP is mostly non-applicable signage" | "On the development route most spurious STOP boxes were real, ego-irrelevant signs. On independent scenes this held descriptively at the fpb-0.05 thresholds (median per-encounter share 0.96) but was not confirmed (H-S3, Holm p = 0.12), and it does not hold for RF-DETR at its original threshold (0.40)." |
| C9 | "Fog removes far outputs, not accuracy" | "For UFLD-v2, fog removes far outputs rather than degrading their accuracy, on the development route and on 21 independent routes." Do not extend to CLRNet or LaneATT. |
| C10 | (implied) "fog degrades STOP detection" | "Within 40 m, fog up to the heaviest level did not systematically increase STOP misses on independent scenes (H-S2 not confirmed); fog-related misses were concentrated in a few encounters and at 40-60 m (descriptive)." |
| C11 | Monitoring conclusions | Append "(development route only; monitors were not evaluated on the independent scenes)". |
| C12 | "Unseen-town generalisation unsupported (Town07)" | "The first M1-Lane attempt could not support unseen-town claims (Town07 render instability). In M1 v2.1a, with per-batch world re-initialisation, routes from six towns including Town07 passed the repeat-stability gate." |
| C13 | Town07 cause | "The v2.1 repeat-stability failure was traced to simulation-time-dependent sky state and removed by re-initialising the world before every batch; the earlier Town07 vegetation instability remains unexplained." |
| C14 | HSV / template as STOP baselines | "The colour (HSV) and template baselines, tuned on the development route, did not transfer to the independent scenes (template ≥ 88 % misses at every distance); they are reported descriptively and not compared under fog." |
| C15 | Outline item 7 "New scenes (exploratory)" | "Independent scenes (confirmatory): design, gates, amendments D-1 to D-5, results; first attempt (exploratory, failed gate) as history." |
| C16 | Archive / commit status | State it at submission time. The archive refresh is pending approval (the last archive `scdf_continuation_20261119` predates v2). |
| C17 | "STOP energy/Mahalanobis not implemented" | See `SECTION7_MONITORING_RECONCILIATION.md`: implemented (development route), with the wording given there. |
| C18 | Section 8 report §7.3 "CLRNet mechanism unknown" | Replace with the C5 wording. The network-level cause remains unknown. |
| C19 | Section 8 report §4.4 H-S1 FP caveat | Add the matched-FP result (C6), labelled exploratory. |

**Manuscript-text corrections** (Fourier description, 13.89×, lane gate) are in `MANUSCRIPT_TEXT_CORRECTIONS.md`.

## 4. Figures prepared (all under `results_continuation/paper_preparation/figures/`)

| Figure | Content | Class | Data (table view) |
|---|---|---|---|
| P1 `P1_lane_route_effects.{pdf,png}` | route-level H-L1 d per model, mean ± route-bootstrap CI, Holm p | CONFIRMATORY statistic | `P1_lane_route_effects_data.csv` |
| P2 `P2_failure_type_decomposition.{pdf,png}` | correct / both missing / one missing / wrong, by fog, in-band 21-30 m | EXPLORATORY (F1) | `P2_…_data.csv` |
| P3 `P3_availability_vs_conditional_correctness.{pdf,png}` | availability; correct-given-output; CLRNet on curve-dependent vs straight-continuation-correct cells | EXPLORATORY (F1/F1b) | `P3_…_data.csv` |
| P4 `P4_stop_miss_vs_fp_tradeoff.{pdf,png}` | 25-40 m and 40-60 m miss rate vs spurious boxes/frame with frozen operating points; matched-FP difference D | curves and (c) EXPLORATORY; markers = frozen H-S1 operating points | `P4_…_data.csv`, `P4_frozen_operating_points_exact.csv` |

## 5. Operational notes

- **Leftover logger:** PID 3417593 (orphaned `nvidia-smi` loop, started 2026-11-18 00:46 UTC) was stopped on 2026-11-23 at 17:33:52 UTC.
  - Checked first: identity, owner user1, no pilot worker running, no other process or code using `gpu_samples.csv`.
  - Evidence: `paper_preparation/evidence/logger_stop/`.
  - `gpu_samples.csv` was left in place (65,270 lines; final sha256 `9087719b…`).
- Nothing is committed or pushed. The archive refresh needs approval.
