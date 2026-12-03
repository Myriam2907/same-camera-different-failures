# Point-by-point response to the collaborator review (V4.1 → V4.2)

Written 2026-11-26 (UTC). Manuscript references are to `manuscript_v4.2/main.tex` ("M") and `supp.tex` ("S"), by section and label so that they survive re-flow.
Evidence labels: **RE-DERIVED** = recomputed in this package from per-unit values or raw tables (`code/verify_final.py`, `verification/VERIFICATION_RESULTS.csv`); **READ** = value read from a frozen primary output; **CARRIED** = taken from an earlier report and not re-derived.

## 0. Scope note: 10 comments are recorded, not 11

The review text that started the audit (session transcript, 2026-11-26, first message) contains **ten** numbered items: P0-1 … P0-4, P1-5 … P1-9, P2-10. The brief for this package refers to "11 collaborator comments". No file, report or transcript available to me contains an eleventh comment, and I have not invented one. This document answers all ten recorded items. **If an eleventh comment exists, send its text and it will be added (it will probably be a wording change; nothing below depends on it).**

## 1. Summary

| # | Pri | Comment (short) | Verdict | Changes applied in V4.2 (change IDs, see `FINAL_CHANGE_LOG.md`) | Remaining limitation |
|---|---|---|---|---|---|
| 1 | P0 | STOP matching, IoU 0.1–0.5, duplicates, ego-irrelevant signs; spurious vs false positive | correct; naming and definitions were wrong, numbers were not | C7, C8, C9 (+ Table 6 caption) | sign type of "signage" boxes unknown (needs a CARLA actor query) |
| 2 | P0 | 5 % alert budget: population, rule, ties, denominators, realised rates | correct; rules were undisclosed; all 27 monitor×target alert sets reproduce exactly | C10, C11 | STOP budgets use the oracle distance band; same-scene calibration |
| 3 | P0 | score direction and test-dependent calibration | correct; orientation was fixed in code before outputs; 6 test-dependent elements disclosed | C12 | rationale for the negative spurious-box oracle sign cannot be established |
| 4 | P0 | lane-reach formula, missing-output baseline, wrong outputs, decision coupling | correct; lane reach ≡ label; "blind to confident wrong outputs" unsupported | C1, C2, C20 | wrong-output *lane* monitoring by confidence still untested (confidences not saved) |
| 5 | P1 | tables, figures, abstract, conclusion vs sources | 4 small corrections + 1 count; nothing changes a hypothesis decision | C5, C13, C14, C11 (+C3) | some tables/figures CARRIED (listed in §6) |
| 6 | P1 | 12,600 lane / 5,568 STOP counts | lane verified; **5,568 is a file count; 4,320 RGB frames** | C3, C25 | none |
| 7 | P1 | dated protocols, amendments, exclusions, families, p-values | correct in part; timing claim and "blind"/"pre-registered" wording wrong | C4, C15, C16, C17 (+C5) | freezes are internal (private repository), not externally time-stamped |
| 8 | P1 | independent-scene monitoring feasibility | feasible on CPU for a subset; **executed (IMON-1)** | new §4.7, §7.3, S8; abstract, discussion, conclusion | monitors needing re-inference not tested |
| 9 | P1 | YOLO–RF-DETR conclusions tied to operating points; matching exploratory | verified; one wording correction | C18 | matched comparison in-sample; non-signage recalibrated CIs not computed |
| 10 | P2 | "untrained", generalisation, repetition | correct | C6, C19, C21 (partly) | C22–C24 repetition cuts not applied (see change log) |

## 2. Item-by-item

### 1 (P0). STOP matching, IoU 0.1–0.5, duplicates, unmatched boxes, ego-irrelevant signs
**Comment.** Verify matching; handle IoU 0.1–0.5 and duplicates; distinguish spurious-box metrics from conventional false positives.
**Evidence (RE-DERIVED from code and raw boxes).** `collaborator_review/COLLABORATOR_REVIEW_AUDIT.md` P0-1; scripts `collaborator_review/code/a1_stop_fp_definitions.py`; data `collaborator_review/data/A1_*`; code locations `analyze_stop_v21a.py labels()` L80–97 (sha `a314e75e…`), `m0.py stop_labels()` L223–252, `calibrate.py sweep_counts()` L25–48.
Four definitions exist: miss (no accepted box with IoU ≥ 0.5), SPUR (accepted box with IoU < 0.1 to the ego sign; evaluated quantity), CONV (accepted − 1[any hit]; the *calibration* quantity), LENIENT (IoU < 0.5; unused in V4.1 numbers).
**Results.** Independent scenes, 2,940 frames per detector, primary operating point: YOLO 3,547 accepted, 2,285 hit boxes, 3 duplicate hits, 1 box with IoU 0.1–0.5, SPUR 1,261, CONV 1,265; RF-DETR 2,282 accepted, 1,906 hits, 0 duplicates, 3 partial, SPUR 373, CONV 376. SPUR/frame ratio 3.38 (3.4×), non-signage 15.6 (≈16×). At RF-DETR's original threshold CONV 8,981 vs SPUR 7,929 (13 %: 409 duplicate hits, 643 partial boxes). Development route: CONV 0.083 per frame for both detectors at fpb versus the nominal 0.05 (pilot: 119 frames, 5 boxes). **Numerical impact on the manuscript: none** (3.4× and ≈16× stand).
**Where in V4.2.** M §4.3 "Operating points" and "Failure labels and spurious boxes"; M Table 6 caption (`tab:fptransfer`); M §7.2 "Why H-S1 must be read narrowly"; M Limitations (items 2, 7).
**Change.** "False positive" is no longer used for the evaluated quantity; SPUR is defined once, with the duplicate/partial counts, the 1 % and 13 % agreement figures and a statement that a box on a real cross-street STOP sign counts as SPUR although a conventional evaluation would score it as a true positive. The budget is called "nominal", with its calibration definition and in-sample status. "Signage" is defined as any traffic-sign box projected from the CARLA level (type not recorded).
**Remaining.** Whether signage boxes are STOP signs is unresolved (an actor query needs a CARLA server). Adding CONV as a column of Table 6 was not done (data ready in `data/A1_*`).

### 2 (P0). The nominal 5 % alert budget
**Comment.** Trace calibration population, threshold rule, denominators, ties and measured false-alert rates among successes.
**Evidence (RE-DERIVED).** `m0.py normalise()` L439–456 and `evaluate_target()` L494–513 (sha `dcdc9d56…`); `collaborator_review/code/a2_alert_budget_reach.py` reproduces **all 27 monitor×target alert sets exactly** (`data/A2_budget_recompute_vs_frozen_alerts.csv`).
**Result.** Population: clear frames of the other four lateral variants of the same route (lane: GT-eligible frames at the target row; STOP: within the true-distance band); failures are not removed; `np.quantile(z, 0.95, method="higher")`, strict `>`; ties large for discrete scores (lane reach 4.6 % equal; STOP candidate count 55.6 % equal; RF-DETR track loss 100 % equal so it never alerts). False-alert rate = false alerts / non-failure frames over all distances and fogs. Realised clear-weather rate 0.0–10.3 % over all monitors (nominal 5 %), e.g. lane 25 m contrast 6.9 %, dark channel 5.1 %; per-fog false-alert rate of contrast/dark/spectral 5–7 % at fog 0 and 100 % from fog 15 (lane 25 m).
**Where.** M §4.4 "Calibration, alert budgets and score orientation"; M §6 "Image-only and novelty scores detect fog" (adds "from 15 to 90 (5–7 % at fog 0)" and the 0–10 % clear-weather statement); S §S5 "Alert budgets, orientation and calibration"; M §7.3 "Alert budgets transfer poorly" (independent-scene rates).
**Remaining.** None for numbers. The STOP budgets remain non-deployable (oracle distance band) and same-scene; this is stated, not fixed. Independent scenes (leave-one-town-out, no distance conditioning): clear rate 5.9–9.5 % lane, 7.6–18.6 % STOP (see item 8).

### 3 (P0). Score direction and calibration dependence
**Comment.** Verify every monitor's orientation and how it was selected; find test-dependent orientation or calibration.
**Evidence (READ from code, RE-DERIVED for alerts).** `m0.py` `PROTOCOL`/`MONITORS`/score construction L546–566; `docs/monitoring_m0_design.md` §3 (written 2026-11-17 22:08:09 UTC, before the freeze at 22:15:10 and the first output at 22:15:44). Every score is "higher = riskier" with a fixed sign; none is flipped per target or stratum; NIQE/BRISQUE are raw pyiqa scores (BRISQUE's 0.31/0.45 is genuinely below chance); `stop_n_accepted` is not inverted (AUROC 0.002 for misses).
**Test-dependent elements (all disclosed in code, previously not in the paper):** (1) STOP z-scores/thresholds conditioned on the true-distance band; (2) same-scene calibration; (3) best-of-13 post hoc "best independent monitor"; (4) the spurious-box distance oracle is oriented towards nearer frames; (5) lane normalisation on GT-eligible frames; (6) hand-set image region of the spurious-signage score.
**Where.** M §4.4 (orientation, true-distance band, same-scene, oracle sign); M §6; S §S5; M Limitations item 7.
**Remaining.** **UNRESOLVED:** why the spurious-box oracle sign is negative; it cannot be established from files and is disclosed as such. It favours the oracle only for "oracle beats monitor" comparisons.

### 4 (P0). Lane reach, missing-output baseline, wrong outputs, decision coupling
**Comment.** Locate the lane-reach formula; test a simple missing-output baseline and monitoring of incorrect predictions when outputs exist.
**Evidence (RE-DERIVED).** `m0.py lane_model_scores()` L308–336: `lane_reach(f) = max(k_min(1), k_min(2))`, `k_min(ℓ)` the first of 72 row anchors with a valid existence argmax (72 if none). Confusion of "lane_reach > 18" against the frozen 25 m failure label: TP/FP/FN/TN 191/0/0/1,734 (also 43/0/0/2,022 at 23 m [row 415], 43/0/0/2,162 at 21 m, 2/0/0/2,343 at 19 m). All development lane failures are missing outputs (0 wrong); the missing-output indicator has AUPRC = AUROC = 1.000, identical to lane reach. STOP: no-accepted-box rule covers 855/859 YOLO and 1,102/1,102 RF-DETR misses (AUROC 0.998/1.000 vs 1.000/1.000 for max confidence). Frame-level confidence for spurious frames given a box: AUROC 0.136 (YOLO), 0.220 (RF-DETR); **box-level** AUROC 0.902/0.899 — so "blind to confident wrong outputs" is unsupported.
**Where.** M §6 "Failures are absences of output" and "Confidence-type monitors are decision-coupled"; M Fig. 3 caption; M §4.4 (decision coupling, baseline); M §4.4 monitors paragraph (0 wrong outputs among 191/43/43/2); S §S5 "Monitoring conditional on an output"; abstract.
**Independent-scene follow-up (item 8).** Box-level confidence separates correct from spurious boxes (AUROC 0.84–0.85, confirmatory); confidence minus no-box baseline = +0.001 (RF-DETR), +0.027 (YOLO).
**Remaining.** Fig. 3 still draws the lane-reach diamond (re-plotting was not done); the caption now says it equals the missing-output indicator. Wrong-output *lane* monitoring by confidence is untested: UFLD existence probability, CLRNet and LaneATT confidences were not saved (needs re-inference, not run).

### 5 (P1). Tables, figures, abstract and conclusion against sources
**Evidence.** `collaborator_review/VERIFICATION_MATRIX.csv`; this package re-checked the confirmatory and monitoring numbers again (§ verification report). Table 5 (all 10 rows), the false-positive table, 18 AUROCs of Table 4, coverage (28) and sustained range (14) values, abstract and conclusion numbers: **RE-DERIVED/READ, match**.
**Corrections applied.** Holm "0.084" → **0.086** (22/1024 × 4 = 0.0859; re-derived); "image scores 0.26–0.28" → **0.26–0.40**; Table 4 "False alarms" per row over the two targets named in the caption (contrast 85–86, Fourier 83–84, Mahalanobis 85–86, NIQE 56–58 %); "at every fog level" → "from 15 to 90"; STOP render count (item 6).
**Where.** M §7.2; M §6; M Table 4; M Table 1.
**Remaining.** CARRIED (not re-derived): the `R_sign` block of Table 3, the lane-gate table, development Figs. 1–2, Figs. P1/P2/P4 (only quoted numbers checked), most supplementary tables. This is now stated in M Limitations item 8 and S §S7.

### 6 (P1). Acquisition and evaluation counts
**Result (RE-DERIVED, arithmetic and file counts).** Lane 12,600 = 28 routes × 450 PNG: 21 retained confirmatory routes 9,450 (7,350 session A + 2,100 B), 1 excluded by L-G3 450, 4 descriptive 1,800, 2 calibration 900. STOP: **5,568 is the number of files**, not renders: 4,320 RGB (16 × 30 × 9: 3,360 A + 960 B) + 960 segmentation + 144 `frames_rendered.csv` + 144 `DONE`; detector evaluation 14 × 30 × 7 = 2,940 frames per detector; 420 session-A frames of the two SG2-excluded encounters unevaluated; 960 session-B frames serve SG2 only.
**Where.** M Table 1 (design); S §S2 "Render and evaluation counts".
**Remaining.** The purpose of the 960 segmentation frames is inferred from file names, not traced.

### 7 (P1). Dated protocols, amendments, exclusions, families, p-values
**Evidence (READ from file times/hashes, RE-DERIVED for tests).** Timeline in `COLLABORATOR_REVIEW_AUDIT.md` P1-7. Families: lane H-L1 3 tests, H-L2 2 tests; STOP 4 tests at fpb; all Holm values re-derived here from raw p or per-encounter values (`verification/VERIFICATION_RESULTS.csv` S1a–S1e, L1a–L1b).
**Corrections.** (a) "frozen before the outputs they govern existed" is false for the lane analysis plan: CLRNet/LaneATT pass 1 written 17:25, plan frozen 17:32:41, UFLD pass 1 17:34:05, plan states no inference file opened. V4.2 says protocols, STOP plan and acquisition amendments were frozen before outputs existed and the lane plan "before any output was read". (b) Table S2 "Blind" → "Unread" with the A-D explanation. (c) "pre-registered" → "pre-specified (frozen and hashed … not registered externally)" everywhere. (d) Table 5 footnote: secondary tests are Holm-adjusted within the four secondary tests.
**Where.** M §4.5, evidence-class paragraph, Table 5 footnote; S Table S2, §S2.
**Remaining.** Freezes are internal hashes in a private repository, not externally time-stamped. Screening-stage counts in S §S2 (8 scientific exclusions, 1 technical) were not re-derived.

### 8 (P1). Independent-scene monitoring
**Action.** Feasibility assessed (`collaborator_review/INDEPENDENT_SCENE_MONITORING_FEASIBILITY.md`), protocol IMON-1 frozen 2026-11-26 16:43:33 UTC before any score or label join (sha `1e471710…`; 10,290 PNG hashes), run on CPU in 170 s, one technical amendment A1. Results in `independent_monitoring/SUMMARY.md` and `analysis/*.csv`.
**Results (21 routes, 14 encounters).** M-H2 (confirmatory) **supported**: per-encounter box-level AUROC RF-DETR 0.852 (11/11 > 0.5), YOLO 0.841 (12/12), both Holm 0.0005 — *RE-DERIVED here from the per-encounter table*. M-H1: Δ = +0.001 [0.000, 0.002] RF-DETR (criterion met), +0.027 [0.005, 0.060] YOLO (not met) — RE-DERIVED means. M-H3 replicated: image monitors are below the better distance-oracle orientation within fog by 0.26–0.64, all CIs < 0 (READ). M-H4: lane 5.9–9.5 % met; STOP contrast 7.6 % met, dark 11.4 % and spectral 18.6 % not met (RE-DERIVED from counts). Missing/wrong counts reported separately; wrong lane outputs exist in volume for CLRNet (1,265) and LaneATT (535).
**Where.** M §4.7, §7.3, Table 7; abstract; §8 monitoring paragraph and Table 8 rows; conclusion; S §S8 (Tables S20–S23, Figs. S9–S11).
**Discrepancy resolved.** `SUMMARY.md` prints the YOLO M-H2 mean as 0.842; the CSV and my recomputation give 0.8415 → **0.841** is used.
**Remaining.** UFLD existence probability, CLRNet/LaneATT confidence, STOP energy and Mahalanobis, NIQE/BRISQUE, track-loss/unsupported-box/width-instability need re-inference or different pose spacing and were not run (stage 2 needs a GPU and separate approval).

### 9 (P1). YOLO–RF-DETR conclusions and operating points
**Evidence.** `section8_followup/stop/stop_fp_matched_*`; audit P1-9. H-S1 is stated at two named operating points (original: +0.008, 6/6/2, Holm 1.0). Matching is exploratory and in-sample throughout.
**Correction (C18).** The earlier statement that alternative false-positive definitions "give the same budget-dependent pattern" is replaced: with SPUR the crossover lies between budgets 0.1 and 0.2; with non-signage boxes the mean difference is −0.042, −0.038 at 0.01, 0.02 and +0.069, +0.071, +0.066, +0.064, +0.055 at 0.05–0.5 (fixed-threshold CIs exclude zero from 0.05, e.g. [0.0004, 0.142]; unadjusted; in-sample) — crossover between 0.02 and 0.05. These are brackets of the budget grid, not fitted values.
**Where.** M §7.2 "Why H-S1 must be read narrowly"; S §S3; M Discussion "Detector comparisons".
**Remaining.** Recalibrated bootstrap CIs for the non-signage definition were not computed (CPU, minutes; needs approval).

### 10 (P2). Terminology, generalisation, repetition
**Changes.** "Untrained" replaced in four places by "not trained on failure labels / label-free" with the pretrained/fitted-statistic distinction (M §1 contribution ii, §2 ×2, §4.4). Generalising sentences scoped to "these CARLA scenes" (Discussion headings, conclusion, claims table). Abstract "only because they re-read the decision" → "for missed detections … add nothing beyond the accept/reject decision they re-read". "Monitors not evaluated on independent scenes" — nine repetitions — removed because the statement is no longer true; the limitation now appears once, accurately scoped.
**Remaining.** The operating-point caveat (8×) and "~35 scores × 8 targets" (4×) repetitions and the Table 3 restatement paragraph (C22–C24) were **not** condensed; the page budget allowed it and condensing risks losing qualifiers. Listed as optional polish.

## 3. Items that need a decision from you
1. The eleventh comment (§0).
2. Whether to re-plot Fig. 3 without the lane-reach diamond (CPU plotting only).
3. Whether to run the monitoring stage 2 (GPU re-inference) and the non-signage recalibrated CIs.
4. Compiling the PDFs (see `FINAL_VERIFICATION_REPORT.md` §4: the compile step could not be completed in this session).
