# Collaborator-review verification audit of manuscript V4.1

Written 2026-11-26 (UTC). Scope: the ten review items (P0-1…P0-4, P1-5…P1-9, P2-10).
Read-only. No rendering, inference, retraining, GPU job, manuscript edit, commit or push. No frozen file was modified.

## 0. How to read this report

Each item has the same fields: priority, status, existing claim, sources (file, code location, configuration, hash), verified
definition or result, proposed correction, numerical impact, remaining action.

Status values:
- **VERIFIED**: re-derived in this audit from frozen files and the claim stands.
- **CORRECTION REQUIRED**: a wording, definition, count or interpretation in V4.1 is wrong or unsupported. Numbers are marked separately.
- **UNRESOLVED**: cannot be settled from existing files, or needs approval.

Numerical impact values: NONE / CHANGED / NOT YET VERIFIED.

Manuscript line numbers refer to `manuscript_v4.1/main.tex` (sha256 `1afb5947…`) and `supp.tex` (sha256 `15c170b9…`).
All V4.1 files were re-hashed against `SHA256SUMS.txt`: 0 mismatches, none modified.

All analysis code is in `code/` (3 scripts, ~10 s CPU in total, no GPU); outputs are in `data/`; logs in `logs/`; every input hash is in
`FROZEN_INPUTS_SHA256.txt` (55 files). Server paths are relative to `~/Do_with_collected_data/scdf/`.

### Summary

| ID | Pri | Status | Numbers change? |
|---|---|---|---|
| 1 STOP matching, duplicates, IoU 0.1–0.5, ego-irrelevant signs | P0 | CORRECTION REQUIRED (definitions and naming) | NONE |
| 2 Nominal 5 % alert budget | P0 | CORRECTION REQUIRED (undisclosed rules, ties, denominators) | NONE |
| 3 Score direction and calibration | P0 | CORRECTION REQUIRED (disclosure) + 1 UNRESOLVED | NONE |
| 4 Lane reach, missing-output baseline, wrong outputs | P0 | CORRECTION REQUIRED (interpretation) | CHANGED (new evidence; no printed number changes) |
| 5 Tables, figures, abstract, conclusion | P1 | CORRECTION REQUIRED (4 small items + the 6 count) | CHANGED (1 number, 2 ranges) |
| 6 Render and evaluation counts | P1 | CORRECTION REQUIRED (5,568) | CHANGED (one count) |
| 7 Protocols, amendments, families, p-values | P1 | CORRECTION REQUIRED (timing claim, "blind", "pre-registered") | NONE |
| 8 Independent-scene monitoring feasibility | P1 | UNRESOLVED (needs approval); proposal in `INDEPENDENT_SCENE_MONITORING_FEASIBILITY.md` | NOT YET VERIFIED |
| 9 YOLO–RF-DETR operating-point conclusions | P1 | VERIFIED + 1 wording correction | NONE |
| 10 Terminology ("untrained", generalisation, repetition) | P2 | CORRECTION REQUIRED | NONE |

The headline confirmatory results (Table 3: H-L1, H-L2, H-S1–H-S3) all re-derive exactly. Nothing found changes a hypothesis decision.
What changes is how several monitoring statements and definitions must be worded.

---

## P0-1. STOP matching, IoU 0.1–0.5, duplicates, unmatched boxes, ego-irrelevant signs

**Status:** CORRECTION REQUIRED (definitions and naming). **Numerical impact:** NONE.

**Existing claim** (main.tex L305–323, L312–316, Table `tab:fptransfer` L727–743, L745–756): a detection is correct if IoU ≥ 0.5 with the ego-sign
box; "a common budget of 0.05 false-positive boxes per frame"; "a *spurious* box is an accepted box with IoU < 0.1 to the ego sign's box";
"FPB: spurious boxes per frame"; signage = overlaps a "real sign that does not govern the ego lane".

**Sources:**
- Independent scenes: `continuation/m1v2_1_stop_acq/analyze_stop_v21a.py` `labels()` L80–97 (sha `a314e75e…`, matches the frozen plan);
  `iou()` L61–65. Boxes: `results_continuation/m1v2_1_stop_acq/inference/stop_{yolo,rfdetr}_pass1.csv`; GT `frozen/acq_frames.csv`
  (sha `e0941573…`); other signs `frozen/acq_other_signs.csv`.
- Development route: `continuation/monitoring/m0.py` `stop_labels()` L223–252 (sha `dcdc9d56…`).
- Calibration of the operating points: `continuation/stop_eval/calibrate.py` `sweep_counts()` L25–48, `select_operating_points()` L54–75
  (fp = accepted − 1[any hit], "one-to-one"; lowest threshold with fp/frame ≤ budget); frozen values `results_continuation/stop_reeval/server_v2/thresholds_frozen.json`.
- The original (pre-v2) calibration `calibrate_deep_stop_v2.py` `evaluate_threshold()` L64–200 used a *third* definition (boxes with IoU < 0.5).
- This audit: `code/a1_stop_fp_definitions.py` → `data/A1_*.csv|json`.

**Verified definitions.** Per frame and operating point, accepted boxes = confidence ≥ threshold (the label code applies no extra NMS and no
one-to-one assignment). Four definitions appear in the code base:

| Name | Definition | Where used |
|---|---|---|
| **Miss** | no accepted box with IoU ≥ 0.5 to the ego GT box | H-S1, H-S2, all miss rates |
| **SPUR** ("spurious box") | accepted box with IoU < 0.1 to the *ego* GT box | H-S3, Table `tab:fptransfer`, Section 8 matching |
| **CONV** (conventional-style FP, one-to-one) | accepted − 1[any hit]; counts duplicates, IoU 0.1–0.5 boxes and boxes on other signs | **the 0.05 budget calibration** (`calibrate.py`) |
| LENIENT | accepted boxes with IoU < 0.5 | original calibration script; not used for any V4.1 number |

Consequences:
- Duplicates (two boxes with IoU ≥ 0.5) are *not* counted by SPUR. Boxes with IoU 0.1–0.5 are *neither* hits *nor* SPUR.
- The budget (0.05 per frame) was calibrated on CONV, but "FPB" in the manuscript (L321, Table `tab:fptransfer`) is SPUR. The same acronym thus names two quantities.
- "Signage" is **not** "real STOP sign". `acq_other_signs.csv` is built from `get_level_bbs(CityObjectLabel.TrafficSigns)` (every traffic-sign
  box within 80 m of the ego sign except the ego sign; `continuation/m1v2_r2/carla_r2.py` `gt_rows()` L95–128; hash in `FROZEN_INPUTS_SHA256.txt`) and has no sign-type column. A box on a yield or speed sign is therefore "signage" but would be a conventional false positive for a STOP class.
  Whether signage boxes are STOP-sign boxes cannot be settled from the saved files (UNRESOLVED).

**Measured decomposition** (independent scenes, session A, 14 SG2-kept encounters, 2,940 frames per detector; `data/A1_independent_fp_definitions_summary.csv`).
SPUR reproduces the frozen `stop_labels_v21a.csv.gz` exactly (11,760 rows, 0 mismatches).

| Detector, op (threshold) | Accepted | Hit boxes | Extra hits (duplicates) | IoU 0.1–0.5 | SPUR | SPUR on a projected sign | CONV | SPUR/frame | CONV/frame | SPUR not on sign /frame |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLO fpb (0.034) | 3,547 | 2,285 | 3 | 1 | 1,261 | 746 | 1,265 | 0.429 | 0.430 | 0.175 |
| RF-DETR fpb (0.292) | 2,282 | 1,906 | 0 | 3 | 373 | 340 | 376 | 0.127 | 0.128 | 0.011 |
| YOLO original (0.041) | 3,415 | 2,263 | 2 | 1 | 1,151 | 710 | 1,154 | 0.391 | 0.393 | 0.150 |
| RF-DETR original (0.043) | 11,552 | 2,980 | 409 | 643 | 7,929 | 3,167 | 8,981 | 2.697 | 3.055 | 1.620 |

- At the **primary** operating point the three definitions agree to within 1 % (CONV 1,265 vs SPUR 1,261 for YOLO; 376 vs 373 for RF-DETR).
  The YOLO/RF-DETR ratio is 3.38 (SPUR) and 3.36 (CONV); with sign-overlapping boxes removed it is 15.6 (SPUR) / 14.8 (CONV minus sign overlaps). **"3.4 times" and "≈16 times" stand.**
- At RF-DETR's **original** threshold the definitions differ by 13 % (8,981 vs 7,929) because of 409 duplicate hits and 643 IoU 0.1–0.5 boxes. That row of Table `tab:fptransfer` is a SPUR count, not a conventional FP count.
- Share of SPUR on a projected sign: RF-DETR fpb 91 % (340/373), YOLO fpb 59 % (746/1,261).
- Development route (4,158 eligible frames, 35 recordings; `data/A1_dev_route_fp_definitions_summary.csv`): CONV/frame at fpb = 0.083 (YOLO) and 0.083 (RF-DETR); at the original thresholds 0.075 and 2.06.
  The pilot calibration (one clear variant, 119 frames, 5 CONV boxes = 0.042/frame for both detectors; `thresholds_frozen.json`) is therefore an in-sample estimate: the budget is "0.05 on a 119-frame pilot", not a transferable rate (0.083 on the other development recordings, 0.43/0.13 on the independent scenes).

**Spurious-box metric vs conventional detection FP.** SPUR is an ego-relevance metric: it asks "box away from the ego sign". A conventional detection evaluation would
(i) match one box per GT object, (ii) count duplicates as FP, (iii) score every STOP sign in the scene (ego and cross-street) as a GT object. Under (iii) boxes on real cross-street STOP signs would be true positives, so the conventional FP rate lies **between** the "SPUR not on sign" column and the CONV column (0.175–0.430 for YOLO; 0.011–0.128 for RF-DETR at fpb), and which end is right depends on the unresolved sign types.

**Proposed correction.**
1. Replace "false-positive boxes per frame" at L312 by "spurious boxes per frame" or state the calibration definition explicitly: "calibrated on accepted boxes minus one-to-one matches (duplicates and IoU 0.1–0.5 boxes count)".
2. Rename the evaluated quantity once: **"spurious boxes (SPUR): accepted boxes with IoU < 0.1 to the ego sign"**; never abbreviate it "false positives". Keep "FPB" only if defined as SPUR and flagged as different from the calibration definition.
3. Add one sentence: duplicates and IoU 0.1–0.5 boxes are not SPUR; at the primary operating point they number 3 and 1 (YOLO) and 0 and 3 (RF-DETR) over 2,940 frames, so the definitions agree to within 1 %; at RF-DETR's original threshold they differ by 13 %.
4. Qualify "signage" as "any traffic-sign box projected from the CARLA level (type not recorded)".
5. Table `tab:fptransfer` caption: add "SPUR counts; one-to-one FP counts differ by <1 % at fpb and by 13 % for RF-DETR original".

**Remaining action:** decide whether to add CONV to Table `tab:fptransfer` (data ready in `data/A1_*`); optionally resolve sign types by a CARLA actor query (needs rendering server; not done).

---

## P0-2. Nominal 5 % alert budget

**Status:** CORRECTION REQUIRED (undisclosed rules). **Numerical impact:** NONE (every reported number reproduces).

**Existing claim** (L368–372, Table 4 caption L531–534, L570–574): "alert threshold at budget α is the clear-weather (1−α) quantile … realised false-alert rates on non-failure frames at α = 0.05".

**Sources:** `continuation/monitoring/m0.py` `normalise()` L439–456 and the alert block of `evaluate_target()` L494–513 (sha `dcdc9d56…`, equal to the sha in `results_continuation/monitoring/m0/protocol_frozen.json`, frozen 2026-11-17 22:15:10 UTC); outputs `results_continuation/monitoring/m0/run_1/alerts.csv` (sha `05a01c38…`). Re-implemented in `code/a2_alert_budget_reach.py`: **all 27 monitor×target pairs reproduce the frozen alerts.csv exactly** (alerts and false alerts). Detail: `data/A2_budget_calibration_detail_per_heldout_trial.csv`, `data/A2_budget_summary.csv`.

**Verified definition.**
- *Calibration population:* the **clear** (fog 0) frames of the **other four lateral variants** of the *same* route (leave-one-variant-out). Lane: the GT-eligible frames at the target row (4 × 55 = 220 frames per fold). STOP: within the **true-distance band** of the target frame (bands 10–15, 15–25, 25–40, 40–55 m; mean 87 frames per band and fold).
- *Failures are not removed:* the calibration population includes clear frames that are failures (STOP: e.g. 572 RF-DETR and 336 YOLO miss frames summed over folds; lane 25 m: 0). The 5 % refers to **all** clear frames, not to successes.
- *Scores* are z-normalised with the mean and SD of the same population (SD floor 1e-12); this is monotone, so it does not change the ranking.
- *Threshold rule:* `np.quantile(z_cal, 0.95, method="higher")`; alert if score **strictly greater** than the threshold.
- *Ties:* for continuous scores ≈ 4.6 % of calibration frames exceed the threshold and 0.5–1.3 % equal it. For discrete scores the tie mass is large, so the realised rate departs from 5 %: `lane_reach` has 17 distinct values (0.7 % above, 4.6 % equal); `stop_n_accepted` 55.6 % equal (RF-DETR), `stop_track_loss` for RF-DETR 100 % equal (threshold at the maximum, so it can never alert: 0.0 % clear alerts; YOLO 76 % equal, 1.6 %).
- *Denominators:* "false-alert rate" = false alerts / **non-failure frames** (n − n_fail) summed over held-out variants, **all distances and all fog levels** (clear included, unless a per-fog table is given). "Alert rate" = alerts / all frames.

**Measured** (dev route, α = 0.05; `data/A2_budget_summary.csv`, `data/A2_frozen_alerts_alpha005_by_fog.csv`):

| Target, monitor | Clear alert rate (nominal 5 %) | False-alert rate, clear frames | False-alert rate, all fogs | Recall, all fogs |
|---|---|---|---|---|
| lane 25 m, RMS contrast | 6.9 % | 6.9 % | 85.2 % | 100 % |
| lane 25 m, dark channel | 5.1 % | 5.1 % | 84.9 % | 100 % |
| lane 25 m, pooled spectral distance | 4.7 % | 4.7 % | 84.9 % | 100 % |
| lane 25 m, brightness |z| | 4.7 % | 4.7 % | 62.8 % | 89.5 % |
| lane 25 m, UFLD existence prob. | 4.7 % | 4.7 % | 27.8 % | 100 % |
| lane 25 m, lane reach | 4.4 % | 4.4 % | 20.9 % | 100 % |
| lane 25 m, width instability | 5.1 % | 5.1 % | 7.4 % | 12.0 % |
| STOP miss RF-DETR, max. confidence | 5.1 % | 3.1 % | 4.2 % | 9.3 % |
| STOP miss YOLO, max. confidence | 5.5 % | 4.8 % | 11.2 % | 37.5 % |
| STOP miss RF-DETR, RMS contrast | 6.2 % | 6.2 % | 85.9 % | 87.8 % |
| STOP miss RF-DETR, n accepted boxes | 9.9 % | 14.7 % | 17.8 % | 0.0 % |

Over every monitor and target in the frozen `alerts.csv` the clear-weather alert rate lies between 0.0 % and 10.3 % (`data/A2_frozen_alerts_alpha005_by_fog.csv`, `logs/a2.log`), not at 5 %.
The per-fog false-alert rate for contrast, dark channel and pooled spectrum is 5–7 % at fog 0 and **100 % at fog 15…90** (lane 25 m; STOP 93–100 % at fog 15).

**Proposed correction.** Replace L368–372 by a full specification: "Scores are z-normalised on the clear frames of the other four variants (leave-one-variant-out; lane: GT-eligible frames at the target row; STOP: within the true-distance band of the target frame, so the calibration uses the oracle distance). The alert threshold is the (1−α) quantile ('higher' interpolation) of those scores; a frame alerts if its score is strictly larger. Failure frames among the clear calibration frames are not removed, so α is a budget on *all* clear frames. For discrete scores ties make the realised clear rate differ from α (0–10 % over the evaluated monitors). False-alert rate = alerts among non-failure frames over all distances and fog levels."
L570–572 "at every fog level" → "at every fog level from 15 to 90 (5–7 % at fog 0)".

**Remaining action:** none for numbers. Decide whether to report clear-weather alert rates in Table 4 (data ready).

---

## P0-3. Monitor score direction and calibration (test dependence)

**Status:** CORRECTION REQUIRED (disclosure); one item UNRESOLVED. **Numerical impact:** NONE.

**Existing claim:** "All monitors are untrained" (L346); AUROC below 0.5 reported as "below chance" (L559–561); "post hoc best of 13" (L567).

**Sources:** `continuation/monitoring/m0.py` `PROTOCOL` L36–67, `MONITORS` L70–98, score construction L546–566 and `lane_model_scores()` L308–336; `continuation/monitoring_ext/m0_ext_eval.py` L55–71; `continuation/stop_monitoring/stop_eval_ext.py` L100–111; `docs/monitoring_m0_design.md` §3 ("higher = riskier; calibrated on clear trials only", written 2026-11-17 22:08:09 UTC, before the protocol freeze at 22:15:10 and the first results at 22:15:44).

**Verified.** Every score is oriented in code as "higher = riskier" with a fixed sign (no per-target or per-stratum flipping, no orientation chosen from test outcomes), frozen with `m0.py` (sha `dcdc9d56…`, checked by `stage_run`) 34 s before the first output. Specific signs:

| Score | Definition | Direction |
|---|---|---|
| `img_contrast_*` | −std of grey image | low contrast = risk |
| `img_darkchannel_*` | mean 15×15 min-filter dark channel | high = risk |
| `img_gradient_full`, `img_saturation_full`, `img_hfratio_full`, `img_specslope_full` | negated | low detail/saturation = risk |
| `img_lapvar_full` | −log var(Laplacian) | |
| `img_specdist_pooled_full`, `four_*_pooled` | L1 distance of radial log-power profile to the mean clear profile of the other four variants | far from clear = risk |
| `img_brightness_absz_full` | abs z of mean brightness (clear mean/SD, other variants) | |
| `iqa_niqe`, `iqa_brisque` | raw pyiqa score, **not flipped** | higher = worse quality, so BRISQUE's AUROC 0.31/0.45 is a genuine below-chance result, not a sign error that was repaired |
| `lane_pexist_far` | 1 − mean p_exist over anchors 17–24 | |
| `lane_margin_far` | −mean margin | |
| `lane_reach` | see P0-4 | high = failure |
| `lane_width_instability` | relative change of width vs median of the previous 4 frames; 1.0 if no output | |
| `stop_maxconf_neg` | 1 − max raw confidence (0 if no box) | |
| `stop_confgap_neg` | −(c1 − c2) | |
| `stop_n_accepted` | number of accepted boxes, **not inverted** | more boxes = "risk": AUROC 0.002 for misses (not flipped), 0.99–1.00 for spurious boxes |
| `stop_energy_top` | −logsumexp(class logits) of the top-scoring query | |
| `stop_maha` | Mahalanobis distance of GAP backbone features, Ledoit–Wolf, clear frames of the other four variants | |
| `distance_oracle` | + true distance for lane and STOP miss; **− true distance for STOP spurious** | see below |

**Test-dependent elements found (all disclosed in code, not in the paper):**
1. **STOP calibration is conditioned on the true distance band** (`normalise(..., ["band"])`, `evaluate_target()` L465, L503). Z-scores and alert thresholds use the oracle distance, so the STOP alert budgets are not deployable as stated.
2. **Same-scene calibration:** the clear frames of the other four lateral variants of the *same* road, sign and poses (shifted ±0.75 m). Held-out variants are therefore calibrated on near-identical views; the budgets are in-scene, optimistic by construction.
3. **Post-hoc selection:** "best independent monitor" per stratum is the maximum of 13 scores (disclosed at L567; the monitors added in `m0_ext` are `primary=False`).
4. **`distance_oracle` sign for STOP spurious is negative.** It is documented in `PROTOCOL["baselines"]` but not justified; whether it was chosen with knowledge of the spurious-box distance distribution cannot be established from files (UNRESOLVED). The effect favours the oracle, i.e. it is conservative for "monitor beats oracle" claims but not for "oracle beats monitor".
5. Lane normalisation uses GT-eligible frames at the evaluated row (GT-dependent frame set, a few frames).
6. `stop_spursig_*` uses a hand-set image region (x_c < 300, y_c 300–385, sample ≥ 118) validated visually on the development route; it is dev-only.

**Proposed correction.** Add to Methods (L368–376): "Every score is oriented so that higher means riskier; the orientation was fixed in code before any output was computed and never flipped (scores below chance are reported as such). STOP scores are normalised within true-distance bands, which requires the oracle distance." State at L567 that the distance oracle for spurious boxes is oriented towards nearer frames.

**Remaining action:** UNRESOLVED item 4 (ask the authors why the sign was −). Item 1 must be dropped in any independent-scene protocol (see feasibility document).

---

## P0-4. Lane-reach formula, missing-output baseline, wrong-output monitoring, decision coupling

**Status:** CORRECTION REQUIRED (interpretation). **Numerical impact:** CHANGED in the sense of new evidence; no printed number changes.

**Existing claim** (L553–556, Fig. 3 caption L579–583): "the best decision-coupled lane score (lane reach, computed from the reported lane output) reaches AUPRC 1.00 in every supported lane stratum"; "confidence-type monitors … are blind to confident wrong outputs" (L822–824); STOP spurious boxes "look like a success to its own detector" (L559–561).

**Sources:** formula `continuation/monitoring/m0.py` `lane_model_scores()` L308–336 (sha `dcdc9d56…`); anchors `results_continuation/lane_eval/l1/inference/pass_1/anchors_all_lanes.csv.gz` (sha `cfe8ec4a…`); decode `continuation/lane_eval/run_ufld_l1.py` `decode_lane()` L169–190 and `x_at_y()` L193–204; analysis `code/a2_alert_budget_reach.py`, `code/a3_counts_feasibility.py`, `data/A2_lane_missing_vs_wrong_and_baseline.csv`, `data/A2_stop_no_box_baseline.csv`, `data/A3_dev_stop_conditional_on_output.csv`, `data/A3_meta.json`.

**Exact formula.** For frame *f*, lanes ℓ ∈ {1, 2} and the 72 UFLD row anchors (anchor k at image row y_k = row_anchor_k·720; k = 0 → y = 302.4 px, the farthest; k = 71 → 720 px):
`k_min(ℓ) = min{k : argmax(exist_row)[k, ℓ] = 1}` (72 if none); **`lane_reach(f) = max(k_min(1), k_min(2))`**.
Larger value = the worse lane starts nearer the camera = failure score. The row anchors and the `valid` flag are the same ones used to decode the reported lane (`valid` = existence argmax; availability needs more than half of the anchors valid and the target row inside [min y, max y] of the valid points).

**Decision coupling, quantified.** Availability at target row y (the failure label on the development route) is: the lane has a valid anchor at or above y. Hence "no valid anchor at or above row 410 (k ≤ 18)" ⇔ lane_reach > 18. Confusion of this rule against the frozen failure label (`data/A3_meta.json`):

| Label | Row y (m) | Anchor limit | TP | FP | FN | TN |
|---|---|---|---|---|---|---|
| lane_fail_25 | 410 (25 m) | k ≤ 18 | 191 | 0 | 0 | 1,734 |
| lane_fail_23 | 415 | k ≤ 19 | 43 | 0 | 0 | 2,022 |
| lane_fail_21 | 420 | k ≤ 19 | 43 | 0 | 0 | 2,162 |
| lane_fail_19 | 426 | k ≤ 21 | 2 | 0 | 0 | 2,343 |

**All development-route lane failures are missing outputs (0 wrong-geometry failures at any of the four rows; `fail == missing` exactly in every fog stratum).** Therefore:
- The simple missing-output baseline (score = 1 if no lane is reported at the row) gets **AUPRC = AUROC = 1.000** pooled and in every fog stratum with failures, identical to lane_reach (`data/A2_lane_missing_vs_wrong_and_baseline.csv`).
  The "AUPRC 1.00" of lane reach is a re-statement of the label, not a monitor result, and should say so.
- UFLD's existence probability (AUPRC 0.943 pooled at 25 m, 0.99 AUROC) is partly coupled (the same p_exist > 0.5 defines `valid`) and adds nothing beyond the baseline.
- Monitoring of *incorrect* lane outputs when outputs exist **cannot be evaluated on the development route**: output-present frames are 1,734 (25 m) and all are correct (0 positives).

**STOP (development route).**
- Missing-output baseline = "no accepted box". YOLO: 855 of 859 misses have no accepted box (4 have one; all in 40–55 m); RF-DETR: 1,102 of 1,102. The baseline gets AUROC 0.998/1.000 pooled and 1.000 in the 25–40 m band; max. confidence gets 1.000/1.000.
  Max. confidence is therefore indistinguishable from the trivial decision re-read on misses (`data/A2_stop_no_box_baseline.csv`).
- Wrong outputs when outputs exist: frames with an accepted box: YOLO 2,190 (211 spurious frames), RF-DETR 1,943 (266). **Frame-level** max. confidence has AUROC 0.136 (YOLO) and 0.220 (RF-DETR) for these (`data/A3_dev_stop_conditional_on_output.csv`), consistent with the manuscript's below-chance values.
  **Box-level** (accepted boxes at fpb with IoU ≥ 0.5 vs IoU < 0.1; YOLO 2,676 boxes, 341 spurious; RF-DETR 2,428, 347): confidence ranks correct above spurious boxes with **AUROC 0.902 (YOLO) and 0.899 (RF-DETR)**.
  The frame-level inversion therefore arises because spurious frames also contain a confidently detected ego sign (they occur 10–16 m from the sign), not because confident wrong boxes look right. The claim "blind to confident wrong outputs" (L822–824) and "a confidently accepted wrong box looks like a success to its own detector" (L559–561) are **not supported as written**. Caveats: boxes within a frame are not independent; most spurious development-route boxes are on real other signs (manuscript L485–486), which are weaker evidence of "wrongness" than hallucinations; development route only; not a calibration claim.

**Independent scenes (counts only; no monitor outcomes computed).** Failed in-band far cells at 21–30 m, session A, 21 routes, 1,844 cells per model and fog (`data/A3_indep_lane_inband_failure_types_by_model_fog.csv`):

| Model | Fog 0 missing / wrong | Fog 30 | Fog 90 |
|---|---|---|---|
| UFLD-v2 | 496 / 64 | 1,331 / 3 | 1,240 / 0 |
| CLRNet | 96 / 205 | 111 / 196 | 0 / 185 |
| LaneATT | 852 / 30 | 761 / 52 | 1,019 / 94 |

Wrong-output failures exist in volume for CLRNet (132–216 per fog) and LaneATT (30–107), so wrong-output monitoring is *testable* on the independent lane scenes in principle, but **no confidence score of CLRNet/LaneATT and no p_exist of UFLD was saved** (inference CSV columns: `model, unit, fog, session, pose, target_m, row_y, left_x, right_x, n_lanes`). STOP 25–40 m misses (826 frames per detector×op): RF-DETR fpb 184 (182 no box, 2 box present), original 36 (31/5); YOLO fpb 28 (28/0), original 32 (32/0).

**Proposed correction.**
- L553–556: "UFLD's existence probability reaches AUPRC 0.91–0.99 for lane failures. Lane reach reaches AUPRC 1.00 because it is a deterministic function of the same output that defines the failure label (lane reach > 18 ⇔ no lane at 25 m: 191/191, 0 false positives); every development-route lane failure is a missing output, so a plain missing-output indicator scores identically."
- Replace "lane reach" in Fig. 3 and Table S13 by "missing-output indicator (≡ lane reach)" or drop the diamond.
- L559–561 and L822–824: replace "blind to confident wrong outputs" by "frame-level maximum confidence cannot flag a spurious box that coexists with a confident correct detection (AUROC 0.14–0.22 among frames that have an accepted box); box-level confidence does separate correct from spurious accepted boxes (AUROC 0.90, development route)".
- Add the conditional-on-output result to the monitoring section or supplement, and state that wrong-output monitoring of lanes needs independent-scene data (see feasibility document).

**Remaining action:** wording change; optional supplementary table from `data/A2_*`, `data/A3_*`.

---

## P1-5. Tables, figures, abstract, conclusion against sources

**Status:** CORRECTION REQUIRED (four small items, plus the count in P1-6); all else VERIFIED or CARRIED. **Numerical impact:** CHANGED (one number, two ranges; one count in P1-6). Matrix: `VERIFICATION_MATRIX.csv`.

**Re-derived in this audit from frozen files (all match unless listed below):**
- Table 3 `tab:conf` all 10 rows: lane from `m1v2_1a_lane_eval/analysis/lane_results.json` (sha `ad1a82f4…`; effects, CIs, +/0/−, Holm); STOP from `m1v2_1_stop_acq/analysis/stop_results.json` (sha `83b328c1…`). Leave-one-town-out range 0.30–0.39 ✓, town CIs ✓, exact sign-test p and Holm recomputed ✓.
- Table `tab:fptransfer` (all 12 values) ✓ from raw boxes (P0-1).
- Table 4 `tab:monitor`: 18 AUROC values ✓ from `stop_monitoring/eval_run_4/metrics.csv` (band 25–40 m; Fourier = `four_O_pooled`); BRISQUE 3–5 %, max. confidence/energy 4–20 % ✓ (NIQE and the 83–87 % ranges: see correction 3 below); "miss 63–98 % of failures" ✓ (recall 0.375 → 62.5 %; spurious recall 0.019 → 98 %).
- Table `tab:stop` coverage (28 values) ✓ and sustained range (14 values; column `D_sus_cont_w2_q0.8_m_mean`) ✓ from `stop_reeval/server_v2/summary_by_operating_point.csv`.
- Table `tab:design` lane count 12,600 ✓; STOP 5,568 ✗ (P1-6).
- Fig. 3: the 11 strata values in `m0/report/figures/finest_strata_auprc.csv` (the data behind the V4.1 re-plot; the PDF itself was not re-rendered here) ✓; text "0.10–0.14 vs 0.153" ✓ (0.103–0.135), "0.953 vs 0.976" ✓, "+0.08 to +0.20" ✓.
- Text: 855/859 and 1,102 ✓; 191/43 ✓; risk–coverage 0.115 / 0.106 / 0.41 ✓ (0.408).
- Abstract and conclusion: every number ✓ (+0.35, 0.003, 6.4e-4, 0.047, 3.4×); see terminology items for wording.

**Corrections found:**
1. **L714 "Holm p would be 0.084"** → exact value **0.0859** (n = 10, 9 positive: two-sided p = 22/1024 = 0.02148; × 4 = 0.0859). 0.084 comes from rounding p to 0.021 before multiplying. Conclusion unchanged (not significant).
2. **L596–597 "image scores 0.26–0.28"** (AURC, lane 25 m, fog 90) → the four primary image monitors give 0.262 (pooled spectrum), 0.284 (contrast), 0.399 (dark channel), 0.399 (brightness): write **0.26–0.40**.
3. **Table 4, "False alarms" column:** over the two targets named in the caption (miss, spurious; four detector×target cells) the ranges are contrast 85–86 % (0.848–0.859), Fourier (pooled) 83–84 % (0.826–0.843), Mahalanobis 85–86 % (0.849–0.864), NIQE 56–58 %. The printed 83–87 % (three rows) and NIQE 56–59 % only hold if the background and signage sub-targets (`stop_spurbg_*`, `stop_spursig_*`) are included. Minor; split per row or correct the caption.
4. **L570–572 "at every fog level"** → "at every fog level from 15 to 90".
5. **Table design STOP renders 5,568** → 4,320 (P1-6).

**Not re-derived (carried from earlier reports, flagged):** `tab:stop` R_sign block (V4.1 report: "reproduce exactly"), `tab:lanegate`, Fig. 1/2 (dev), Fig. P1/P2/P4 (checked only via the numbers quoted in text; Section 8 follow-up reports), supplementary Tables S1–S19 except S12 (checked in V4.1). Status for those rows in the matrix: CARRIED.

**Remaining action:** apply the five corrections; if wanted, re-derive the CARRIED rows (read-only, ~1 h).

---

## P1-6. Acquisition and evaluation counts

**Status:** CORRECTION REQUIRED (5,568). **Numerical impact:** CHANGED (one count in Table `tab:design`).

**Existing claim:** Table `tab:design` L190–195: independent lane 12,600 renders; independent STOP **5,568** renders; text L236–243.

**Sources:** `results_continuation/m1v2_1a_lane/renders/` (file counts; `code/a3_counts_feasibility.py`); `m1v2_1_lane/frozen/route_manifest.csv` (sha `b2890a81…`); `m1v2_1_stop_acq/renders/`, `analysis/completeness.csv` (sha `c6193b9d…`), `frozen/acq_frames.csv`. Outputs: `data/A3_lane_render_counts_by_route.csv`, `data/A3_meta.json`.

**Lane: 12,600 verified.** 28 routes × 50 poses × (7 fogs in session A + fogs 0 and 60 in session B) = 28 × 450 = 12,600 PNG (renders dir: exactly 12,600; 6 further PNGs in other folders are not renders).

| Role | Routes | Renders | Used for |
|---|---|---|---|
| confirmatory, retained (H-L tests) | 21 | 9,450 = 7,350 session A + 2,100 session B | hypotheses use session A only; B for gates |
| confirmatory, excluded by L-G3 (I116_Town06_straight) | 1 | 450 | gate evidence only |
| descriptive (no in-band far cells by design) | 4 | 1,800 | none of the H-L tests |
| calibration (L-G5 sanity) | 2 | 900 | sanity gate only |
| **Total** | **28** | **12,600** | |

Evaluated: 1,844 in-band cells at 21–30 m per model and fog (12,908 per model over 7 fogs); 42,833 labelled rows per model (all distances, session A, 21 routes).

**STOP: "5,568 renders" is wrong; it is the number of files.** The render folders hold 5,568 files = **4,320 RGB frames** + 960 segmentation frames + 144 `frames_rendered.csv` + 144 `DONE` markers.
- RGB: 16 encounters × 30 poses × 9 batches (7 fogs in session A = 3,360; fogs 0 and 60 in session B = 960) = 4,320.
- Segmentation (`*_seg.png`, fog 0 only, sessions A and B; not scored by any detector): 960 = 16 × 30 × 2. (Their purpose is inferred from the render code's naming; not traced.)
- Detector evaluation: 14 retained encounters (11 primary, 3 ROI-only) × 30 × 7 = **2,940 session-A frames per detector**; the 2 SG2-excluded encounters contribute 420 session-A frames that are not evaluated; all 960 session-B frames serve the SG2 gate only. The 25–40 m band holds 118 frames per fog (826 over 7 fogs).

**Development route (for completeness).** 35 recordings × 181 poses; pilot clear calibration 119 eligible frames of one variant; STOP evaluation 4,158 eligible frames (35 recordings, border-clipped GT excluded); joint monitoring frame set 3,045 (samples 51–137).

**Proposed correction.** Table `tab:design`, STOP row, Renders column: "4,320 RGB (3,360 session A + 960 session B); 14 retained encounters give 2,940 evaluated frames per detector". Add a one-line count chain to the supplement. Lane row: add "(7,350 session-A frames in the 21 retained routes)".

**Remaining action:** apply the wording change.

---

## P1-7. Dated protocols, amendments, exclusions, statistical families, p-values

**Status:** CORRECTION REQUIRED (one timing claim, one column, one term). **Numerical impact:** NONE.

**Sources and dated events (UTC; from file fields and mtimes read in this audit):**

| Time | Event | File (sha prefix) |
|---|---|---|
| 2026-11-17 20:06:20 | operating points frozen (calibration data = pilot, shares the evaluation route) | `stop_reeval/server_v2/thresholds_frozen.json` |
| 2026-11-17 22:08 / 22:15:10 | M0 design doc / M0 protocol and code frozen; first outputs 22:15:44 | `monitoring/m0/protocol_frozen.json`, `m0.py dcdc9d56` |
| 2026-11-19 22:42:21 | lane and STOP protocols frozen | `m1v2_r2/protocols/M1V2_1_LANE_PROTOCOL.json 491ba214`, `…STOP… db17531c` |
| 2026-11-20 20:16:35 | lane re-render amendment | `m1v2_1a_lane/protocol/M1V2_1A_LANE_AMENDMENT.json 91a33c23` |
| 2026-11-20 20:27:28 | STOP encounter list frozen | `m1v2_1_stop_screen/frozen/encounter_list.json 68926b01` |
| 2026-11-21 17:14:00 | lane GT cells recomputed (A-G) | `m1v2_1a_lane_eval/frozen/freeze.json` |
| 2026-11-21 17:24:55 | STOP frames and acquisition amendment frozen | `acq_frames.csv e0941573`, `M1V2_1A_STOP_ACQ_AMENDMENT.json 3920b4e7` |
| 2026-11-21 **17:25** | **CLRNet and LaneATT pass-1 lane outputs written** | `inference/lane_{clrnet,laneatt}_pass1.csv` |
| 2026-11-21 17:32:41 | lane analysis plan frozen ("no inference file opened") | `frozen/analysis_plan.json` (plan sha `070370a9…`) |
| 2026-11-21 17:34:05 | UFLD pass-1 lane outputs written | `inference/lane_ufld_pass1.csv` |
| 2026-11-21 17:37:03 | STOP analysis plan frozen (before any detector ran) | `m1v2_1_stop_acq/frozen/analysis_plan.json` |
| 2026-11-21 17:53:42 | lane results | `analysis/lane_results.json` |
| 2026-11-22 21:08–21:09 | D-5 table and deviation note | `protocol/D5_ORIGIN_TABLE.json`, `DEVIATIONS.md` |
| 2026-11-22 21:11–21:20 | detector passes and STOP results | `inference/stop_*`, `analysis/stop_results.json` |

**Verified.**
- Statistical families: lane H-L1 = 3 one-sided exact sign-flip tests (UFLD raw 0.00099 → Holm 0.0030; LaneATT 0.443 → 0.887; CLRNet 0.998), H-L2 = 2 tests (7.0e-5 → 1.4e-4; 6.4e-4); STOP = 4 two-sided exact sign tests at fpb (H-S1 0.0117 → 0.0469; H-S2 YOLO 0.6875, RF-DETR 0.7539 → 1.0; H-S3 0.0391 → 0.1172). All Holm values recomputed.
  The protocol text names "Holm across H-S1..H-S3 (4 tests)" ✓.
- The original-threshold results are Holm-adjusted **within their own four secondary tests** (all 1.0), not "as if in the family" (footnote of Table 3 L646). Same decisions either way.
- Primary operating point: the protocol names no operating point ("development: 0.09 vs 0.24", the fpb figures); fpb was fixed in the analysis plan of 2026-11-21 17:37 before any detector ran ✓ (main L315–316 correct).
- Exclusions: I116 (L-G3, LaneATT fog 0: 2 flips / 12 failure cells) and SG2 j15186 and j14758 (12.5 %, below the 25 % rule) are consistent with `lane_results.json` and `stop_results.json`. The screening-stage counts in supp. §S2 (8 scientific exclusions, j4277 technical) were not re-derived here.
- Code hashes: `m0.py` and `analyze_stop_v21a.py (a314e75e…)` equal the hashes recorded at freeze; `analyze_lane_v21a.py` flag `code_sha_ok: true`.

**Corrections required.**
1. **L381 "Protocols, encounter lists, analysis plans and code hashes were frozen before the outputs they govern existed"** is not true for the lane analysis plan: two of three lane models' pass-1 outputs existed 7 min before the plan (17:25 vs 17:32:41). The plan itself states they were unopened and L382–383 words this correctly ("before any inference output was read"). Remove the "before the outputs … existed" sentence for lanes or restate it: protocols, STOP plan and acquisition amendments were frozen before the outputs existed; the lane plan was frozen after two of three models' inference had run but before any output was opened.
2. **Supplement Table S2 (`tab:amend`) "Blind"** is defined as "made before the outputs it could affect existed" (supp L84–85). Row **A-D** (strict per-fog label-flip rule; the "not evaluable" rule) was decided on 2026-11-21 and recorded in the plan frozen at 17:32:41, after CLRNet/LaneATT pass-1 existed. Change to "made before any output was read" or mark A-D "unread, not blind". Also check A-G ("3 of 2,294 in-band far cells changed") — its time (17:14:00) precedes all inference ✓.
3. **"Pre-registered"** (L73, 116, 121, 174, 755, 868; supp L45) describes internal, sha-hashed freezes in a private repository, not an externally time-stamped registry. Use "pre-specified (frozen and hashed before the outputs were read)".
4. Table 3 footnote L645–647: "Holm-adjusted as if in the family" → "Holm-adjusted within the four secondary tests".

**Remaining action:** wording changes only.

---

## P1-8. Independent-scene monitoring: feasibility and proposed frozen protocol

**Status:** UNRESOLVED (needs approval; not launched). **Numerical impact:** NOT YET VERIFIED.
Full assessment and a draft protocol (not frozen, no outcome inspected) are in **`INDEPENDENT_SCENE_MONITORING_FEASIBILITY.md`**. Short version:
- Possible now without inference: image-only scores on 7,350 lane + 2,940 STOP independent frames (CPU), missing-output / no-box baselines, STOP confidence scores (boxes saved down to confidence 0.001 YOLO / 0.0056 RF-DETR), distance and fog oracles.
- Missing: UFLD existence probability and other lane scores (not saved; the only saved lane outputs are `left_x`, `right_x`, `n_lanes` at six rows), CLRNet/LaneATT confidences, STOP logits/features (energy, Mahalanobis); all need re-inference.
- Independent calibration: leave-one-town-out clear-frame calibration (6 lane towns, 5 STOP towns); not the same-scene leave-one-variant-out of M0.

---

## P1-9. YOLO–RF-DETR conclusions and operating points

**Status:** VERIFIED, with one wording correction. **Numerical impact:** NONE.

**Existing claim** (L745–756, L812–817, Limitations L843–845, abstract L72–76).

**Sources:** `results_continuation/section8_followup/stop/stop_fp_matched_table.csv`, `stop_fp_matched_results.json`, code `section8_followup/code/stop_fp_matched.py`; `m1v2_1_stop_acq/analysis/stop_results.json`.

**Verified.**
- H-S1 is stated at two named operating points; at the original thresholds the mean difference is +0.008 (6/6/2, Holm 1.0).
- Operating-point dependence is real: fpb thresholds give YOLO 0.429 and RF-DETR 0.127 SPUR/frame on the new scenes (3.4×), while the budget was calibrated to a nominal 0.05 on a 119-frame pilot (P0-1).
- The evaluation-scene matching (thresholds re-chosen on the evaluation frames to equalise FPB) is labelled exploratory (L748, Fig. 4 caption) and reported unadjusted; the validation against the frozen labels is recorded in the results JSON.
- The quoted ranges check: FPB-matched mean differences −0.147 (0.01), −0.156 (0.02), −0.196 (0.05, 11/14 RF-DETR), −0.084 (0.1, 10/14), +0.044 (0.2, 6 YOLO vs 4 RF-DETR encounters), +0.079 (0.3), +0.072 (0.5); the recalibrated-CI statement (exclude zero only at 0.02 and 0.5, supp. S12) is carried from V4.1; I confirmed 0.02 (excludes) and 0.3 (lower bound −1.4e-5) in `stop_fp_matched_results.json`.

**Correction required (wording).** L754–755 says alternative false-positive definitions "give the same budget-dependent pattern". For the **non-signage** definition the crossover moves: mean difference −0.042 (0.01), −0.038 (0.02), then **+0.069 (0.05), +0.071 (0.1), +0.066 (0.2), +0.064 (0.3), +0.055 (0.5)**; the fixed-threshold bootstrap intervals exclude zero from 0.05 up (e.g. [0.0004, 0.142] at 0.05, [0.020, 0.129] at 0.1), unadjusted, in-sample thresholds, recalibrated intervals not computed for this definition. So the pattern is budget-dependent under both definitions, but with the non-signage (closer to conventional) definition YOLO has the lower miss rate at every budget ≥ 0.05, so RF-DETR's advantage at 0.05–0.1 under SPUR depends on whether boxes on other real signs count as errors. This bears on the P0-1 definition question and should be stated: "the crossover budget depends on the false-positive definition (between 0.1 and 0.2 with SPUR, between 0.02 and 0.05 with non-signage boxes)". These are brackets of the grid, not fitted crossover points.

**Remaining action:** add the non-signage numbers to supplement Table S12 (data in the CSV above); optionally compute recalibrated CIs for that definition (CPU, minutes; not done here).

---

## P2-10. Terminology: "untrained", generalisation claims, repetition

**Status:** CORRECTION REQUIRED. **Numerical impact:** NONE.

**Sources:** manuscript text only (+ `m0.py`, `m0_ext_eval.py`, `stop_eval_ext.py` for what is fitted).

**What each component actually is** (fitted on what; none uses failure labels):

| Component | Pretrained component | Fitted reference statistic | Trained on failure labels |
|---|---|---|---|
| contrast, dark channel, gradient, Laplacian, saturation | no | z-normalisation mean/SD from clear frames | no |
| pooled spectral distance, Fourier | no | mean clear radial profile (other four variants) | no |
| NIQE | yes (pretrained natural-image statistics model; from general knowledge of the method, not traced in the code, which calls pyiqa) | — | no |
| BRISQUE | yes (pretrained regressor; the code uses the `brisque_matlab` variant; same caveat) | — | no |
| max. confidence, confidence gap, #candidates | the detector (trained on COCO) | z-normalisation | no |
| energy, UFLD existence prob., margin, MSP | the model's own heads (CULane / COCO) | z-normalisation | no |
| Mahalanobis (lane, STOP) | the backbone | **Gaussian mean + Ledoit–Wolf covariance fitted on clear-frame features of the other four variants** | no |
| width instability, track loss, unsupported | no | none | no |
| lane reach / missing-output | the lane decoder | none | no |

So "untrained" is misleading in four places: **L112, L159, L163, L346**. "Training-free with respect to failure labels" is accurate; "no fitting" is not (Mahalanobis, spectral reference and z-normalisation are fitted on clear development-route frames; NIQE/BRISQUE are pretrained).

**Proposed wording.** L346: "No monitor is trained on failure labels. Several use pretrained components (the detectors' own outputs, NIQE, BRISQUE) or reference statistics fitted on clear development frames (z-normalisation, the pooled spectral reference, the Mahalanobis Gaussian)." Contribution (ii) L112: "label-free (not trained on failure labels) image-only, …". L159: "pretrained generic no-reference measures". L163: "monitors that are not trained on failure labels".

**Unsupported generalisation claims** (all rest on one road, one sign, one junction):
- L819–821 "The monitoring results argue against a single image-level health score for all consumers" → "In this development route, image-level scores did not separate failures within fog and distance strata."
- L803–811 "Reliability belongs to the task, model, operating point and range" as a general heading; the supported scope is the confirmed UFLD-v2 effect, the operating-point dependence of H-S1, and dev-route comparisons. Add "in these CARLA scenes".
- Abstract L67–68 "detector confidence and energy separate failures only because they re-read the accept/reject decision": "only because" is demonstrated for misses (no-box baseline AUROC 0.998–1.000, P0-4) and not for spurious boxes (box-level AUROC 0.90). Replace by "for missed detections confidence and energy add nothing beyond the accept/reject decision they re-read".
- L863–864 Conclusion "a shared camera does not have one reliability" is a general statement from two tasks, three lane models and two deep detectors in CARLA; add the scope.
- L560 "below chance" for spurious: see P0-4.

**Unnecessary repetition** (same caveat restated; keep once in the monitoring section, once in Limitations, once in the claims table):
- "Monitors were not evaluated on the independent scenes": L75–76 (abstract), L166–167, L208, L521–522, L603–604, L797–798 (claims table), L826, L848–849, L870–871: 9 occurrences.
- "One route / development route only": L521, L599–601, L797–798, L848–849, L864–865.
- Operating-point caveat for H-S1: L73–75, L308–316, L478–483, L745–756, L789–790, L812–817, L843–845, L868–870: 8 occurrences.
- "~35 scores × 8 targets": L521, L602, L798, L849.
- Table 3 and Table `tab:claims` repeat the same effect sizes; L654–661 repeat the table.

**Remaining action:** apply the wording changes; consolidate repetition when the manuscript is next edited (needs approval).

---

## Change log (this audit)

- Created `results_continuation/collaborator_review/` only (README, this report, `CHANGE_LOG.md`, `INDEPENDENT_SCENE_MONITORING_FEASIBILITY.md`, `VERIFICATION_MATRIX.csv`, `RECOMMENDED_NEXT_STEPS.md`, `code/`, `data/`, `logs/`, `SHA256SUMS.txt`, `FROZEN_INPUTS_SHA256.txt`).
- No frozen evidence, no V4.1 file, no server code outside this folder was changed. No GPU, rendering, inference or commit.
- The manuscript corrections are **proposals** in `CHANGE_LOG.md`; none has been applied.
