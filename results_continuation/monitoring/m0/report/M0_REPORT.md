# M0 monitoring experiment: report

Single CARLA development route (35 recordings = 7 fog levels x 5 lateral-phase trials); joint frame set samples 51-137
(3,045 frames with real images, L1 lane outputs and STOP outputs). No learned model. Descriptive, development-scene
evidence only; nothing here demonstrates generalisation.

## 1. Protocol, checks and reproducibility

* Protocol and 3,229 input SHA-256 (incl. all 3,045 PNGs) frozen 2026-11-17T22:15:10Z (`m0/protocol_frozen.json`),
  code hash checked at run time. Design: `docs/monitoring_m0_design.md` (commit 1b29d71b).
* G1 labels rebuilt independently from saved GT and detector outputs: lane labels equal L1 per-cell labels exactly
  (0 disagreements at 19/21/23/25 m; 25 m failures 0/1/42/0/1/31/116 by fog); STOP miss and one-to-one FP counts equal
  server_v2 (fpb 0.05: YOLO 0.034, RF-DETR 0.292) on all 70 recordings (0 mismatches). PASS.
* G2 provenance: no GT, label, distance or geometry column in any score table. PASS.
* G3 calibration: z-scores and alert thresholds from clear frames of the other four trials only (leave-one-trial-out).
* G5 determinism: run_1 and run_2 (independent processes) byte-identical in all 12 output files. PASS.
* Monitor roles: image-only reference-free = **independent**; task-specific scores built from accepted outputs =
  **output-consistency**; detector-internal scores = **decision-coupled**; fog level and true distance = **oracle
  baselines** (not deployable); same-position Fourier distance = **diagnostic** only.

## 2. Failure analyses (what the failures are)

| Target | Failures (joint set) | Composition |
|---|---|---|
| lane_fail_25 | 191 / 1,925 | 139 right boundary missing, 52 both missing, **0** wrong geometry / error > 0.30 m |
| lane_fail_21 | 43 / 2,205 | 42 right missing, 1 both |
| stop_miss_yolo | 859 / 3,045 | 855 silent (no accepted box), 4 accepted-but-wrong box |
| stop_miss_rfdetr | 1,102 / 3,045 | 1,102 silent |
| stop_spur_yolo / rfdetr | 211 / 266 frames | accepted box elsewhere in the scene (IoU < 0.1) |

Every miss and every lane failure is an *absence* of output. Detector-internal confidence / existence scores therefore
re-read the accept/reject decision: `stop_maxconf_neg` reaches AUPRC 0.999-1.000 for misses in the 25-40 m band and
`lane_pexist_far` 0.91-0.99 for lane failures. These are decision-coupled, not independent evidence of risk. Confidence
does NOT detect spurious false positives: `stop_maxconf_neg` AUPRC is at or below prevalence in every fog stratum
(RF-DETR 0.06-0.13 vs 0.09-0.13; YOLO 0.05-0.07 vs 0.09-0.11) and exceeds it only in the RF-DETR 10-15 m band
(0.51 vs 0.37), where proximity confounds.

## 3. Support (both classes >= 30)

Supported: lane_fail_25 within Fog30 (42/275), Fog75 (31/275), Fog90 (116/275); lane_fail_21/23 within Fog90 (36);
STOP miss: every fog level, band 25-40 m, RF-DETR fog x 25-40 at Fog30/60/75/90, YOLO fog x 25-40 at Fog90 and
Clear x 40-55; STOP spur: RF-DETR Fog15-90 and bands 10-15/15-25/25-40, YOLO Fog45-90 and bands 10-15/15-25.
**Unsupported** (listed with counts in `report/unsupported_strata.csv`): all lane strata at Clear/Fog15/Fog45/Fog60
(0-1 failures); lane_fail_21/23 at Fog30/75 (3-4); lane_fail_19 everywhere (2 failures); STOP misses below 25 m
(0 misses); STOP miss bands 40-55 except YOLO (all frames fail for RF-DETR); most fog x band strata; spur in Clear and
YOLO Fog15/30; all spur fog x band strata.

## 4. Primary result: finest supported strata (AUPRC; prevalence = random)

| Target / stratum | Prev. | Best independent (post hoc of 13) | Distance oracle | Beats both oracles | Decision-coupled |
|---|---|---|---|---|---|
| lane_fail_25 Fog30 | 0.153 | 0.345 specslope (primary image monitors 0.10-0.14) | 0.232 | yes (post hoc only) | 1.000 |
| lane_fail_25 Fog75 | 0.113 | 0.217 contrast_road | 0.083 | yes, weak | 1.000 |
| lane_fail_25 Fog90 | 0.422 | 0.620 contrast_road | 0.335 | yes, weak | 1.000 |
| lane_fail_21 Fog90 | 0.114 | 0.199 contrast_road | 0.080 | yes, weak | 1.000 |
| stop_miss_rfdetr Fog30 x 25-40 | 0.239 | 0.953 | 0.976 | no | 1.000 |
| stop_miss_rfdetr Fog60 x 25-40 | 0.213 | 0.776 | 0.872 | no | 0.992 |
| stop_miss_rfdetr Fog75 x 25-40 | 0.310 | 0.855 | 0.895 | no | 1.000 |
| stop_miss_rfdetr Fog90 x 25-40 | 0.477 | 0.811 | 0.895 | no | 0.999 |
| stop_miss_yolo Fog90 x 25-40 | 0.355 | 0.972 | 0.991 | no | 1.000 |
| stop_miss_yolo Clear x 40-55 | 0.700 | 0.987 | 0.984 | tie (+0.003) | 0.999 |

* STOP misses: within fog alone, image-only scores look strong (AUPRC 0.85-0.97), but they track route position:
  Spearman with true distance within a fog level is 0.5-0.9 for most image scores. Inside fog x distance strata no
  independent monitor beats the distance oracle. Conclusion: no evidence that image-only monitors carry miss risk beyond
  where the car is on the route.
* Lane failures: independent monitors beat both oracles only weakly (AUPRC +0.08 to +0.20 over prevalence) and only
  after picking the best of 13 scores; the four pre-designated primary image monitors are BELOW prevalence at Fog30
  (0.10-0.14 vs 0.153) and 0.52-0.60 vs 0.42 at Fog90. Trial ranges overlap random (Fog90 img_contrast 0.51-0.68 vs
  random 0.42-0.56).
* Spurious FPs: concentrated below 15 m. Image contrast reaches 0.47-0.72 within fog levels (prevalence ~0.1) but again
  tracks position; within the 10-15 m band YOLO image contrast 0.52 < distance oracle 0.53; RF-DETR 0.72 vs fog oracle 0.45 and
  distance oracle 0.39. The output-consistency score `stop_unsupported` (box without support in the previous 2 m) is
  the most consistent FP signal (AUPRC 0.33-0.65 at prevalence 0.09-0.37; 0.14 at 0.045 in the RF-DETR 25-40 m band),
  but it is partly coupled to the accepted outputs.
* The diagnostic same-position Fourier distance is not better than reference-free image scores in the finest strata.

## 5. Alert budget (alpha = 0.05, clear-calibrated, leave-one-trial-out)

Realised false-alert rate on non-failure frames: held-out Clear 0.02-0.08 (close to budget); **every fog level 0.54-1.00
for all image-only monitors** (they alarm on essentially every foggy frame; recall 1.0 is trivial and precision equals
prevalence). The clear budget does not transfer to fog. `lane_pexist_far` (decision-coupled): FA 0.01-0.70 rising with
fog. `stop_maxconf_neg`: YOLO FA 0.03-0.19; RF-DETR 0.00 with recall 0.00-0.30 in the 25-40 m band (clear quantile above
the miss region). `stop_unsupported`: FA 0.00-0.07, spur recall 0.20-0.67.

## 6. Risk-coverage (key strata)

Lane Fog90 at 25 m: AURC oracle 0.106; lane_pexist_far 0.115; img_specdist 0.262; img_contrast 0.284; random 0.408;
distance oracle 0.507. STOP miss 25-40 m (RF-DETR): oracle 0.032; maxconf 0.032; distance oracle 0.057; img_specdist
0.157; fog oracle 0.185; random 0.233. Selective risk at 90 % coverage for image monitors is at most ~0.05 below the
full-set risk in every key stratum, and above it for lane Fog30 (img_contrast 0.170 vs 0.153).

## 7. Sensitivity

* Near ties (lane): without near-tie cells, lane_fail_25 Fog30 (33 failures) and Fog90 (90) change by <= 0.04 AUPRC;
  Fog75 drops below support (unsupported). Conclusions unchanged.
* Trial variability: reported min-max per trial in `report/trial_variability_key_strata.csv` (trials share one route
  and are not independent replicates; 5/5 or 4/5 agreement is not evidence of generalisation).

## 8. Interpretation

1. On this route, fog-related task failures are output absences (lanes) or silent misses (STOP). Self-reported detector
   signals (confidence, existence probability) flag them almost perfectly, but only because they are the decision
   variable; they say nothing about false alarms.
2. Reference-free image-quality monitors detect fog, not task failure: under a clear-calibrated budget they alarm on
   nearly every foggy frame, and inside fog x distance strata they do not beat knowing the distance.
3. Spurious STOP false alarms are a near-range, scene-specific phenomenon; no score here detects them reliably;
   spatial-consistency (unsupported boxes) is the most promising and should be tested on other scenes.
4. G6 decision (design): no deployable, independent score shows failure information beyond the fog and distance
   oracles in the finest strata. Recommendation: do **not** proceed to a learned monitor on this single route (it would
   learn route position); collect independent scenes first.

## 9. Limitations

One route, one sign, one town; fog density is the only weather factor; histogram exposure couples brightness to fog;
frozen poses (route order, no time); lane failures only at 21-25 m and only in fog; STOP joint set covers 10.5-51.7 m
(87 of 120 approach frames); deep false alarms off the approach unobservable; 13 image scores tested (post-hoc best is
optimistic); trials are lateral variants of one drive; nothing generalises beyond this scene.

## Files

`m0/protocol_frozen.json`; `m0/run_1/` and `m0/run_2/` (labels, label_checks, provenance_check, scores_*, metrics,
riskcov, trialvar, alerts, metrics_near_tie_excluded); `m0/determinism.json`; `m0/report/` (independent_vs_oracles,
decision_coupling, image_score_vs_distance_spearman, alert_rates_alpha0.05, risk_coverage_key_strata,
trial_variability_key_strata, near_tie_sensitivity_lane, unsupported_strata, summary.json, figures/).
