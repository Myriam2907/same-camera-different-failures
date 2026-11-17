# Monitoring experiment M0: design (no experiment run)

Scope: frame-level monitors vs task failures for UFLD-v2 lanes and STOP detectors on the single CARLA development
route (35 recordings = 7 fog levels x 5 lateral-phase trials). No learned model. Development-scene evidence only.

## 1. Data audit (what exists, per frame)

| Source | Frames | Content | Notes |
|---|---|---|---|
| `results/final/fourier_monitor/position_distances.csv` | 6,335 (35 x 181) | spectral L1 distance to a leave-one-trial-out CLEAR reference at the same route position | reference-assisted (needs a same-pose clear image): diagnostic upper bound, not deployable; alert mu0+3sigma0 = 2.81e-6 |
| `results/final/local_magnitude_audit/per_frame.csv` | 420 (20-26 m window) | mean intensity, RMS contrast, mean gradient | too narrow for M0; recompute |
| Real PNGs | 3,045 (35 x samples 51-137); clear/fog30 trial 1 to 159 | images | image-only scores computable now; samples 23-50 and 138-142 (1,155 PNGs, ~1.7 GB) not local |
| Lane L1 `l1/inference/pass_1`, `l1/analysis/per_frame_cells.csv.gz` | 3,045 frames x 18 rows | availability, geometry, error, near-tie flags; 4 lanes x 72 anchors (p_exist, valid, argmax, margin, x) | new-environment reference |
| STOP deep `results/final/stop_{yolo,rfdetr}/*_frames.csv`, `*_raw_boxes.csv` | 120 sign-visible frames per recording (samples 23-142, 8.6-63.4 m) | all raw boxes with confidence and IoU | no boxes saved on the 61 sign-free frames: deep false alarms off the approach are not scorable |
| STOP classical `results/final/stop_{hsv,template}/*_per_frame.csv` | 181 per recording | one candidate, score, red_ratio, flags | sign-free frames scorable (HSV fires on 28/61 in clear trial 1) |
| STOP eligibility `continuation/stop_eval/eligibility_v2_frozen.json` | | GT-border rule (v2) | |

Observed prevalence (frozen operating points YOLO 0.034, RF-DETR 0.292 = server_v2 fpb 0.05):

* Lane (correct = available AND valid geometry AND |e| <= 0.30 m): failures only at >= 21 m and only in fog.
  25 m: 0 / 1 / 42 / 0 / 1 / 31 / 116 of 275 (Clear..Fog90); 21 m: 0/0/4/0/0/3/36 of 315; <= 19 m: 2 in total.
  23 % of 25 m failures are decoder near ties.
* STOP deep misses are distance-determined: < 25 m 0 %; 25-40 m 9 % (YOLO) / 24 % (RF-DETR); > 40 m 95-100 %.
  Fog effect on misses is modest (YOLO 36 % -> 53 %, Clear -> Fog90).
* STOP deep FP frames: 42 % (YOLO) / 40 % (RF-DETR) at < 15 m, 10-12 % at 15-25 m, <= 5 % beyond. Checked: they are
  spurious boxes elsewhere in the scene (IoU < 0.1 with the sign: YOLO 218/218 and RF-DETR 207/207 frames at < 15 m);
  duplicates on the sign are almost absent (3 YOLO frames at 25-40 m). The near-range false-alarm burden therefore
  coincides with the approach to the intersection, a distance confound for FA labels as well.
  HSV FP frames 27 % (clear) -> 1 % (Fog90). Template misses 84 % overall (fails from Fog15).

## 2. Frame-level failure labels (frozen before scoring)

Unit: (recording, sample_id). GT defines eligibility and labels only; GT never enters a score.

* **Lane** (UFLD-v2, slots 1/2), for d in {19, 21, 23, 25} m (L1 grid rows): eligible = lane_eval v1 rules E1-E4 at
  row(d). `lane_fail_d` = NOT (available AND geometrically valid AND |centre error| <= 0.30 m).
  Primary `lane_fail_25`; secondary `lane_fail_21`, `lane_fail_any_21_25`. Sub-labels `missing_right`, `missing_both`
  (left-only loss never observed). Sensitivity: near-tie cells excluded (label noise).
* **STOP miss** (per detector): eligible = sign in view, approach (route_s <= 0), GT not touching the image border (v2).
  `stop_miss` = no accepted box with IoU >= 0.5. Reported within distance bands; primary band **25-40 m** (misses
  neither certain nor impossible); secondary 40-50 m.
* **STOP false alarm, deep** (sign-visible frames only): `stop_fa_spurious` = >= 1 accepted box with IoU < 0.1 to GT;
  `stop_fa_duplicate` = >= 2 accepted boxes with IoU >= 0.5; `stop_fa_partial` = box with 0.1 <= IoU < 0.5. The
  v1/v2 one-to-one FP count is their union. Primary FA label: `stop_fa_spurious` (it carries essentially all
  observed false alarms), evaluated within distance bands (< 15, 15-25, 25-40 m).
* **STOP false alarm, classical**: HSV/Template on sign-free frames, `stop_fa_signfree` = detection reported.
* **Joint frame set** (M0 primary): samples 51-137 x 35 recordings (images, L1 and STOP all present; STOP 87/120
  frames, 10.5-51.7 m). STOP-only analyses of model-dependent scores may use all 120 frames.

## 3. Monitor scores (no training; higher = riskier; calibrated on clear trials only)

| Family | Score | Deployable | Data |
|---|---|---|---|
| Image-only, reference-free | full frame and fixed bands (road rows 410-504; upper half): RMS contrast, mean gradient (Tenengrad), Laplacian variance, dark-channel haze estimate, mean saturation, mean intensity, high-frequency spectral energy ratio, radial-spectrum slope | yes | PNGs 51-137 |
| Image-only, pooled clear reference | L1 distance of the radial log-spectrum to the mean CLEAR profile pooled over all positions (position-agnostic) | yes (needs a clear calibration set) | PNGs |
| Image-only, same-pose reference (existing) | saved Fourier LOO spectral distance | no (diagnostic upper bound) | saved CSV, all frames |
| Model-dependent, lane | mean / min p_exist of slots 1-2 over far anchors (k 17-24), polyline reach (top valid anchor, in m), min loc margin near the row, valid-anchor count | yes | L1 anchors |
| Model-dependent, STOP | max raw confidence, number of raw candidates above floor, top1-top2 confidence gap; HSV score / red_ratio; Template score | yes | saved CSVs |
| Task-specific, GT-free, causal | lane: change of predicted centre / width vs the previous 2 m of route; STOP: persistence disagreement (box without support in the previous 2 m) | yes | saved outputs |

Normalisation: each score z-scored with the mean/sd of clear frames from the OTHER four trials (leave-one-trial-out),
within the same distance band, so families are comparable. Baselines: fog-level oracle (severity), distance-only, random.

## 4. Metrics

* AUROC and AUPRC (prevalence shown), per label x monitor; risk-coverage curve, AURC and excess-AURC vs the oracle,
  selective risk at 80 / 90 / 95 % coverage.
* Fixed alert budget: threshold on clear frames (LOO by trial) at false-alert rates 1 / 5 / 10 %; report failure recall,
  precision and alerts per 100 frames per fog level.
* Stratification (required): pooled; within fog level (controls the fog confound); within distance band (controls the
  distance confound); within fog x band where >= 30 failures. A monitor is informative only if it beats the fog-oracle
  and distance baselines within strata.
* Uncertainty: frames are paired across fog and trials share a route, so no i.i.d. CIs; trial-cluster bootstrap
  (5 clusters, descriptive) and min-max over trials.

## 5. Leakage, imbalance, confounding

* Same-pose clear references (saved Fourier) leak scene content: diagnostic only.
* Calibration and evaluation on one route: clear-trial LOO avoids self-calibration but not scene reuse; the STOP pilot
  duplicates trial-3 poses (trial 3 in-sample for the STOP thresholds).
* GT must not shape scores: no GT-centred ROIs, fixed image regions only, causal temporal features only.
* Confounds: lane failures exist only in fog at >= 21 m; STOP misses are set by distance. Pooled AUROC would mostly
  measure "is it foggy / is it far"; within-stratum metrics and baselines are mandatory.
* Imbalance: lane_fail_25 9.9 % overall, 0 % in clear; lane_fail_21 1.4 %; STOP miss 9 % (YOLO) in 25-40 m; spurious
  false alarms rare. AUPRC and fixed-budget recall primary; AUROC secondary.
* Label noise: lane near ties (23 % of 25 m failures); report with near-tie cells excluded.
* Non-independence: 7 fog levels re-render identical poses; 5 trials differ only laterally.

## 6. Minimal reproducible plan (M0)

New code `continuation/monitoring/`, outputs `results_continuation/monitoring/m0/` (never overwritten):

1. `freeze`: `m0_protocol_frozen.json` (labels, eligibility, scores, normalisation, metrics, strata, budgets, baselines,
   go/no-go) plus SHA-256 of every input.
2. `labels` (CSV only): lane labels from `l1/analysis/per_frame_cells.csv.gz`; STOP labels recomputed from saved raw boxes
   with `continuation/stop_eval` at v2 thresholds and v2 eligibility.
3. `scores_image` (scdf-ufld env: numpy, OpenCV 5.1, Pillow 13; CPU; no install): image-only scores on 3,045 PNGs.
4. `scores_model` (CSV only): lane anchor and STOP confidence scores; saved Fourier distance joined.
5. `evaluate`: metrics, strata, baselines, alert budgets; figures (risk-coverage, AUPRC by stratum).

Compute: image scores ~3,045 x ~30 ms ~ 2 min on one core (192 available); all else < 5 min; no GPU.
Optional, needs approval: pull 1,155 PNGs (samples 23-50, 138-142; ~1.7 GB) to give all STOP frames image scores.

### Go / no-go checks

* G1 label reconstruction: lane failure counts equal the L1 table exactly; STOP miss/FP counts at v2 thresholds equal
  server_v2 per-recording metrics (all 120 frames) exactly. Mismatch -> stop.
* G2 provenance: every score column traced to pixels or detector outputs; no GT column used. Fail -> stop.
* G3 calibration separation: clear-frame thresholds/normalisation computed LOO by trial, asserted in code.
* G4 events: AUROC/AUPRC only for strata with >= 30 failures and >= 30 non-failures; otherwise "insufficient".
* G5 determinism: two runs give identical score and metric files (hash check).
* G6 gate for any later learned monitor: proceed only if at least one deployable score beats both baselines within fog
  level for lane_fail_25, or within the 25-40 m band for stop_miss (AUPRC above stratum prevalence and the best
  baseline, in >= 4/5 trials). Otherwise report a negative result.

## 7. Limitations

One route, one sign, one town; fog density only; CARLA histogram exposure couples brightness to fog (Fog30 peak);
frozen poses (no temporal dynamics; "temporal" means route order); lane failures appear only at the far end; deep false
alarms off the approach are unobservable without re-inference; every monitor result is a development-scene result and
cannot be claimed to generalise.
