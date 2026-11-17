# Lane methodology correction, lane_eval v1 (CSV only)

Status: post-hoc methodology correction of the saved lane results; development scene only (one
CARLA route, 5 lateral-phase trials that are not independent, pilot = trial-3 poses). No images,
models, CARLA server, or new recordings were used. Original files are untouched.

```bash
python -m continuation.lane_eval.run_lane_v1 --stage eligibility --run v1   # rebuild + validate + freeze mask
python -m continuation.lane_eval.run_lane_v1 --stage metrics --run v1       # verify frozen mask, compute metrics
python -m continuation.lane_eval.report --run v1                            # derived tables
```

## 1. Eligibility mask rebuilt from route/map metadata

Rule (frozen in `eligibility_frozen.json` before any prediction was read): E1 ego frame not a
junction (frames.csv); E2 projected route centreline crosses the row inside the image; E3 both route
points of the crossing segment are non-junction (route CSV); E4 both lane markings present at the
target, from saved CARLA map samples (marking types saved by the original mask/audit scripts, used
only as a map lookup by road and route position; bracketing samples within 1 m must agree, else
UNDETERMINED). No detector output or detector frame list is used.

Numpy geometry port vs saved CARLA-derived values (all 35 + 7 recordings): centre GT at y=504
<= 0.0011 px; rows 410-391 GT <= 0.0008 px, range <= 4e-6 m, m/px <= 2e-9; target route position
<= 5e-7 m; target junction 0/545 disagreements with CARLA `waypoint.is_junction`; left/right
boundary GT <= 0.0008 px vs CARLA `lane_boundary_gt_clear.csv`. Poses are identical across fog.

| Row | Original mask | Reconstructed | Difference |
|---|---|---|---|
| y=504 (8.9 m) | 88 per trial; pilot 88 | 88; pilot 88 | identical (all 5 trials + pilot) |
| y=410 (25.1 m) | 55 | 55 | identical |
| y=402 / 396 / 391 (exploratory) | 47 / 47 / 47 | 45 / 35 / 24 | **blocker**: targets on road 11 (s >= 30 m) or in the 0.3 m strip before the junction have no saved marking metadata; the original range mask had no marking check |

The original y=504 mask was built from UFLD's frame list; that list equals the set of frames with
lane GT, and the independent reconstruction gives the same 88 frames. Content was map-only; only the
"computed before any detector runs" wording is inaccurate.

## 2. UFLD-v2, availability and conditional error kept separate (35 recordings)

Mean [min-max] over 5 trials. Conditional error only on available outputs; no 640 px penalty.

| Row | Metric | Clear | Fog15 | Fog30 | Fog45 | Fog60 | Fog75 | Fog90 |
|---|---|---|---|---|---|---|---|---|
| 8.9 m | availability | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 8.9 m | cond. MAE px | 4.63 | 4.52 | 4.58 | 4.60 | 4.66 | 4.78 | 4.90 |
| 8.9 m | cond. MAE cm | 6.28 | 6.13 | 6.21 | 6.24 | 6.32 | 6.48 | 6.64 |
| 8.9 m | signed bias px | +4.63 | +4.52 | +4.58 | +4.60 | +4.66 | +4.78 | +4.90 |
| 25.1 m | availability | 1.000 | 0.996 | 0.855 | 1.000 | 0.996 | 0.887 | 0.567 |
| 25.1 m | cond. MAE cm | 3.08 | 3.07 | 3.64 | 4.16 | 4.46 | 4.56 | 4.90 |
| 25.1 m | cond. P90 cm | 5.4 | 6.0 | 7.2 | 7.4 | 7.8 | 7.7 | 8.8 |
| 25.1 m | failures none / left-only (sum of 5 trials) | 0/0 | 0/1 | 27/13 | 0/0 | 0/1 | 2/29 | 23/96 |

* All available outputs at both formal rows are geometrically valid (width within 0.5-1.5x GT,
  corridor straddles GT centre) and within 0.15 m of the GT centre, so corridor-correct rate equals
  availability for tau = 0.15/0.30/0.50 m. Availability, not accuracy, is what fog degrades.
* At 8.9 m the conditional error is a constant +4.6 px offset (bias = MAE; predicted corridor 8.6 px
  narrower than GT), so the near "error" is mostly a fixed calibration offset, not scatter.
* Reliable range (formal rows only, corridor-correct >= 0.9, continuous from near): 25.1 m at
  Clear/Fog15/Fog45/Fog60; 8.9 m at Fog30/Fog75/Fog90. Same for q = 0.95; at q = 0.8 only Fog90
  drops to 8.9 m. Resolution is two points only.
* Exploratory rows (N per trial 24-45 < 50; marking blocker): clear availability 0.79 / 0.37 / 0.48 at
  ~30 / 35 / 40 m; reported for completeness, not for conclusions.

### Paired near vs 25 m on the same 55 frames per trial

| | Clear | Fog15 | Fog30 | Fog45 | Fog60 | Fog75 | Fog90 |
|---|---|---|---|---|---|---|---|
| available at both | 55.0 | 54.8 | 47.0 | 55.0 | 54.8 | 48.8 | 31.2 |
| only at 8.9 m | 0 | 0.2 | 8.0 | 0 | 0.2 | 6.2 | 23.8 |
| only at 25.1 m | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Every 25 m failure is a frame on which the 8.9 m output exists (no discordance in the other direction).
On the common frames the 8.9 m metrics barely move (cond. MAE 4.66 -> 5.03 px vs 4.63 -> 4.90 on all 88).

## 3. Sensitivity

* Masking (UFLD): reconstructed = original for both formal rows. Without the target-junction/marking
  rule (ego-only mask, 109 frames) availability falls to 0.86-0.88 at 8.9 m and 0.29-0.51 at 25 m,
  and the legacy 640 px fail-aware MAE becomes 78-95 px (8.9 m) and 318-457 px (25 m): the mask, not
  the detector, dominates any penalty-based number.
* Failure treatment at 25 m (Clear -> Fog90): separated = availability 1.00 -> 0.57 with cond. error
  3.1 -> 4.9 cm; legacy 640 px imputation = 0.8 -> 278 px (restates availability); trivial-fallback
  (score failures as the x = 640 guess) = 3.1 -> 37 cm.
* Frame selection: 8.9 m on the 55 common frames vs all 88 changes cond. MAE by <= 0.13 px.

## 4. Clear-weather validity gate, consistent criteria (pilot clear, same frames for every method)

Detection: availability >= 0.90 (common rule: both boundaries in image, left < right). Accuracy:
conditional centre MAE below the x = 640 predictor on the same frames. Geometry (available outputs):
|bias| <= 10 % GT width, corr(pred, GT) > 0 for both boundaries, straddle >= 0.95, width MAE <= 15 % of
GT width, width CV <= 0.10.

| Frame set | Method | Avail. | Cond. MAE px (trivial same frames) | Width / GT px | corr L / R | Detection | Accuracy | Geometry | Gate |
|---|---|---|---|---|---|---|---|---|---|
| eligible 88 | UFLD-v2 | 1.000 | 4.57 (43.09) | 250 / 259 | 1.00 / 1.00 | pass | pass | pass | **pass** |
| eligible 88 | LSD | 1.000 | 16.7 (43.09) | 394 / 259 | 0.72 / 0.76 | pass | pass | fail (width MAE 135 px) | fail |
| eligible 88 | Hough | 1.000 (native 0.943) | 45.7 (43.09) | 381 / 259 | 0.63 / -0.21 | pass | fail | fail | fail |
| eligible 88 | Polynomial (saved) | 0.068 | 119.8 (10.6) | 265 / 259 | n = 6 | fail | fail | - | fail |
| unmasked 109 | UFLD-v2 | **0.853** | 4.63 (43.34) | 250 / 259 | 1.00 / 1.00 | **fail** | pass | pass | **fail** |
| unmasked 109 | Polynomial (saved) | 0.064 | 114.8 (15.4) | 259 / 259 | n = 7 | fail | fail | - | fail |

* The manuscript applied different rules to different methods: polynomials were rejected on the 640 px
  penalised MAE over 109 unmasked frames, while UFLD was accepted on conditional/masked error. Under
  that same penalised rule UFLD scores 97.9 px = 2.39x the trivial predictor on the unmasked frames.
* With one consistent rule on the eligible frames the outcome is unchanged (UFLD sole pass), but the
  reasons change: polynomial = output on only 6-7 % of frames and worse than trivial even when it
  answers; LSD = boundaries ~68 px outward on each side (width error 135 px) despite a near-zero
  centre bias; Hough = accuracy and geometry fail (right boundary anti-correlated).
* Trivial baseline: 40.92 px is the pilot's 109 unmasked frames; on the 88 eligible frames it is 43.09 px.

## 5. Manuscript numbers (kept as reference)

| Item | Manuscript | Recomputed (original definition) | v1 |
|---|---|---|---|
| Table 2 R_lane 8.9 m (0..90) | 1.00 1.00 1.00 1.00 0.99 0.97 0.95 | 1.000 1.000 1.000 1.000 0.995 0.974 0.955 | retired; availability 1.00 everywhere, cond. MAE 4.63 -> 4.90 px |
| near MAE (px) | 4.63 -> 4.90 | 4.633 -> 4.901 | same (no failures on eligible frames) |
| near / 25 m range (m) | 8.913 / 25.085 | 8.913 / 25.057 | 25.085 is the 3-frame (samples 103-105) mean |
| 25 m availability Fog30 / 75 / 90 (%) | 85.5 / 88.7 / 56.7 | 85.45 / 88.73 / 56.73 | same |
| 25 m cond. error (cm) | 3.1 -> 4.9 | 3.08 -> 4.90 | same |
| trivial predictor (px) | 40.92 | 40.92 (109 unmasked) | 43.09 on the 88 eligible frames |
| Hough corridor / GT width (px) | 386.17 / 258.62 | 386.17 / 258.62 | 381.3 / 258.6 on eligible frames |
| polynomial ratio to trivial | 13.89x, 14.82x | 14.815x (saved variant); **13.89x not recoverable** | replaced by availability 0.068 + conditional MAE |

## 6. The 13.89x polynomial claim

Not recoverable. Both polynomial scripts write to the same `results/lane_poly/`, and only one result
exists in every git ref (606.27 px -> 14.815x; the debug folder contains `*_mask.png`, written only by
`poly_lane_v2.py`, so the survivor is most likely v2). 125,716 saved lane numbers were searched for a
ratio of 13.89 +/- 0.005 to any trivial baseline: 496 coincidental hits, all lane coordinates, 0
error-type quantities. The value would need a penalised MAE of 568.4 px. **Recommendation: remove the
13.89x figure and the separate "Polynomial v1" row (or re-run v1 from images, which needs ~109 pilot
PNGs and OpenCV).** The polynomial rejection itself stands under consistent criteria.

## 7. Limitations

Post-hoc correction; single route and scene; only two formal distances (8.9, 25.1 m); exploratory
rows blocked for the marking criterion beyond the junction; classical methods exist only on the pilot
recording (trial-3 poses) and polynomial only in clear; UFLD saved only row-sampled boundaries, so no
denser distance curve or full corridor check is possible without re-inference; metres use depth/fx at
the row (as in the original 25 m analysis).
