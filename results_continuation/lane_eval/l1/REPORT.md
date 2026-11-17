# L1: multi-distance UFLD-v2 lane evaluation (35 recordings, 9-25 m)

**Status.** Development scene only (one CARLA route; 5 lateral-phase trials, not independent). Inference in the new,
validated environment (torch 2.11.0+cu128, checkpoint SHA-256 9566...f967). **Not an exact cross-environment
reproduction of v1**: the original strict S3 FAILED (l1_smoke_r2); the revised post-hoc protocol PASSED (l1_revalidation).
Protocol frozen 2026-11-17T21:51:23Z (protocol_frozen.json) before inference.

## Validation
* Frames: 3,045 (35 recordings x samples 51-137): real PNGs, SHA-256 = LFS OID, 1280x720 (frames_verification/).
* Completeness: 54,810/54,810 frame x row cells; 0 eligible cells not run.
* Determinism: two independent passes bit-identical (logits SHA-256, decoded cells, 876,960 anchor rows); 348/348 cells
  identical to the revalidation run.
* Paired consistency: same eligible frames and identical GT at every fog level; common set = samples 51-105 (55/trial).
* v1 cross-check at 8.9 m (87 shared frames; v1 also had sample 138) and 25.1 m (55): 4,970 cells; 7 availability-flag
  and 9 missing-value differences; coordinates median 0.006, P99 0.033, max 6.05 px; all 31 differing cells carry a
  recorded decoder near tie. Availability: 504 identical; 410 Fog30 -0.7 pp (2/275 frames), Fog90 +1.1 pp (3/275).
  Conditional error change <= 0.09 cm. Conclusions unchanged.

## Investigated anomalies (not processing errors)
1. Anchor sharing: rows 415/417/420 all interpolate between UFLD anchors k19-k20 and rows 410/412 between k18-k19, so
   their availability is identical frame by frame. Beyond ~19 m the grid has three independent availability levels:
   ~19-20 m, ~21-23 m, ~24-25 m. Reliable range is quantised accordingly.
2. Fog45 > Fog30 availability at 24-25 m (100 % vs 85 %) in all 5 trials on identical frames: the known Fog30
   histogram-exposure effect (manuscript Sec. 5.6/6); not interpreted causally here.
3. Conditional error falls with distance (6.3 cm at 9 m -> ~3 cm at 23 m): out to ~17 m bias = MAE, i.e. a constant
   rightward offset of the predicted centre relative to the CARLA centreline, shrinking with distance; scatter is small
   (P90 <= 8.4 cm everywhere).
4. 25 m failures are right-boundary losses (139 right missing, 52 both, 0 left only).

## Main results (primary: common 55 frames/trial, mean of 5 trials)
Availability (%) - identical to correctness for tau = 0.15/0.30/0.50 m (every available output is geometrically valid
and within 0.15 m of the GT centre):

| m | Clear | 15 | 30 | 45 | 60 | 75 | 90 |
|---|---|---|---|---|---|---|---|
| 9-17 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| 19 | 100 | 100 | 100 | 100 | 100 | 100 | 99.3 |
| 21 / 23 | 100 | 100 | 98.5 | 100 | 100 | 98.9 | 86.9 |
| 25 | 100 | 99.6 | 84.7 | 100 | 99.6 | 88.7 | 57.8 |

Reliable range (tau 0.30 m, primary 13-row grid; 25 m = grid ceiling, right-censored):
q = 0.90: Clear/Fog15/Fog45/Fog60 >= 25 m; Fog30 23 m; Fog75 23 m (trials 23-25); Fog90 19 m (20 m on the 17-row grid).
q = 0.80: >= 25 m except Fog90 23 m. q = 0.95: as q = 0.90. Same for tau 0.15/0.50 and the all-eligible frame set.

Conditional centre error (cm): 6.3-6.8 at 9 m, 4.2-5.2 at 15 m, 3.1-4.8 at 25 m; fog adds <= 1.7 cm at any distance.
Near-tie rate: 2-7 % of cells up to 19 m; rises to 9-15 % at 21-25 m in Fog75-90.

## Interpretation
* Fog does not degrade UFLD-v2 geometric accuracy on this scene; it shortens the lane polyline. Every failure is a
  missing (mostly right) boundary at the far end, never a wrong corridor.
* The v1 two-row result ("reliable only to 8.9 m at Fog30/75/90") was a resolution artefact: with the dense grid the
  reliable range drops from >= 25 m to 23 m (Fog30, Fog75) and 19-20 m (Fog90). The manuscript's message that the
  measurement range changes the conclusion holds, but the loss is confined to the last ~2-6 m below 25 m.
* The Fog30 dip and Fog45 recovery recur at 21-25 m, consistent with the exposure effect seen for STOP and the monitor.

## Limitations
Single route/scene; trials not independent; 25 m is the grid ceiling (ranges right-censored); UFLD anchor spacing
limits resolution beyond ~19 m (3 independent levels); lane slots 1/2 assumed ego (all outputs geometrically valid);
conditional error is relative to the CARLA centreline and includes a systematic offset; near ties (up to 15 % at
25 m Fog90) make far-row cells sensitive to numerical differences; new environment is the reference (not exact v1).

## Files
inference/pass_{1,2}/ (per_frame_grid_predictions.csv, anchors_all_lanes.csv.gz: 4 lanes x 72 anchors with p_exist,
valid, argmax, margin, x; logits_sha256.csv), analysis/ (summary_common55.csv, summary_all_eligible.csv,
per_trial_*.csv, per_frame_cells.csv.gz, reliable_range.csv, v1_comparison_*.csv, anomaly_scan.csv, validation.json),
analysis/figures/ (availability, correctness, conditional error, near-tie heatmaps; reliable range; PNG + PDF + CSV).
