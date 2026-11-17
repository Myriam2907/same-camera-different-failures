# STOP re-evaluation on the Ubuntu server: server_v1 and server_v2

Status: server_v2 is the accepted, corrected **development-scene** analysis. Its frame-eligibility
correction is **post-hoc** (motivated by server_v1). Nothing here is independent validation; no claim
of generalization beyond the single CARLA route/sign is made.

Machine: Ubuntu 24.04, 2x H200 NVL; conda env `scdf` (Python 3.12.16, numpy 2.1.3, pandas 2.2.3,
matplotlib 3.11.2, pytest 9.2.0). Inputs are the saved CSVs in `results/final/stop_*` and the pilot
`results/sign_{yolo,rfdetr}_iou/clear_drift_*`; no images, models or CARLA were used.

## Reproduction checks on the server

| Check | Result |
|---|---|
| `pytest continuation/tests` | 6 passed |
| `continuation/repro/tier_a.py --out results_continuation/tier_a_server` | 24/24, identical to the Windows run |
| `run_stop_reeval --stage inputs --run server_inputs_check` | parity pass; 215 input SHA-256 equal to Windows |

## server_v1 (frozen v1 protocol)

```bash
python -m continuation.stop_eval.run_stop_reeval --stage calibrate --run server_v1_calibration
python -m continuation.stop_eval.run_stop_reeval --stage all --run server_v1
python -m continuation.stop_eval.compare_detectors --run server_v1 --primary-op fpb_0.05
python -m continuation.stop_eval.sustained_truncation_sensitivity --run server_v1   # post-hoc
```

Calibration/evaluation separation: thresholds from the calibrate-only run equal those of the full run
(same calibration-input hashes); calibration code rejects evaluation rows.
Pilot caveat: the pilot recording has the same poses and GT boxes as clear trial 3 (max GT diff 0 px;
max-confidence correlation >= 0.998), so clear trial 3 is effectively in-sample.

**Defect found:** the "continuous" sustained range is anchored on the nearest evaluable frame. Some
recordings end with a GT box clipped by the right image border (down to 2 px wide); one unavoidable
miss in the last 2 m window (4 frames, 3/4 = 0.75 < 0.8) set the whole recording to 0 (trial 4 for both
deep detectors; HSV/Template in every trial). It also inflated the apparent persistence-filter cost (~8 m).

## server_v2 (post-hoc eligibility correction)

Rule (`continuation/stop_eval/eligibility.py`, frozen in `eligibility_v2_frozen.json` at
2026-11-17T20:06:14Z before any v2 run):

* Primary `gt_touches_border`: a frame is ineligible iff its GT box touches an image border
  (`x1<=0 or y1<=0 or x2>=1279 or y2>=719`, image 1280x720).
* Pre-declared sensitivity `gt_border_and_aspect`: ineligible iff touching a border AND w/h < 0.90.
* GT geometry only: no detector output, score, IoU or severity. Applied to all detectors, all
  severities, calibration and evaluation frames. Primary rule excludes 226/17,096 frames (right border
  only, 8.17-8.93 m, always the last 1-2 frames; identical poses across the 4 detectors x 7 severities;
  1 pilot frame per deep detector).
* Unchanged: `config.py` (hash-checked), 0.05 FP/frame primary budget, 2 m / 80 % sustained range, IoU 0.5.
  The manuscript parity gate is evaluated on the unfiltered data.

```bash
python -m continuation.stop_eval.run_stop_reeval_v2 --freeze
python -m continuation.stop_eval.run_stop_reeval_v2 --run server_v2 --rule gt_touches_border
python -m continuation.stop_eval.run_stop_reeval_v2 --run server_v2_sens_aspect --rule gt_border_and_aspect
python -m continuation.stop_eval.compare_versions --v1 server_v1 --v2 server_v2 \
    --v2-sens server_v2_sens_aspect --out server_v2_report
```

Side effect: removing one pilot frame changes the discrete 0.05 FP/frame budget (120 -> 119 frames;
6 -> 5 FP boxes), moving the primary thresholds YOLO 0.030 -> 0.034, RF-DETR 0.241 -> 0.292.
`v2@v1thr` (v2 frames at v1 thresholds) isolates the eligibility effect.

### Main results (mean over 5 trials; clear, fog15, 30, 45, 60, 75, 90)

| | coverage | FP boxes/trial | sustained 2 m/80 % (m) |
|---|---|---|---|
| YOLO, original 0.041 | .625 .567 .537 .604 .554 .519 .468 | 5.0-12.8 | 41.7 39.1 37.9 41.2 38.5 37.2 33.9 |
| RF-DETR, original 0.043 | .675 .657 .544 .823 .660 .582 .539 | 84-528 | 40.0 41.4 38.3 49.2 44.5 40.9 38.1 |
| YOLO, fpb 0.05 | .641 .584 .539 .609 .561 .522 .470 | 5.8-14.4 | 42.4 39.9 38.1 41.2 39.3 37.4 34.0 |
| RF-DETR, fpb 0.05 | .532 .517 .500 .529 .507 .481 .438 | 4.8-13.8 | 37.6 37.1 35.4 37.2 33.0 31.8 28.9 |

* At the manuscript thresholds the published direction reproduces: RF-DETR has higher coverage and
  longer sustained range in 6/7 conditions, at 7-106x the FP boxes.
* At a common 0.05 FP/frame budget calibrated on the pilot, YOLO has higher coverage and longer
  sustained range in every condition and in 35/35 paired trials. Identical conclusion for the
  sensitivity rule, for v2@v1thr, and for FP budgets 0.01/0.1 (28/28 cells over 4 sustained
  definitions x 7 severities; 26/28 at 0.5). At matched recall 0.7 RF-DETR is longer in 21/28 cells
  but with 15-16x YOLO's FP boxes.
* The RF-DETR Fog45 rebound (recall .823) is a low-threshold effect; at fpb 0.05 it is .529 (clear .532).
* Persistence filter (2 m, >= 2 hits): removes 50-83 % of FPs, costs 2-5 TP frames and ~0.3-1 m of
  sustained range; ranking unchanged.

### Limitations

Post-hoc correction; single development scene (one route, one sign; 5 lateral-phase trials that are
not independent; pilot duplicates clear trial 3 poses); calibration in clear only and the FP budget
does not transfer to fog (0.05-0.12 FP/frame in fog); FPs scored only on sign-visible frames;
classical detectors not sweepable; min-max over trials only; the continuous sustained-range
definition still treats any near-field failure as fatal (correct for Template's genuine 5-10 m misses).

## Output locations (on the server, not committed)

`results_continuation/stop_reeval/{server_inputs_check, server_v1_calibration, server_v1,
server_v1_analysis, server_v1_truncation_sensitivity, server_v2, server_v2_sens_aspect,
server_v2_report}/` and `results_continuation/tier_a_server/`. Figures are PNG (an LFS pattern) and
are deliberately not committed while git-lfs is unavailable on the server.
