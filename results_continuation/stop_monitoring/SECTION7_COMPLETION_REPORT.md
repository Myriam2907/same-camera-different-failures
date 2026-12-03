# Section 7: monitor evaluation, completion report

Date 2026-11-19. Development route only (35 recordings, 5 lateral-phase trials, not independent).
**DEV-FROZEN (M0)** + **DEV-POSTHOC** (extensions). Frozen M0 code imported unmodified (labels, LOO-by-trial
clear-weather calibration, distance bands, support rule ≥ 30/30, AUROC/AUPRC, risk-coverage, alert budgets). No
retraining, no frozen output modified, no commit or push.

Code: `continuation/stop_monitoring/` (+ `monitoring_ext/`, `fourier_ablation/` from Phase 2b).
Outputs: `results_continuation/stop_monitoring/` (`features_{yolo,rfdetr}`, `eval_run_3/4`, `report/`) and
`monitoring/m0_ext/`.

## 1. Plan §7 requirements: status

| Requirement | Status | Where |
|---|---|---|
| Join predictions, image measures, GT by recording and frame IDs | done | M0 `labels.csv`; all score tables keyed by (severity, trial, sample_id) |
| Separate failure labels (lane at distance; missed STOP; incorrect STOP) | done; incorrect STOP additionally split into **ego-irrelevant real signage** vs **background** (post-hoc) | §3 |
| Evaluation unit stated | frame-level; lane per distance row; STOP per frame within distance band | M0 protocol |
| Image-only family (contrast, gradient, NR-IQA, fog proxy) | done: contrast, gradient, Laplacian, saturation, dark channel, Fourier (+4 ablation variants), **NIQE, BRISQUE** | m0_ext, here |
| Model-dependent family incl. a published uncertainty/novelty method | done: lane MSP, energy, Mahalanobis (UFLD); **STOP Mahalanobis (Lee 2018) and energy (Liu 2020, adapted) for YOLO and RF-DETR**; STOP MSP = max confidence | here |
| Task-specific family | done: lane width instability; STOP track loss, unsupported boxes | M0 |
| No-output handling defined | done (table in `docs/phase2b_completion_report.md`); new STOP scores are defined on every frame (top STOP-scoring anchor/query always exists) | — |
| Paired-clear Fourier as reference-assisted diagnostic | done | m0_ext |
| Calibration information documented | done: clear frames of the other 4 trials only (LOO); thresholds = clear (1 − α) quantile | — |
| AUROC, PR, prevalence, undefined metrics | done; unsupported strata listed (`report/unsupported_strata.csv`) | — |
| Missed failures at fixed alert budget; unnecessary alerts | done (α = 0.01/0.05/0.10) | `report/alerts_alpha005.csv` |
| Equal-coverage rejection comparison (risk-coverage) | done | `riskcov.csv`, `report/risk_coverage_stop.png`, m0_ext figures |
| Sign filtering: true detections removed, range change | done (persistence filter, STOP v2) | `docs/stop_reeval_server_v2.md` |
| By distance and fog, not only pooled | done (band, fog, fog × band) | — |
| Examples of missed failures | done | `monitoring/m0_ext/report/figures/missed_failure_examples.png` |
| Comparison across functioning lane models | lane failure labels exist only for UFLD on this route (CLRNet/LaneATT have no far failures, §5), so a monitor comparison for them is **undefined** | §5 report |

## 2. STOP published uncertainty baselines: validity audit
- **YOLO26s:** re-run with the original `predict` settings (imgsz 1280, conf floor 0.001, NMS IoU 0.7, class 11,
  max_det 50) reproduces the frozen labels on **3,045/3,045 frames** (miss and spurious).
- **RF-DETR-L:** RF-DETR-L at 704 reproduces misses **3,045/3,045** and spurious **3,041/3,045**. The checkpoint
  resolved by the package is `rf-detr-large-2026.pth` (MD5-validated). Its top boxes match the frozen raw boxes to
  ≤ 0.1 px and confidence difference ≤ 1.5e-3; the low-confidence tail reorders.
  - The original package version is unrecorded.
  - The legacy `rf-detr-large.pth` cannot run at 704 (block size 56), so it cannot have produced the frozen output.
- **Hooks:** logits are taken where the detector computes its scores.
  - sigmoid(top STOP logit) equals the top STOP box confidence wherever the top STOP anchor or query yields a STOP
    box.
  - Exceptions are explained by post-processing. YOLO (197 frames, all < 0.02 confidence): its NMS keeps a box only
    if STOP is the anchor's arg-max class. RF-DETR (2 frames): class-agnostic top-300 query selection.
- **Bug found and fixed:** the first RF-DETR feature hook captured the positional encoding, which is constant across
  frames. Kept as `features_rfdetr_INVALID_posenc_hook` with `eval_run_1/2_SUPERSEDED`. The fixed hook (last
  backbone feature map, 256-D, 0 constant dimensions) is used in `eval_run_3/4`. Runs 3 and 4 are identical, and
  M0's 966 STOP metric rows are reproduced exactly (1e-16).
- **Scores implemented:**
  - `stop_maha`: Lee et al. 2018, single Gaussian over global-average-pooled backbone features; Ledoit-Wolf
    shrinkage; LOO clear calibration.
  - `stop_energy_top`: Liu et al. 2020 energy −logsumexp of all class logits for the top STOP-scoring anchor/query.
    This is an **adaptation** to detectors; the original is defined for softmax classifiers, and these heads are
    sigmoid.
- **Not implemented (justified):**
  - MC-Dropout / dropout sampling: needs stochastic dropout at inference and repeated passes; neither detector is
    trained or validated for it, and enabling dropout would change the model.
  - MetaDetect / learned introspection (Rahman 2019): requires training on failure labels; plan §9 decision (no
    learned monitor on one route).

## 3. Incorrect-STOP labels: ego-irrelevant signage vs background (post-hoc)

Frozen spurious label = an accepted box (fpb-0.05 threshold) with IoU < 0.1 to GT. It was split using the frozen saved
boxes and the location rule validated visually in `stop_gt_check/` (x_c < 300, y_c 300-385, sample ≥ 118 → rear of a
cross-street STOP sign or a yield sign). The split reproduces M0 spurious labels exactly.

| Detector | Spurious frames | of which signage | background |
|---|---|---|---|
| YOLO | 211 | 194 (92 %) | 25 (**below support**; no supported stratum) |
| RF-DETR | 266 | 213 (80 %) | 60 (pooled + 25-40 m band supported only) |

(A frame can contain both.)

## 4. Results (AUROC; supported strata only; prevalence and counts in `report/`)

**Missed STOP**

| Monitor | YOLO 25-40 m (prev. 0.09) | YOLO fog × band median (2 strata) | RF-DETR 25-40 m (0.24) | RF-DETR fog × band median (4) |
|---|---|---|---|---|
| contrast (image) | 0.88 | 0.96 | 0.68 | 0.82 |
| Fourier O pooled (image) | 0.93 | 0.67 | 0.78 | 0.85 |
| NIQE (image) | 0.75 | 0.54 | 0.63 | 0.49 |
| BRISQUE (image) | 0.31 | 0.44 | 0.45 | 0.71 |
| max confidence = MSP (decision variable) | 1.00 | 1.00 | 1.00 | 1.00 |
| **energy top (new)** | 0.95 | 0.93 | 0.99 | 1.00 |
| **Mahalanobis (new)** | 0.89 | 0.68 | 0.66 | 0.56 |
| track loss (task) | 0.57 | 0.56 | 0.60 | 0.63 |
| distance oracle | 0.91 | 0.98 | 0.92 | 0.93 |

Within a fog level the fog oracle is uninformative (0.50).

**Incorrect STOP (pooled; bands in `report/`)**

| Monitor | YOLO signage (194) | RF-DETR signage (213) | RF-DETR background (60) |
|---|---|---|---|
| contrast | 0.85 (bands 0.65 / 0.73) | 0.82 (0.72 / 0.59) | 0.37 |
| Fourier O pooled | 0.41 | 0.34 | 0.31 |
| max confidence | 0.15 | 0.38 | 0.29 |
| energy top (new) | 0.16 | 0.37 | 0.32 |
| Mahalanobis (new) | 0.62 | 0.61 | 0.32 |
| confidence gap (top1 − top2) | 0.79 | 0.99 | 0.68 |
| candidate count | 0.64 | 0.91 | 0.75 |
| unsupported box (task) | 0.65 | 0.66 | 0.54 |
| distance oracle | 0.65 (band 15-25: 0.91) | 0.55 (band 15-25: 0.97) | 0.65 |

**Alert budget (α = 0.05, clear-calibrated)**
- Image-only (contrast, Fourier) and both Mahalanobis scores alarm on **83-87 % of non-failure frames**: they are
  fog detectors.
- Energy and max confidence stay near budget (false-alarm rate 4-20 %) but miss 63-98 % of failures.
- NIQE: 56-59 % false alarms. BRISQUE: 3-5 % false alarms, missing ≥ 90 %.

## 5. Interpretation (development route; exploratory multiplicity: ~35 scores × 8 targets)
1. **Missed STOP signs are absences of a confident STOP output.** MSP, energy and confidence-gap scores separate them
   almost perfectly (decision-coupled). Independent signals do not beat the distance oracle within bands:
   - Mahalanobis on detector features: 0.56-0.89;
   - image-only: 0.49-0.96, unstable across strata, and alarming on most foggy frames at a fixed budget.
2. **"Incorrect STOP" is mostly real, ego-irrelevant signage** (rear STOP plate, yield sign) at 10-16 m near the
   junction.
   - Its high pooled image-only AUROC is location confounding (distance oracle 0.91-0.97 in the 15-25 m band).
   - Confidence gap / candidate count detect it because a second competing box is part of the definition
     (decision-coupled).
   - Background false detections (RF-DETR, n = 60) are predicted by no image-only score (≤ 0.37); the candidate count
     is best (0.75).
3. **The same warning means different things by task and by failure type:** e.g. Fourier 0.79 for RF-DETR misses vs
   0.31-0.34 for its spurious boxes.
4. **Model-dependent ≠ independent.** The published novelty score (Mahalanobis) is model-dependent yet behaves like an
   image-level fog detector. The published uncertainty score (energy) is near-equivalent to the decision variable.

## 6. Unsupported or undefined comparisons
- Unsupported strata (< 30 failures or < 30 non-failures): miss YOLO 28, miss RF-DETR 27, spurious YOLO 33,
  spurious RF-DETR 30, signage 33 / 32, background 40 / 38 (all listed with counts in `report/unsupported_strata.csv`).
- YOLO background-spurious: no supported stratum (25 failures).
- STOP misses < 25 m: no failures (undefined). RF-DETR 40-55 m: all frames fail (undefined).
- False alarms on sign-free frames: not scorable (no boxes saved there).
- CLRNet/LaneATT lane monitors: undefined (no failures on this route).
- MC-Dropout and learned introspection: not run (§2).

## 7. Limitations
Single route and junction; the signage split is location-based (visually validated, not box-by-box); the RF-DETR
package version differs from the original (same checkpoint behaviour verified on all frames); energy adapted to
sigmoid detectors; trials not independent (trial min-max in `trialvar.csv`); all extensions post-hoc.
