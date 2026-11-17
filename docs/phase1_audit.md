# Phase 1 Audit: Same Camera, Different Failures

Audit date: 2026-11-17. Scope: manuscript *Same Camera, Different Failures* (PDF), `final plan.pdf`,
and the repository snapshot. All checks were read-only.

Labels: **[V]** verified directly against files or by recomputation · **[A]** assumption/inference ·
**[?]** cannot be determined from available material.

> **Status update (Phase 2 start, same day).** The audit was performed on an extracted GitHub ZIP, in which
> every LFS file was a pointer. The repository was then cloned
> (`https://github.com/Myriam2907/same-camera-different-failures`, branch `final-recovered-2026-11-15`, tree
> identical to `main`). A targeted `git lfs pull` confirmed the real LFS objects **are** downloadable:
> 362 recording PNGs decoded (1280×720) and `yolo26s.pt` matches its LFS SHA-256. The ZIP and clone are the
> same snapshot (all text differences are CRLF conversion only). Points in §4 about missing images and
> checkpoints therefore describe the ZIP, not the remote. The UFLD-v2 repo/weights, `opencv-python`,
> `ultralytics`, `rfdetr` and the CARLA API remain absent locally. Tier A reproduction passed (24/24); see
> `continuation/README.md`.

## 0. Summary

1. **The saved results support every manuscript number checked [V].** Tables 2–6, the Fourier threshold, the
   25 m lane numbers and the "7–103×" FP ratio match the CSVs in `results/final/`. Per-trial values for all
   four STOP detectors were re-derived from the per-frame/raw-box CSVs and match exactly.
2. **The ZIP copy could not rerun any image-based step [V]:** no `.git`, so every PNG/JPG (24,100 files),
   `yolo26s.pt` and the five `.zip` files were LFS pointers. (Resolved by cloning; see status update.)
3. **Predictions survive as CSV [V]:** frame metadata, ground truth, per-frame outputs and raw boxes with
   confidences. Much of plan §3/§6/§7 needs no re-inference.
4. **Four evaluation issues could change conclusions [V]** (section 5): (a) deep-detector threshold
   calibration is blind to extra boxes; (b) D(s) depends on isolated far detections; (c) the paper describes
   the Fourier normalisation differently from the code; (d) the Fog30 brightness peak persists under fixed
   manual exposure.

## 1. Implemented, run and reported

| Component | Implemented | Ran (evidence) | In paper |
|---|---|---|---|
| 35 frozen-pose fog recordings | `carla/collect_data.py`, `run_final_fog_sweep.sh` | [V] 35 `frames.csv` × 181 rows, 35 logs in `logs/final_fog_sweep/` | §3 |
| Pose matching across fog | collector | [V] ego pose, sign box and `lane_gt_x` identical (max diff 0) for 6 fogs × 5 trials | §3 |
| HSV / Template STOP | `sign/hsv_stop.py`, `sign/template_stop.py`, `final_hsv_trials.py`, `final_template_trials.py` | [V] per-frame CSVs for all 35 runs | Tables 2–4 |
| YOLO26s / RF-DETR-L STOP | `sign/{yolo,rfdetr}_stop.py`, `final_deep_stop_trials.py`, `recover_final_{yolo,rfdetr}.py` | [V] `*_frames.csv` + `*_raw_boxes.csv` for all 35 runs | Tables 2–4, Fig. 5 |
| Deep threshold calibration | `calibrate_deep_stop_v2.py` | [V] `results/sign_*_iou_calibrated_v2/` | §4.2 |
| UFLD-v2 lane, y=504 | `ufld_final_trials.py`, `final_lane_mask_and_reliability.py` | [V] `results/final/lane_ufld/`, `results/final/lane/` | Table 2, §5.5 |
| Lane range control | `final_ufld_range_trials.py`, `analysis/split_lane_range_metrics.py` | [V] `results/final/lane_ufld_range/` | §5.5, Fig. 6 |
| Lane validity gate | `lane_clear_boundary_compare_v2.py`, `lane_constant640_guard.py`, `lane/*.py` | [V] `results/lane_clear_boundary_comparison.csv`, `results/lane_constant640_guard.csv` | Table 1 |
| Fourier monitor | `monitor/spectrum.py` | [V] `results/final/fourier_monitor/` (log shows `/home/cpsslab/...`) | §2, §5.6 |
| 20–26 m local audit | `analysis/audit_local_image_magnitude.py`, `analysis/make_trustworthiness_figures.py` | [V] | Table 5, Fig. 7 |
| Manual exposure | `carla/collect_data_manualexp.py`, `analysis/run_hsv_manual_exposure.py`, `analysis/compare_auto_manual_exposure.py` | [V] 15 recordings, `stop_hsv_manualexp/`, `manual_exposure_control/` | Table 6, §6 |
| Same-frame check | `analysis/compare_same_frames_25m_intersection.py` | [V] `results/final/same_frame_25m/` | §5.6 |
| Paper figures | `make_paper_figures_v2.py` (repo root), `analysis/extract_paper_detector_examples.py` | [V] PDFs present in `paper_figures_v2/` | Figs. 1–8 |
| Rain, low light, learned monitor | not implemented | — | future work (optional per plan) |

## 2. Paper result → script → saved output

| Paper item | Script | Saved output | Check |
|---|---|---|---|
| Table 1 | `lane_clear_boundary_compare_v2.py`, `lane_constant640_guard.py` | `results/lane_clear_boundary_comparison.csv`, `results/lane_constant640_guard.csv` | [V] 386.17 / 40.92 px; source of 258.62, 13.89×, 14.82× not traced |
| Table 2 HSV/Template | `final_{hsv,template}_trials.py` | `results/final/stop_{hsv,template}/final_summary.csv` | [V] |
| Table 2 YOLO/RF-DETR | `recover_final_{yolo,rfdetr}.py` | `results/final/stop_{yolo,rfdetr}/final_summary.csv` | [V] |
| Table 2 lane | `ufld_final_trials.py`, `final_lane_mask_and_reliability.py` | `results/final/lane/ufld_final_summary.csv` | [V] |
| Table 3 | as Table 2 | `final_summary.csv` (`correct_detection_rate_mean_pct`) | [V] |
| Table 4 | as Table 2 | `final_summary.csv` + `*_raw_boxes.csv` | [V] re-derived from raw boxes |
| §5.5 25.1 m | `final_ufld_range_trials.py` | `results/final/lane_ufld_range/final_summary.csv` | [V] |
| Table 5, Fig. 7a | `analysis/audit_local_image_magnitude.py` | `results/final/local_magnitude_audit/summary.csv` | [V] |
| μ0, σ0, alert, Fig. 8 | `monitor/spectrum.py`, `analysis/make_trustworthiness_figures.py` | `fourier_monitor/threshold.csv`, `severity_summary.csv`, `figures_trustworthiness/fourier_20_26m_summary.csv` | [V] |
| Table 6 | `analysis/run_hsv_manual_exposure.py`, `analysis/compare_auto_manual_exposure.py` | `stop_hsv_manualexp/manual_summary.csv`, `manual_exposure_control/` | [V] |
| Same-frame check | `analysis/compare_same_frames_25m_intersection.py` | `results/final/same_frame_25m/` | [V] reproduced by Tier A |
| Figs. 2–8 | `make_paper_figures_v2.py`, `analysis/extract_paper_detector_examples.py` | `results/final/paper_figures_v2/`, `paper_detector_examples/` | Figs. 2 and 4 need PNG frames |

Provenance [V]: `final_deep_stop_trials.py` writes `false_positive_mean`; the saved deep summaries contain
`false_positive_frames_mean` / `false_positive_boxes_mean`, which only `recover_final_*.py` produce. The
published deep numbers came from the recovery scripts operating on saved per-frame CSVs.

## 3. Discrepancies against the final plan

* Path: `analysis/make_paper_figures_v2.py` is at the repo root. All other listed paths exist.
* §1: `README.md` is empty; no environment/requirements file.
* §3: raw boxes with scores exist (YOLO floor 0.001, RF-DETR effective floor ≈0.01–0.02). No PR curves,
  FP-budget comparison, sustained range or persistence analysis yet. HSV/Template saved only one candidate
  per frame, so their PR curves need image reruns.
* §4: lane outputs saved only at five rows (y = 504, 410, 402, 396, 391); full boundaries not saved; no
  corridor-correctness metric; 30–40 m rows marked `INSUFFICIENT_COVERAGE`.
* §5: CLRNet / CondLaneNet not started. §6: no Fourier ablations. §7: no joined monitor/failure table.
  §8: collector hard-wired to `data/routes/stop3_route.csv`. §2: no related-work table.

## 4. Dependencies, data and paths

| Item | Status |
|---|---|
| Recording PNGs, `yolo26s.pt` | Pointers in ZIP [V]; real objects on the remote [V] |
| RF-DETR-L weights | downloaded by `RFDETRLarge()`; package version unpinned |
| UFLD-v2 + `culane_res18.pth` | missing; hard-coded `Path.home()/"Ultra-Fast-Lane-Detection-v2"` in `ufld_final_trials.py:45`, `final_ufld_range_trials.py:20` |
| CARLA 0.9.16 | needed only for collection and lane mask/geometry scripts; masks are saved |
| Local Python | 3.12 with numpy/pandas/torch-cu121; missing `opencv-python`, `ultralytics`, `rfdetr`; GPU RTX 4060 8 GB; originals used 3.10/3.11 |
| Machine paths | `run_final_fog_sweep.sh` assumes `~/same-camera-different-failures`, conda env `carla` |

Further notes [V]: the repo's `carla/` folder shadows the CARLA API name; runners write directly into
`results/final/...` (re-execution must be sandboxed); `final_deep_stop_trials.py` sets thresholds by
name-matching monkeypatch and assigns trial labels by row position. The saved boxes respect 0.041/0.043
exactly, so published runs were unaffected.

## 5. Scientific and evaluation issues

**Verified, could change conclusions**

1. **Deep threshold calibration is blind to extra boxes [V].** Thresholds were chosen on the pilot clear
   recording `stop3_clear_0_drift_0p75`, restricted to ≤40 m (68 frames). Every threshold from 0.001 to
   0.041 (YOLO) / 0.043 (RF-DETR) gives F1 = 1.0 there, and the highest tied value was kept. Precision is
   frame-level, so additional boxes on a correctly detected frame are free. All-frame calibration would give
   0.012 / 0.085; at 0.085 RF-DETR's clear FP boxes fall from 294 to 90
   (`results/deep_stop_calibration_scope_comparison.csv`). The manuscript's statement that the FP gap
   "reflects the detectors themselves rather than an asymmetric choice of operating point" is procedurally
   true but the magnitude is operating-point dependent. The pilot shares the evaluation route (development data).
2. **D(s) is set by isolated far detections [V].** YOLO clear first detections are ≈62 m in trials 1/3/4/5
   but 41.8 m in trial 2, yet all five sustain detection only from ≈42 m. RF-DETR's Fog45 rebound shrinks
   under a sustained definition (≈62 m → 49–53 m). Template Fog75/Fog90 R rests on a single correct frame.
3. **Fourier description ≠ code [V].** The paper says the radial profile is normalised to unit sum; the code
   normalises the 2-D log-power before radial averaging and skips a second normalisation, and keeps the DC
   bin. The monitor needs a paired clear image at the same pose (reference-assisted diagnostic).
4. **Fog30 brightness peak persists under manual exposure [V].** Histogram: 66 → 98 (Fog30) → 59 (Fog45).
   Manual (ISO 100): 110 → 151 (Fog30, +37 %) → 111. Histogram exposure alone does not explain the peak;
   CARLA fog rendering is a likely contributor [A].
5. **FP accounting inconsistent and incomplete [V].** Classical FP = per-frame flag on one output; deep FP =
   box count. All methods score FPs only on the 120 GT frames; e.g. HSV fires on ≈28 sign-free frames per
   clear trial, never scored. Deep raw boxes were not saved for sign-free frames.
6. **Effective sample size ≈ 1 scene [V].** Trials differ only in lateral phase (−8°, −4°, 0°, 4°, 8°).

**Checked and sound [V]:** the lane mask derives only from the CARLA map (all 21 exclusions are
`TARGET_JUNCTION`); it removes all 15 UFLD clear-weather failures, so near-range 100 % availability is
conditional on it. Lane "success" requires both boundaries with left < right; no accuracy gate.

**Needs images [?]:** whether RF-DETR's clustered near-horizon FPs (cx≈645, cy≈340) are unlabeled real signs;
GT box tightness (boxes wider than tall at range suggest projected 3-D extents); timing of "pre-registration"
files (ZIP reset timestamps).

## 6. Minimal reproduction test

* **Tier A** (CSV only): original recovery and analysis scripts run byte-identical in a mirror sandbox;
  independent re-derivation of the summaries whose runners need images. **Passed 24/24** (see
  `results_continuation/tier_a/tier_a_comparison.csv`).
* **Tier B** (needs images + one model): HSV on `stop3_fog_30_drift_0p75_trial_1` → compare per-frame CSV
  exactly; YOLO on the same recording → match raw boxes (IoU > 0.9, |Δconf| < 1e-3); UFLD at y=504.

## 7. Prioritised roadmap

| P | Task | Images? | Plan § |
|---|---|---|---|
| 0 | Restore repo + LFS, branch, environment file, README | — | 1 |
| 1 | Tier A; configurable paths; sandboxed outputs | No | 1 |
| 2 | STOP re-evaluation from saved raw boxes | No (classical PR yes) | 3 |
| 3 | Fourier ablations + brightness transforms; reanalyse manual exposure first | Yes | 6 |
| 4 | Monitor-vs-failure table, AUROC, risk–coverage | Partly | 7 |
| 5 | UFLD rerun saving full boundaries → distance curves | Yes + UFLD | 4 |
| 6 | CLRNet / CondLaneNet feasibility | Yes | 5 |
| 7 | Literature table and contribution statement | No | 2 |
| 8 | Independent scenes | CARLA | 8 |
| 9 | Manuscript revision: §4 rewritten as paragraphs justifying each method and its calibration; fewer bullets throughout; fog-focused framing; corrected Fourier description | — | 10 |
