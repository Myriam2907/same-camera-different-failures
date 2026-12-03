# Phase 2b completion report: preservation, §2 literature, §6 Fourier, §7 monitoring gaps, §5 feasibility

Date 2026-11-18, server `<server>`, branch `continuation/phase2` (no commit, no push).
All new analyses are **POST-HOC and exploratory** on the development route. No frozen output, threshold, split or
monitor definition was changed. No GPU was used (UFLD re-run on CPU). Frozen M1-Lane remains `STOPPED_GATE_FAIL`.

## Phase A: preservation (VERIFIED)
- Server: `~/Do_with_collected_data/archives/scdf_continuation_20261118/scdf_continuation_20261118.tar.gz`
  (153.6 MB, SHA-256 `cc635fe7975c31c0e69ddc7e507d84dfdfdc26c4d98f3482c6f7b350f6ee8fd7`).
- Local copy: `C:\UTA\Courses\Fall2026\Computer vision\project\archives\` (`sha256sum -c` OK).
- Contents (1,855 files):
  - `results_continuation/` reports, tables, figures, manifests, configs and logs, with no rendered images;
  - `continuation/` and `docs/`;
  - a git bundle of the 11 continuation commits (verified);
  - conda/pip exports of `scdf`, `scdf-ufld`, `scdf-carla`;
  - `MANIFEST.sha256`, checked after extraction: all 1,855 files match;
  - `excluded_files_size_path.tsv` (16,863 render/frame PNGs and regenerable diff maps; render hashes stay in the
    M1 manifests).
- The archive was built before the Phase C outputs, so a refresh is needed to include them.

## Phase B: §2 literature (DONE, citation-verified): `docs/related_work_section2.md`
- 27 candidate references verified via DOI, arXiv or proceedings; 8 closest-work additions; 4 corrections (Rahman
  survey authors, Yatbaz year/authors, UFLD-v2 year, Michaelis is a preprint). One unverifiable paper was excluded.
- No verified paper answers the central question. The closest designs are single-task (image quality for
  detection: Venkataramanan 2022, Kong 2019, Zhang & Eskandarian 2023) or single end-to-end steering
  (SelfOracle/ThirdEye/Grewal 2024).
- The document contains the comparison table, a revised contribution statement and the baseline list. Limitation:
  comparison cells come from abstracts only; check them against full texts before submission.

## Phase C: §6 Fourier ablation (DONE on samples 51-137): `results_continuation/fourier_ablation/`
Code: `continuation/fourier_ablation/fourier_ablation.py`.

**Reproduction (PASS)** (`reproduction_check.json`):
- O reproduces the frozen `monitor/spectrum.py` distances at all 3,045 positions (max relative difference 1e-13).
- The frozen 20-26 m window matches exactly.
- M0's pooled spectral score is reproduced to 1e-16.

**Constraint:** only samples 51-137 have real PNGs for 34 of 35 recordings on the server (the rest are LFS pointers,
not pulled, to keep `data/` untouched). Position-level results are exact. Trial aggregates and μ0+3σ0 use 87 of 181
positions: the threshold is 2.771e-6 here vs 2.807e-6 saved.

| Variant (one change from O) | Spearman vs O | Fog30 > Fog45 (full / 20-26 m) | Notes |
|---|---|---|---|
| O original (normalise 2-D log-power, then radial mean) | 1 | 5/5 / 5/5 | reproduced |
| A1 mean subtraction | 0.9999 | 5/5 / 5/5 | indistinguishable from O |
| A2 DC removal | 0.9999 | 5/5 / 5/5 | identical to A1: the DC term carries no weight after log1p and normalisation over ~400k bins |
| A3 no log | 0.88 | 5/5 / 5/5 | dominated by low frequencies; distance about 250× clear; reacts strongly to offset/gamma |
| A4 paper-described order (normalise after radial mean) | 0.994 | 5/5 / 5/5 | the paper/code discrepancy does not change conclusions, but the text must be corrected |

**Brightness sensitivity** (8-bit transforms of clear frames, clipping recorded; `brightness_sensitivity_*.csv`,
`figures/brightness_sensitivity.png`):
- A per-frame gain matching each frame's Fog30 brightness (×1.36-1.43, 5-7 % of pixels clipped at 255) raises O from
  0.14 to 0.33 of the Fog30 distance. Brightness and clipping alone therefore produce about 22 % of the clear→Fog30
  increase.
- The Fog30-Fog45 gap is about 7 % of the Fog30 distance, so a brightness effect of this size is large enough to
  explain the Fog30 peak. It is not proven to: an 8-bit post-hoc gain is not CARLA's exposure pipeline.
- O also rises when images are darkened (gain 0.5 → 0.52 of Fog30), so the score is not fog-directional.

**Exposure statement:** the existing manual-exposure data already show the Fog30 brightness peak persists under
fixed ISO (phase1 audit §5.4). The ablation shows the Fog30 anomaly survives every formulation change, so it is in
the images, not in the score. Brightness is a sufficient-size candidate cause; isolating it would need a matched
fixed-exposure fog sweep (optional per the plan unless a causal claim is made).

**Task-failure detection of the variants:** see the table below (the `four_*` rows).

## Phase C: §7 gaps (DONE for lane; partial for STOP): `results_continuation/monitoring/m0_ext/`
- Code: `continuation/monitoring_ext/{ufld_uncertainty,nriqa,m0_ext_eval,ext_figures}.py`.
- Design: frozen M0 code imported unmodified; new monitors registered in memory; M0 labels, LOO clear calibration,
  strata, support rule and alert budgets reused.
- Regression: all 1,134 original M0 metric rows reproduced (max |Δ| 1.1e-16, float rounding; the script's strict
  `== 0` flag reads False for this reason).
- Determinism: two runs identical; gzip files identical after decompression.
- UFLD CPU re-run: same checkpoint SHA (S1 pass); p_exist vs frozen GPU max |Δ| 6.8e-4, median 3.5e-5.

AUROC (development route; selected strata; prevalence in brackets):

| Monitor (family) | lane25 pooled (0.10) | lane25 Fog30 (0.15) | lane25 Fog90 (0.42) | RF-DETR miss 25-40 m (0.24) | YOLO miss 25-40 m (0.09) | RF-DETR spurious pooled (0.09) |
|---|---|---|---|---|---|---|
| contrast (image) | 0.78 | 0.28 | 0.64 | 0.68 | 0.88 | 0.72 |
| Fourier O pooled (image) | 0.83 | 0.47 | 0.71 | 0.78 | 0.93 | 0.33 |
| Fourier A3 no-log pooled (image) | 0.84 | 0.41 | 0.62 | 0.73 | 0.95 | 0.75 |
| NIQE (image) | 0.77 | 0.57 | 0.62 | 0.63 | 0.75 | 0.40 |
| BRISQUE (image) | 0.35 | 0.70 | 0.83 | 0.45 | 0.31 | 0.42 |
| MSP (model) | 0.67 | 0.41 | 0.70 | 1.00 (max conf) | 1.00 (max conf) | 0.35 |
| energy, row logits (model) | 0.84 | 0.82 | 0.79 | n/a | n/a | n/a |
| energy, existence logits (model, decision-coupled) | 0.96 | 1.00 | 0.93 | n/a | n/a | n/a |
| Mahalanobis, UFLD features (model) | 0.79 | 0.23 | 0.59 | n/a | n/a | n/a |
| existence p (model, decision-coupled; M0) | 0.99 | 1.00 | 0.98 | — | — | — |
| task-specific (width instab. / track loss / unsupported) | 0.58 | 0.61 | 0.52 | 0.60 | 0.57 | 0.63 |
| distance oracle | 0.47 | 0.73 | 0.37 | 0.92 | 0.91 | 0.58 |
| fog oracle | 0.80 | 0.50 | 0.50 | 0.64 | 0.82 | 0.53 |

Full tables: `run_1/metrics.csv`, `riskcov.csv`, `alerts.csv`. Figures: `report/figures/risk_coverage_curves.png`
and `missed_failure_examples.png`; missed failures and unnecessary alerts in `report/missed_failures_alpha005.csv`.

**Exploratory reading** (one route; about 30 scores now tested, so post-hoc multiplicity applies):
- **Image-only signals measure fog, not failure.** At the clear-calibrated 5 % budget, contrast, Fourier and NIQE
  raise alarms on 56-86 % of non-failure frames (BRISQUE alarms on only 1-5 % but misses 92-100 % of failures).
  Within single fog levels they are near or below chance (AUROC 0.28-0.57 at lane Fog30) where the distance oracle
  reaches 0.73.
- **BRISQUE judges fog as higher quality** (29.5 → 4.1 from clear to Fog90). Its orientation flips between pooled
  (0.35) and within-fog (0.70-0.83) strata. The Mahalanobis feature distance behaves like a fog detector (85 % false
  alarms).
- **The best non-decision signal within fog strata is the UFLD row-logit energy** (0.79-0.84 within Fog30/75/90 vs
  distance oracle 0.34-0.73). It is model-dependent, not independent of the detector.
- **The same image warning means different things by task:** Fourier O pooled AUROC is 0.79 for RF-DETR misses but
  0.33 for RF-DETR spurious boxes.

**No-output handling (explicit):**

| Monitor | Frame with no detector output |
|---|---|
| all image-only (contrast, dark channel, Fourier, NIQE, BRISQUE) | defined on every frame, independent of outputs |
| lane p_exist, margin, MSP, energy (row / existence), Mahalanobis | computed from network logits/features on every frame; no special case |
| lane_reach | no valid anchor → 72 (maximum risk) |
| lane_width_instability | no output at the 19 m row → 1 (maximum); output but no previous output in the last 4 frames → 0 |
| stop_maxconf_neg (MSP) | no candidate box → confidence 0 → score 1 (maximum risk) |
| stop_ncand | no candidate → 0 (lowest risk: a silent miss scores as safe; orientation caveat) |
| stop_confgap_neg / stop_n_accepted | 0 |
| stop_track_loss | no accepted box now → number of earlier frames within 2 m that had one; otherwise 0 |
| stop_unsupported | no accepted box → 0 |
| any STOP monitor on sign-free frames | not scorable: no boxes were saved there (outside the label set) |

**Still open in §7:**
- STOP energy/Mahalanobis need detector logits/features, so YOLO/RF-DETR must be re-run (the `scdf-det` env exists;
  GPU work).
- MC-Dropout and learned introspection were not implemented.
- Lane examples: none drawn, because every lane failure was alerted by both families at α = 0.05.

## Phase D: §5 lane models (feasibility only; nothing installed or built)

| Model | Code / weights | Build requirement vs our stack | Verdict |
|---|---|---|---|
| CLRNet (Turoad, Apache-2.0, last commit 2022-07) | GitHub release `culane_r18.pth.zip` (HTTP 200 from server); CULane F1 79.58 (R18) | torch 1.8 / mmcv 1.2.5 pins; one CUDA-only NMS op (THC-free); no CPU NMS; no single-image demo | feasible with porting: separate env, mmcv 1.x without ops (unverified), compile NMS for sm_90 |
| CondLaneNet (aliyun, Apache-2.0, last commit 2021-08) | Aliyun OSS `culane_small.pth` (HTTP 200) | mmcv 0.5.6, bundled mmdet 2.0 ops using removed THC headers (fails on torch ≥ 1.11, issue #35); torch ≤ 1.10 lacks sm_90 | **impractical as-is**; needs a THC→ATen patch or CPU-only build |
| CLRerNet (maintained, last commit 2026-01) | release `clrernet_culane_dla34_ema.pth` (HTTP 200), F1 81.55 | supported only via Docker (torch 2.1 / cu121, mmcv 2.1, arch 9.0) | **Docker not usable without sudo** on this server (user not in `docker` group); conda route unverified; CLRNet-derived, not independent |
| LaneATT | Google Drive zip (~1.3 GB) | old pins; NMS build issues | independent fallback |

**Server facts:**
- System nvcc 12.0 with gcc 13.3: nvcc 12.0 does not support gcc 13, so CUDA op builds need a conda compiler.
  gxx_linux-64 12.4 is available on conda-forge.
- H200 is sm_90; driver 595.91.
- Repo HEADs (`git ls-remote`): CLRNet 7269e9d1c1c6, CondLaneNet c57b242deea8, CLRerNet dae038f67da5.

**Recommended first step (needs approval):** CLRNet feasibility spike: env `clrnet` (python 3.10, torch 2.x cu12x,
mmcv 1.7 without ops, conda gcc 12); build NMS with `TORCH_CUDA_ARCH_LIST=9.0` (compiling needs no GPU); record the
checkpoint SHA-256; one-image inference. Second model: LaneATT (independent), or CLRerNet only if a sudo/docker route
is granted. Plus an ego-boundary selection rule (nearest lanes left/right of centre at the bottom row) frozen before
any evaluation.

## Corrections to earlier reports
- `M1_LANE_POSTHOC_REPORT.md` §2 suggested animated vegetation driven by wind. M1 rendered with **wind 0**
  (`docs/m1_lane_pilot_design.md`), so the cause should read "time-varying render state on vegetation, cause unknown".
  **Applied 2026-11-19** (dated correction note in the report; original wording kept in the 20261118 archive).

## Remaining required work (from the plan)
1. §5: CLRNet spike, then a second model, then L1 metrics on the 35 recordings (GPU; needs approval).
2. §7: STOP energy/Mahalanobis (detector re-run, GPU); optional MC-Dropout.
3. §8: decide on M1-Lane v2 / Town07 diagnostic; STOP independent scenes infeasible beyond 9 intersections.
4. §3 small items: ground-truth completeness image check; HSV/Template sweep on images.
5. §10: manuscript rewrite and reproducibility package (refresh the archive with Phase C outputs); readiness
   assessment.
