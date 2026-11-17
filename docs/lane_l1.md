# Lane L1: multi-distance UFLD-v2 re-inference (9-25 m), development scene

**Reproduction status (read first).** The new environment (conda `scdf-ufld`: Python 3.12.16, torch 2.11.0+cu128,
torchvision 0.26.0, cuDNN 9.19; UFLD-v2 @ c9038806; checkpoint `culane_res18.pth`, 825,264,756 B,
SHA-256 956616371ee758551c455d28c1c8a9732b39d7fbd85bc70b9869424a5121f967) does **not** exactly reproduce the saved v1
UFLD outputs.
* Original strict S3 (identical success flags, max |dx| <= 0.5 px): **FAIL** -
  `results_continuation/lane_eval/l1_smoke_r2/smoke_report.json`, investigation in `l1_smoke_r2_diag/INVESTIGATION.md`.
* Revised post-hoc cross-environment protocol (>= 99 % flag agreement, P99 <= 0.5 px, every outlier explained by a
  recorded decoder near tie), frozen before evaluation: **PASS** - `l1_revalidation/` (610 cells, 99.67 % flags,
  P99 0.024 px, 7/7 outliers explained; S4 determinism bit-identical over 3 processes).
* L1 uses the new environment as reference; v1 is a cross-check.

## Commands (repo root; `scdf-ufld` env except the analysis)
```bash
U=~/Do_with_collected_data/third_party/Ultra-Fast-Lane-Detection-v2
python -m continuation.lane_eval.grid_feasibility --out l1_feasibility                 # geometry-only grid (scdf env)
python -m continuation.lane_eval.run_ufld_l1 --stage smoke --ufld-root $U --out l1_smoke_r2
python -m continuation.lane_eval.l1_revalidate --stage {freeze,run,evaluate} --ufld-root $U
python -m continuation.lane_eval.run_l1_full --stage verify_frames
python -m continuation.lane_eval.run_l1_full --stage freeze --ufld-root $U
python -m continuation.lane_eval.run_l1_full --stage infer --pass {1,2} --ufld-root $U
python -m continuation.lane_eval.l1_analyze                                            # scdf env (matplotlib)
```
Images: 2,871 LFS objects pulled with a user-local git-lfs 3.8.1 (no `git lfs install`; repo config/hooks unchanged),
checked out after SHA-256 verification; 3,045 frames (35 recordings x samples 51-137) verified.

## Results (common 55 frames/trial, mean of 5 trials; full report: `results_continuation/lane_eval/l1/REPORT.md`)
* Availability 100 % at 9-17 m for every fog level; at 25 m: 100 / 99.6 / 84.7 / 100 / 99.6 / 88.7 / 57.8 %
  (Clear..Fog90). Correctness (valid geometry, centre error <= tau) equals availability for tau = 0.15-0.50 m.
* Reliable range (>= 90 % correct, continuous from 9 m; 25 m = grid ceiling): >= 25 m Clear/Fog15/Fog45/Fog60;
  23 m Fog30 and Fog75; 19 m Fog90 (20 m on the 17-row grid). q = 0.80: Fog90 23 m, others >= 25 m.
* Failures are right-boundary losses at the far end; conditional error 3-7 cm, fog adds <= 1.7 cm.
* The v1 two-row "reliable to 8.9 m" at Fog30/75/90 was a resolution artefact.
* Validation: 54,810/54,810 cells, two passes bit-identical, paired frames consistent; v1 cross-check differences
  (7 flags / 9 missing values in 4,970 cells) all at recorded near ties.

## Limitations
Single route; non-independent trials; 25 m ceiling (right-censored); anchor spacing gives only three independent
levels beyond ~19 m; ego = lane slots 1/2; systematic centre offset vs CARLA centreline; near ties up to 15 % at
25 m Fog90. Full outputs (69 MB) stay on disk under `results_continuation/lane_eval/l1/` and are not committed.
