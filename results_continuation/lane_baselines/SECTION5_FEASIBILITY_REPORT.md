# Section 5: additional lane baselines (feasibility + validated pilot)

Date 2026-11-18. **POST-HOC; development scene only.** No frozen output was modified, nothing committed or pushed,
**no GPU used**: both GPUs were at 98-99 % utilisation from another user's job during this work, so every model ran
on CPU. Outputs: `results_continuation/lane_baselines/`. Code: `continuation/lane_baselines/`. Third-party clones
and weights: `~/Do_with_collected_data/third_party/{CLRNet,LaneATT,conditional-lane-detection,lane_weights}`.

## 1. Outcome per model

| Model | Status | Evidence |
|---|---|---|
| UFLD-v2 (reference) | functioning (L1) | frozen L1 |
| **CLRNet R18** (Turoad @7269e9d1c1c6, CULane, F1 79.58 published) | **functioning**: passes the frozen clear gate; pilot done | `clrnet/{protocol_frozen.json, infer_sanity, infer_pilot, eval_pilot, sanity/sanity_examples.png}` |
| **LaneATT R18** (lucastabelini @2f8583ba14ec, CULane) | **functioning**: passes the frozen clear gate; pilot done | `laneatt/{...same layout...}` |
| CondLaneNet (aliyun @c57b242deea8) | **impractical: documented blocker, not attempted further** | see §4 |

Each model counts as functioning only after all four checks passed:
1. Checkpoint SHA and key check.
2. Genuine polylines on the real markings, confirmed by visual inspection of annotated clear and fog-90 frames.
3. Geometry against GT on eligible cells.
4. The frozen lane_eval clear-weather gate, all criteria.

## 2. Environments and integration (reproducible)

- **Env `scdf-clrnet`:** Python 3.10, torch 2.1.2+cu121, mmcv 1.7.2 lite (built with `--no-build-isolation`,
  setuptools<70 for `pkg_resources`), numpy 1.26.
  - The CLRNet NMS CUDA op built for sm_90 with conda `cuda-nvcc` 12.4 + system gcc-12.
  - The system nvcc 12.0 failed twice: with gcc-13 (unsupported host compiler) and with gcc-12 (pybind11 `cast.h`
    parse error).
  - `.so` SHA `7dd524df…`.
  - Env `scdf-laneatt` is a clone + gdown/pyyaml. Existing envs untouched.
- **Checkpoints:**

  | Model | File | SHA-256 |
  |---|---|---|
  | CLRNet | `culane_r18.pth.zip` | `4e2cfc77…` |
  | CLRNet | `culane_r18.pth` | `042f0a1e…` |
  | LaneATT | `laneatt_experiments.zip` (1.43 GB, Google Drive) | `4106f95f…` |
  | LaneATT | `model_0015.pt` | `fada2fde…` |

- **Runtime deviations (model unchanged, source unmodified):**
  - `np.bool = bool`;
  - no ImageNet backbone download;
  - CLRNet `ori_img` 1280×720 and `cut_height` 330 (a priori: CULane crop fraction 270/590 × 720);
  - LaneATT: full frame (its own pipeline).
  - Preprocessing uses each repo's own test pipeline: CLRNet `Process(val_process)`; LaneATT imgaug Resize, /255.
- **NMS on CPU:** the CUDA-only NMS op of both models (their `nms_kernel.cu` files are identical after removing
  comments) was replaced by a line-by-line CPU port (`run_clrnet.nms_cpu`, float32, same integer rounding).
  **The CPU-vs-CUDA equivalence check is PENDING** (needs a free GPU for about 1 minute).
- **Checkpoint check:** CLRNet reports 4 "missing" keys that are buffers built in `CLRHead.__init__` (`prior_ys`,
  `prior_feat_ys`, `sample_x_indexs`, loss weight). They are allowed by an explicit list; all learned weights load.
  LaneATT loads strictly.
- **Frozen before inference** (`*/protocol_frozen.json`):
  - GT-free ego rule: among predicted lanes covering y = 503, left = largest x < 640, right = smallest x > 640;
  - x interpolated on that lane only, with no extrapolation (`x_at_y` identical to L1);
  - L1 rows;
  - checkpoint and code hashes;
  - one clear-only fallback per model, which was not needed.
  - Two earlier CLRNet freezes were superseded before any inference (`SUPERSEDED_NOTE.json`).

## 3. Results (pilot)

**Frames:** clear trials 1-5 (gate), plus trial 1 at every fog level; samples 51-137; 957 frames per model; every
input verified as a real PNG.

**Evaluation:** the frozen L1 code, imported unmodified: `methods.attach` → `metrics.frame_metrics` →
`l1_analyze.aggregate/reliable`, with the frozen L1 eligibility. UFLD-v2 L1 predictions on the same frames are
evaluated alongside. 0 eligible cells not run.

**Frozen clear-weather gate** (`run_lane_v1.gate_table`, `GATE`; clear trials 1-5, y = 504, n = 435):

| Method | Availability | Cond. MAE px (trivial 43.0) | Bias px | Straddle | Width MAE px (GT 258.6) | Width CV | Gate |
|---|---|---|---|---|---|---|---|
| CLRNet R18 | 1.000 | 4.89 | +4.89 | 1.00 | 7.47 | 0.003 | **PASS** |
| LaneATT R18 | 1.000 | 3.69 | +3.41 | 1.00 | 7.43 | 0.016 | **PASS** |
| UFLD-v2 | 1.000 | 4.62 | +4.62 | 1.00 | 8.63 | 0.008 | PASS |

**Fog pilot (trial 1, common 55 frames):**

| | Availability = τ0.30 correctness, 25 m row | Cond. error 9 / 25 m (cm) | Reliable range q 0.9, τ 0.30 (m) |
|---|---|---|---|
| UFLD-v2 | Fog30 0.82, Fog75 0.87, Fog90 0.60; others 1.00 | 6.3 / 3.1 (clear) → 6.6 / 4.4 (Fog90) | 25 / 25 / **23** / 25 / 25 / **23** / **19** |
| CLRNet R18 | 1.00 at every fog level and row | 6.9 / 7.3 (clear) → 6.5 / 5.7 (Fog90) | ≥ 25 everywhere (grid ceiling, right-censored) |
| LaneATT R18 | 1.00 at every fog level and row | 4.9 / 6.9 (clear) → 3.5 / 4.6 (Fog90) | ≥ 25 everywhere (right-censored) |

Order of the reliable-range values: clear, Fog15, Fog30, Fog45, Fog60, Fog75, Fog90.

**Fog dependence of the outputs** (trial 1):

| | CLRNet | LaneATT |
|---|---|---|
| Lanes per frame | 3.7-4.0 | 3.7-4.0 |
| Median lane end y | 390-396 at every fog | 385-395 at every fog |
| Median confidence, clear → Fog90 | 0.86 → 0.75 | 0.81 → 0.78 |
| Median left-boundary x shift vs clear at the 25 m row | ≤ 0.4 px | ≤ 1.0 px |

## 4. CondLaneNet: exact blocker
- `mmdet/ops`: 8 compiled extensions; **11 CUDA source files use the THC API** (THCudaCheck ×12, THCCeilDiv ×6,
  THCudaMalloc/Free, THCState, THCDeviceUtils, THCAtomics), removed in PyTorch 1.11.
  - Upstream issue #35 reports `THC/THCDeviceUtils.cuh` not found on torch 1.11; the only fix offered is torch ≤ 1.10.
  - torch ≤ 1.10 builds support at most CUDA 11.3 and cannot target sm_90 (H200; needs CUDA ≥ 11.8).
- `requirements/runtime.txt` pins **mmcv==0.5.6** and Pillow ≤ 6.2.2; the repo bundles mmdetection v2.0.
- Making it run means porting 11 kernels to ATen plus the 2020 mmcv/mmdet API, which exceeds a feasibility time box.
  Weights are live (Aliyun OSS, HTTP 200). LaneATT was used instead as the independent third model, as instructed.

## 5. Interpretation and limitations (pilot; not final)
- **The UFLD-v2 finding "fog shortens the lane estimate at 21-25 m" is model-specific on this route.** CLRNet and
  LaneATT keep geometrically correct ego corridors to the 25 m grid ceiling at every fog level.
- Their outputs are nearly fog-invariant: lane length and position do not change, and confidence drops only slightly.
  Both models regress a lane extent from learned anchors/priors, and the road is straight, so this pilot **cannot
  separate visual evidence from learned straight-lane continuation**. Their availability therefore means something
  different from UFLD's row-wise existence. A curved or junction route (e.g. M1 routes) would be needed to tell them
  apart.
- Further limitations:
  - CULane-trained models applied to CARLA (domain shift);
  - CLRNet `cut_height` and LaneATT's CULane anchor-frequency prior were fixed a priori, not tuned;
  - the ego rule is GT-free but defined in this phase;
  - fog pilot on one trial;
  - reliable ranges right-censored at 25 m;
  - NMS CPU port not yet verified against CUDA;
  - CPU determinism not yet tested (a second pass is planned for the full run).

## 6. Image coverage and data-retrieval plan
- The frozen L1 frame set is exactly samples 51-137 × 35 recordings. All 3,045 of those PNGs are real on the server
  (verified by PNG header), so **the full L1 evaluation needs no LFS retrieval**.
- **Not available:** the v1 pilot clear recording `stop3_clear_0_drift_0p75` (0/181 real) and samples 1-50 / 138-181
  in 34 recordings. The clear gate here therefore used clear trials 1-5. This is documented, not substituted.
- **Safe retrieval plan (not executed; needs approval):**
  1. Install a user-level git-lfs binary under `~/bin` (no sudo).
  2. In a separate fresh clone or worktree (not the analysis tree), run
     `git lfs pull --include="data/recordings/stop3_clear_0_drift_0p75/**"` (about 30 MB).
  3. Verify each file's SHA-256 against its LFS OID.
  4. Point the gate at that path read-only.

## 7. Proposed next step (needs approval)
1. When a GPU is idle: the NMS equivalence check (CPU port vs CUDA op on the pilot proposals; about 1 min, < 2 GB).
2. Full L1 evaluation for CLRNet and LaneATT on all 3,045 frames. On CPU this takes about 2 minutes per model, so it
   does not need a GPU. Run two passes for determinism, then compare with the UFLD L1 tables, including
   per-trial min-max.
3. Optional: retrieve the v1 pilot recording to run the gate on its original frame set.
