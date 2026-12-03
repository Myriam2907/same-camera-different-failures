# Section 5: full lane-baseline evaluation (UFLD-v2, CLRNet R18, LaneATT R18)

Date 2026-11-18. **POST-HOC additional baselines; development scene only** (one CARLA route; 5 lateral-phase trials
that are not independent). Frozen outputs untouched; no retraining; no commit or push; manuscript not started.
Outputs: `results_continuation/lane_baselines/` (`*/infer_full_pass{1,2}`, `*/eval_full_pass{1,2}`, `diagnostics/`,
`full_eval/`). Code: `continuation/lane_baselines/`.

## 1. Protocol and verification
- **Frames:** all 3,045 frozen L1 images (35 recordings × samples 51-137), each verified as a real PNG.
- **Protocols:** the pre-inference frozen protocols (`clrnet/protocol_frozen.json`, `laneatt/protocol_frozen.json`;
  code hashes checked at run time) and the original checkpoints (SHA-256 recorded).
- **Scoring:** the frozen L1 rules imported unmodified: `methods.attach`, `metrics.frame_metrics`,
  `l1_analyze.aggregate/reliable`, the frozen eligibility, common 55 frames per trial, and the 13-row primary grid
  (9-25 m).
- **Fidelity check:** UFLD-v2 L1 predictions scored by the same pipeline reproduce the L1 report exactly (25 m
  availability 84.7 / 88.7 / 57.8 % at Fog30/75/90; reliable range 23 / 23 / 19 m).
- **Determinism:** two independent CPU passes per model give identical predictions and identical evaluation outputs
  (all files, content-compared) (`full_eval/summary.json`).
- **NMS:** the CPU port of the CUDA-only NMS kernel was checked against the original CUDA op on an idle GPU (0 %
  utilisation; about 0.01 MB, seconds), using the NMS inputs of every 10th frame (305 per model).
  - CLRNet: 305/305 identical.
  - LaneATT: 292/305 identical; the 13 differences are swaps between exact-duplicate tied proposals (box difference
    0.0), so the lanes are identical.
  - No NMS decision lies near its threshold (minimum relative margin 0.079 CLRNet, 0.52 LaneATT).
  - **Results are not provisional with respect to NMS** (`diagnostics/nms_cuda_equivalence.json`,
    `full_eval/nms_dependency.csv`).
- **Clear-weather gate** (frozen `GATE`, clear trials 1-5, y = 504): all three pass. Conditional MAE in px vs trivial
  43.0: UFLD 4.62, CLRNet 4.89, LaneATT 3.69. Straddle 1.00 for all three; width CV ≤ 0.016.

## 2. Main results (mean over 5 trials; trial min-max in `full_eval/table_fog_distance_all_models.csv`)

Availability (= ego-corridor-correct at τ 0.15/0.30/0.50 m: every available output of every model was a correct
corridor):

| Distance | Model | Clear | F15 | F30 | F45 | F60 | F75 | F90 |
|---|---|---|---|---|---|---|---|---|
| 9-17 m | all three | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 21 m | UFLD | 1.00 | 1.00 | 0.985 | 1.00 | 1.00 | 0.989 | 0.869 |
| 25 m | UFLD | 1.00 | 0.996 | **0.847** | 1.00 | 0.996 | **0.887** | **0.578** (trial min 0.545) |
| 9-25 m | CLRNet, LaneATT | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 (trial min 1.00) |

Conditional centre error (cm), 9 m / 25 m, clear → Fog90:

| Model | Clear 9 m / 25 m | Fog90 9 m / 25 m | Pattern |
|---|---|---|---|
| UFLD | 6.3 / 3.1 | 6.8 / 4.8 | falls with distance (constant near offset) |
| CLRNet | 6.9 / 7.3 | 6.5 / 5.9 | flat |
| LaneATT | 4.9 / 6.9 | 3.4 / 5.4 | grows with distance |

Reliable range (q 0.9, τ 0.30; trial min-max):

| Model | Range |
|---|---|
| UFLD | 25 m except Fog30 23 [23-23], Fog75 23 [23-25], Fog90 19 [19-19] |
| CLRNet | ≥ 25 [25-25] at every fog level |
| LaneATT | ≥ 25 [25-25] at every fog level |

- The same holds for τ 0.15 and q 0.95. At q 0.8, UFLD drops only at Fog90 (23 m).
- **25 m is the grid ceiling**, so CLRNet and LaneATT are right-censored and cannot be ranked against each other.

Confidence (median; model-specific scales):

| | Clear → Fog90 |
|---|---|
| UFLD far existence probability | 0.97 → 0.79 |
| CLRNet ego class-1 logit | 1.33 → 1.12 |
| LaneATT ego class-1 logit | 0.90 → 0.82 |

All three decline with fog; only UFLD's crosses its decision threshold at far rows.

## 3. Is the high fog availability accurate geometry or invariant anchors? (`full_eval/`, diagnostics)
- **Predictions are image-driven, not fixed anchors.** Across poses and lateral variants, predicted centre vs GT
  centre at 9/15/25 m gives slope 0.98-1.05 and R² ≥ 0.99 for all models, in clear and Fog90. GT centre SD is
  17-38 px; residual SD is 0.2-0.4 px for CLRNet, 1.0-2.2 px for LaneATT and 0.6-1.0 px for UFLD
  (`gt_tracking_regression.csv`, `figures/gt_tracking_25m.png`).
- **At matched poses, positions barely change with fog for any model.** Median |x(fog) - x(clear)| at 25 m:
  CLRNet ≤ 0.25 px (≤ 2.4 cm), LaneATT ≤ 0.86 px (≤ 5.5 cm), UFLD ≤ 0.44 px (≤ 2.1 cm, where available)
  (`invariance_shift_vs_clear.csv`). Fog changes **whether** UFLD outputs, not **where** any model places the lane.
- **Extent.**
  - CLRNet and LaneATT ego polylines end at y ≈ 385-396 at every fog level.
  - The share of frames with output at the 25 m row is constant across fog (0.632, the eligibility-limited maximum)
    for CLRNet and LaneATT, vs 0.632 → 0.366 for UFLD.
  - Lanes per frame stay at 3.7-4.0.
- **Far-masking** (clear trials 1-5, common frames; rows beyond 15 m or 11 m replaced by a flat local colour;
  `far_masking_diagnostic.csv`, `figures/far_masking.png`):
  - With content beyond 15 m hidden, correct output at 19 / 21 / 25 m falls to 25 / 15 / 8 % (CLRNet),
    2 / 0 / 0 % (LaneATT) and 0 / 0 / 0 % (UFLD).
  - Unmasked controls through the same code: 100 %.
  - So in clear weather all three models' far output depends on far image content; none simply extrapolates from
    near evidence. CLRNet extends furthest into a blank region.
  - Caveat: a flat mask is out of distribution, unlike fog, which leaves faint low-contrast markings.
- **Straight-lane baselines** (diagnostic; `straight_baselines_table.csv`):

  | Baseline | Correctness at 9-25 m | Error |
  |---|---|---|
  | B3 near-continuation (each model's own 9 m and 12 m output extended linearly; GT-free, no far image content) | **100 % at every fog level** | 6-8 cm |
  | B2 image-free map prior (mean GT of the other 4 trials at the same route position) | **100 %** | 8-12 cm |
  | B1 global prior (no route position) | 23-39 % | 44-58 cm |

  **On this straight route, far-range ego-corridor correctness at τ 0.30 m does not require far visual evidence:**
  straight continuation of near output, or a map prior with nominal pose, scores perfectly. The far-range "reliable
  range" therefore measures each model's willingness to output (its existence/length decision), not its far
  perception accuracy.

## 4. Interpretation
1. **The manuscript's lane finding (fog shortens the usable lane range at 21-25 m) is specific to UFLD-v2's
   row-wise existence decision.** The two other functioning models output correct far corridors in all fog
   conditions on this route. The finding should be stated as model-dependent, not as a property of fogged lane
   perception.
2. **No model's geometric accuracy degrades meaningfully with fog** (all available outputs correct; errors 3-8 cm).
   Failures are absences (UFLD only).
3. **Whether CLRNet/LaneATT's fog outputs reflect faint far evidence or learned lane-length priors cannot be decided
   on this route.**
   - In favour of evidence: masking shows far content matters in clear weather.
   - Against discriminating power: straight continuation is perfect here, so correct far outputs could arise either
     way.
   - Resolving this needs routes where the far lane is not a straight continuation (curves, junction approaches,
     lane splits). Those are available among the M1 routes, at the cost of new rendering.
4. **Implication for monitoring (§7):** a monitor's "lane failure" label at 21-25 m is a UFLD-specific absence label.
   With CLRNet or LaneATT there would be no far failures on this route to predict.

## 5. Model-specific failure modes and limitations
- **UFLD-v2:** far-row right-boundary absences in Fog30/75/90 (known from L1); a constant +4.6 px near offset.
- **CLRNet:** no failures. Flat ~6-7 cm error with a constant near bias (left boundary placed ~8 px from GT at 9 m).
  Its polylines extend to y ≈ 390 regardless of fog, which on curved roads could produce confident wrong far
  geometry (not testable here).
- **LaneATT:** no failures. Error grows with distance; 13/305 frames contain exact-duplicate tied proposals (harmless).
  The CULane anchor-frequency prior (top 1000 anchors) is fixed.
- **Common limitations:**
  - one straight route; trials are lateral variants (uncertainty reported as trial min-max, not CIs);
  - the 25 m grid ceiling censors ranges;
  - CULane-trained models applied to CARLA renders;
  - CLRNet crop (`cut_height` 330) and the GT-free ego rule were fixed a priori in this phase;
  - CPU inference (NMS verified equivalent on CUDA);
  - the clear gate used clear trials 1-5 because the v1 pilot recording's PNGs are LFS pointers on this server;
  - the masking and straight-lane baselines are diagnostics, not frozen-protocol results.

## 6. Files
`full_eval/`:
- tables: `table_fog_distance_all_models.csv`, `reliable_range_all_models.csv`, `reliable_range_pivot.csv`,
  `clear_gate_all_models.csv`, `confidence_extent_by_fog.csv`, `extent_furthest_available_row.csv`,
  `invariance_shift_vs_clear.csv`, `gt_tracking_regression.csv`, `straight_baselines_table.csv`,
  `far_masking_diagnostic.csv`, `nms_dependency.csv`, `summary.json`;
- figures: `figures/{availability_error_by_distance, reliable_range_invariance_extent, gt_tracking_25m,
  far_masking}.png` (+ PDF for the first two).

Per-model: `infer_full_pass{1,2}/` (`per_frame_grid_predictions.csv`, `lanes_all.csv.gz`, `meta.json`) and
`eval_full_pass{1,2}/`.

Reproduce (repo root, `CUDA_VISIBLE_DEVICES=""`):
1. `run_clrnet.py --stage infer --frames full --tag full_passK --device cpu` (env scdf-clrnet) and
   `run_laneatt.py --stage infer --frames full --tag full_passK` (env scdf-laneatt).
2. `eval_lane_baseline.py <infer_dir> <name> <out>` (env scdf).
3. `diag_lane.py --model {clrnet,laneatt,ufld} --task {mask,nms}`.
4. `full_compare.py`.

Note: the re-derived ego lanes match the frozen predictions with 0 availability mismatches and ≤ 0.0009 px
(stored-point rounding). The strict 1e-9 flag in `summary.json` therefore reads False for that reason only.
