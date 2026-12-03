# M1 v2: preregistration draft (Section 8 design; NOT started)

Date 2026-11-19. Status: **design for review**. Nothing acquired except the Town07 diagnostic pilot (69 images,
5 min, one idle GPU). M1 v1 (`results_continuation/m1_lane/`, `STOPPED_GATE_FAIL` at VB1) and all failed-gate records
are preserved unchanged.

## 0. Inputs from this phase

### Town07 diagnostic pilot
Location: `results_continuation/m1v2_design/town07_diag/`. Frozen M1 render code, P1 settings (settle 60, wind 0).

| Test | Result (mean \|Δgrey\|, 0-1) | Conclusion |
|---|---|---|
| T3 two fresh sessions, 6 poses | E12_Town07: 0.0044 (fog 0) / 0.0111 (fog 60). E08_Town06 control: ≤ 3e-5 | instability reproduced (v1: 0.0043 / 0.0083); route-specific |
| T1 same pose, settle 60 vs 120/240/480 ticks | 0.0061 / 0.0072 / 0.0070 | scene state changes with every simulation tick and does not converge; longer settling cannot fix it |
| T2 one tick, no pause vs 3 s wall-clock pause | 0.00346 vs 0.00344 | no wall-clock dependence; driven by simulation ticks |

**Diagnosis:**
- Vegetation (crop/foliage) state on Town07 advances per simulation tick even with wind 0.
- Its phase differs between fresh sessions despite identical tick schedules.
- Consistent with (hypothesis, unverified) an animation clock offset at world load; frame-counter offsets between
  sessions were observed in v1.
- Ruled out: wall-clock animation, settle/streaming convergence, global exposure (an affine model explained ~6 % in
  the v1 audit).
- **Consequence:** stability must be gated per route. Town07 vegetation-dominated routes are expected to fail and
  must not be "fixed" post hoc.

### Offline inventory
From OpenDRIVE, no server. Location: `results_continuation/m1v2_design/inventory/`.
- Independent lane routes (60 m exclusion; marked ≥ 95 %; width 2.8-4.0 m):
  - curve (20-60° heading change over 95 m): 30 routes in 6 towns;
  - strong curve (60-120°): 26;
  - junction approach (junction 10-45 m ahead): 64;
  - straight: 30.
- STOP: 30 physical signs at 10 independent junctions. Excluding the development junction: **9 junctions in 2 towns**
  (Town05: 3, Town07: 6); 7 have ≥ 40 m junction-free approach.
- This offline approach geometry is more optimistic than the earlier server check and must be confirmed online in a
  pilot.

## 1. Questions M1 v2 answers (preregistered)
- **Q1 (lane, primary):** on routes where the far lane is **not a straight continuation** (curves), do UFLD-v2,
  CLRNet and LaneATT retain correct far ego corridors under fog? This separates far-lane perception from continuation.
- **Q2 (lane, secondary):** on junction approaches, do models output lanes **where the map has no marked lane**
  (phantom continuation)?
- **Q3 (monitoring):** do image-only, model-dependent and task-specific monitors predict each model's lane failures on
  independent routes, within fog × distance strata, beyond distance/fog oracles?
- **Q4 (STOP, limited):** do the development-route detector conclusions (YOLO vs RF-DETR at a common FP budget; miss
  and spurious behaviour) hold at 9 held-out junctions? Underpowered; reported per encounter.

## 2. Gates (fixed before acquisition; failures recorded, never overwritten)

| Gate | Rule | On failure |
|---|---|---|
| G0 freeze | protocol, code hashes, route list, split seed, thresholds frozen | no acquisition |
| G1 route stability screen (before the split) | every candidate route rendered in 2 fresh sessions on opposite GPUs, fog 0 and fog 60, 20 poses. **Pass:** p95 over poses of mean \|Δgrey\| ≤ 1e-3 (v1 stable routes ≤ 5e-4; Town07 4-11e-3) **and** 0 label flips for each of the 3 lane models at eligible cells (≤ 1 flip allowed if ≥ 100 eligible cells) | route excluded from the draw; excluded list published. Stop if < 70 % of candidates in a tier pass |
| G2 split | seeded draw from G1-passing routes (stratified by tier and town; ≤ 3 routes per town per tier); calibration and evaluation disjoint at road level and ≥ 60 m apart | — |
| G3 acquisition completeness | as VA1 (hash, decode, count) | fix rendering, never overwrite |
| G4 per-route repeat stability (in acquisition) | 20 % repeat batches, ≥ 1 per route; per-route VB1 (flips ≤ 1 % of cells, ≤ 5 % of failures) | **route excluded by rule**; experiment stops only if > 25 % of routes fail. Global VB1 reported as in v1 |
| G5 positivity check (curve tier) | GT-free near-continuation baseline B3 must be **≤ 50 % corridor-correct at 25 m** on curve routes in clear weather | if not met, Q1 cannot discriminate; no far-perception claim |
| G6 inference reproducibility | each model run twice: identical outputs; checkpoints SHA-verified; NMS CPU port = CUDA (already verified) | stop |
| G7 leakage | monitor normalisation and alert thresholds from calibration routes' clear frames only | stop |

## 3. Design

**Lane routes:**
- Calibration: 4 routes (straight / mild curve; 4 towns).
- Evaluation: 24 routes = 8 curve + 6 strong curve + 6 junction approach + 4 straight controls, from ≥ 4 towns.
- Town07/Town10HD are eligible only via G1.

**Acquisition:** 7 fog levels (0-90, as v1); 100 poses (50 m, 0.5 m); P1 render protocol (settle 60, wind 0;
documented non-determinism handled by G1/G4).

**Models:** UFLD-v2 (L1 decode), CLRNet R18, LaneATT R18. Frozen §5 wrappers, cut_height 330, GT-free ego rule. No
retuning.

**Labels (per model):**
- Availability and correctness (τ 0.15/0.30/0.50 m) at the L1 grid rows 9-25 m, plus preregistered 30 m and 35 m
  rows where eligibility E1-E4 holds (reduces censoring).
- Secondary Q2 label: output present at rows whose target lies in the junction (no marked GT lane).

**Monitors:**
- image-only (contrast, dark channel, Fourier pooled O, NIQE, BRISQUE);
- model-dependent per model (UFLD p_exist / energy / Mahalanobis; CLRNet and LaneATT class logits of ego lanes,
  energy, backbone Mahalanobis);
- task-specific (width instability per model);
- oracles and random.

The decision-coupled vs independent split is declared in advance.

**Metrics and uncertainty:**
- AUROC/AUPRC with prevalence, risk-coverage, α = 0.01/0.05/0.10 budgets, by fog × distance × tier.
- Support: ≥ 30/30 and failures on ≥ 3 routes from ≥ 2 towns.
- **Route-cluster bootstrap** (B = 2000) within tier; leave-one-town-out with calibration recomputed without the
  held-out town; per-route results reported.

**Analysis plan:** primary = curve tier Q1 (model × fog × distance correctness, with B3 and map-prior baselines).
Everything else secondary or exploratory, labelled.

## 4. Limited STOP held-out evaluation
- **Encounters:** the 9 junctions (Town05: 3, Town07: 6). Town07 encounters are subject to G1 on their approach.
  Approach geometry must be confirmed online before freezing.
- **Poses:** frozen-pose approach 8-60 m (≥ 40 m where available) at 0.5 m, × 7 fog levels; 2 lateral variants per
  encounter (not treated as independent).
- **GT:** projected 3-D box of the ego-applicable sign (`common/projection.py`); eligibility as STOP v2 (border rule).
  Other STOP actors at the junction are projected and labelled **ego-irrelevant signage**, so incorrect-STOP splits
  into signage vs background by geometry, not location heuristics.
- **Detectors:** YOLO26s, RF-DETR-L (verified-equivalent checkpoint), HSV, template. Thresholds **frozen from the
  development calibration** (original + fpb 0.05). No retuning.
- **Metrics:** per-encounter coverage by distance, sustained range, FP boxes per frame (signage vs background);
  monitors as M0 where supported.
- **Honest power statement:** n = 9 encounters (2 towns).
  - Encounter-level sign test: the strongest possible result 9/9 gives two-sided p = 0.0039; 8/9 gives p = 0.039;
    7/9 is not significant.
  - Only near-unanimous direction across encounters can be claimed.
  - Effect sizes reported with encounter bootstrap intervals; no pooled-frame significance.
  - If G1 removes Town07 encounters, n = 3 and results are descriptive only.

## 5. Budget (measured v1 throughput: 13,500 renders in 6.33 h on 2 H200 = 2,130 renders/h; 0.89 MB per PNG)

| Block | Renders | GPU wall (2 GPUs) | Storage |
|---|---|---|---|
| G1 stability screen (~40 candidate routes × 2 sessions × 2 fogs × 20 poses) | 3,200 | 1.5 h | 2.8 GB |
| Lane acquisition (28 routes × 7 fogs × 100) | 19,600 | 9.2 h | 17.4 GB |
| Lane repeats G4 (20 %) | 3,920 | 1.8 h | 3.5 GB |
| STOP (9 encounters × 2 variants × 7 fogs × ~110 poses) + 20 % repeats | ~16,600 | 7.8 h | 14.8 GB |
| STOP online geometry pilot (9 encounters, clear, 10 poses) | 90 | < 0.1 h | 0.1 GB |
| **Total** | **~43,400** | **~20 h** (≈ 40 GPU-hours) | **~39 GB** (1.7 TB free) |

CPU (no GPU needed):
- lane inference with 3 models × 2 passes ≈ 3-4 h;
- STOP detectors (0.3-0.7 s/frame) ≈ 4-6 h;
- image features + NR-IQA ≈ 2 h;
- evaluation ≈ 1 h.

**Expected duration:** about 2.5-3 days wall-clock including gates, checks and two analysis passes (GPU blocks can run
overnight). This requires both GPUs to be free of other users' jobs: they were occupied for most of this session.
Schedule rendering only when they are idle.

## 6. Risks and decisions needed
1. **GPU availability** (other users): the main schedule risk.
2. G1 may exclude most Town07 routes and encounters (expected from the pilot), reducing STOP to Town05 (n = 3).
   Mitigation: none without new assets (custom STOP placement needs an Unreal build).
3. The 30/35 m rows need eligibility checks (map markings); otherwise censoring at 25 m remains.
4. CLRNet/LaneATT ego rule on strong curves (lane at y = 503 may be off-centre): preregister and report ego-selection
   failures separately.
5. Approval needed: the full run (~20 GPU-hours, ~39 GB), the STOP projection GT build, and the protocol freeze.
