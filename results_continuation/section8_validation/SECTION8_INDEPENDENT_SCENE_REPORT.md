# Section 8: independent-scene validation (M1 v2.1a Lane + M1 v2.1 STOP), consolidated report

- **Written:** 2026-11-23 (UTC)
- **Server repo:** `~/Do_with_collected_data/scdf`, branch `continuation/phase2`, HEAD `d68e1319` plus uncommitted work. Nothing was committed or pushed.
- **Paths:** relative to the repo root unless absolute.
- **Scope:** this report only reads existing frozen outputs. No render, inference, analysis re-run, protocol change or threshold change was made for it. The only file it writes is this report.

**Evidence labels used throughout:**
- **VERIFIED:** read directly from a frozen output file or recomputed by hand from numbers in it. The file is cited.
- **ASSUMED:** an inference that no file establishes directly.
- **UNKNOWN:** not determined by any existing output.

---

## 0. Executive summary

| Item | Result | Status |
|---|---|---|
| Lane acquisition (v2.1a) | 252/252 batches, 12,600 renders. L-G2, S-INIT and L-G3 pixel pass on 56/56 pairs. | VERIFIED |
| Lane confirmatory eligibility | L-G3 167/168 pairs (1 route excluded: `I116_Town06_straight`). L-G4 byte-identical. L-G5 3/3 models pass. L-G6: 21 routes / 6 towns. | VERIFIED |
| **H-L1** fog far-lane loss (in-band, 21-30 m) | **UFLD-v2:** confirmed, mean d = +0.346, Holm p = 0.0030. CLRNet: not confirmed (d = -0.124; correctness is *higher* in fog). LaneATT: not confirmed (d = +0.008). | VERIFIED |
| **H-L2** UFLD loss > other models | Confirmed vs CLRNet (+0.470, Holm p = 1.4e-4) and vs LaneATT (+0.338, Holm p = 6.4e-4). | VERIFIED |
| STOP acquisition (v2.1a-S) | 144/144 batches, 5,568 renders. S-INIT pass. Pose check passes after deviation D-5 (coordinate frame only). | VERIFIED |
| STOP confirmatory eligibility | SG2 excludes 2/16 encounters (12.5 % < 25 %). n = 14 (11 PRIMARY, 3 ROI_ONLY), 5 towns (≥ 10 / ≥ 2 required). | VERIFIED |
| **H-S1** YOLO vs RF-DETR, 25-40 m miss rate | **At fpb_0.05 (primary): rejected in favour of YOLO** (10 vs 1, 3 ties; mean +0.192; Holm p = 0.047). **At the original thresholds: not significant** (+0.008; Holm p = 1.0). | VERIFIED |
| **H-S2** fog raises 25-40 m misses | Not confirmed for either detector at either operating point (Holm p = 1.0). | VERIFIED |
| **H-S3** spurious boxes are mostly ego-irrelevant signage | Not confirmed after Holm at fpb_0.05 (median share 0.96; raw p = 0.039; Holm p = 0.117). Not confirmed at original (median 0.47). | VERIFIED |
| HSV, template baselines | Descriptive only. HSV misses 39-61 % even at 8-15 m. The template baseline misses ≈ 100 % beyond 15 m. Neither is a usable detector on these scenes. | VERIFIED |

**Main cautions:**
1. H-S1 depends on the operating point and is fragile: one encounter changing direction would make it non-significant (§4.4).
2. On the new scenes the "fpb_0.05" thresholds do **not** give equal false-positive rates. YOLO has 0.263 spurious frames per frame vs RF-DETR 0.111, so H-S1 does not compare the detectors at matched false-positive rates (§4.4).
3. The SG2 r1-code sensitivity variant would have triggered the STOP > 25 % stopping rule (8/16 failing, §4.2).
4. Several Section 1-7 claims need revision (§9).

---

## 1. What was evaluated

### 1.1 Lane (M1 v2.1a)

**Protocol:**
- Frozen protocol: `results_continuation/m1v2_r2/protocols/M1V2_1_LANE_PROTOCOL.json` (sha256 `491ba214…169f`, frozen 2026-11-19T22:42Z).
- Amended by `results_continuation/m1v2_1a_lane/protocol/M1V2_1A_LANE_AMENDMENT.json` (sha256 `91a33c23…a366`, frozen 2026-11-20T20:16Z, before any v2.1a render).

**Routes:** 28 routes (geometry-only selection, seed 20261121):

| Role | Count | Routes |
|---|---|---|
| Confirmatory (`primary_analysis_routes`) | 22 | in 6 towns: Town03/04/05/06/07/10HD |
| Descriptive | 4 | I007, I089, I057, I098. Each has 0 in-band far cells by design. |
| Calibration | 2 | I032_Town04_mild_curve, I126_Town06_mild_curve |

**Confirmatory tiers:** 8 curve, 4 strong curve, 6 junction approach, 2 mild curve, 2 straight.

**Rendering:**
- 50 poses per route at 1 m spacing.
- 7 fogs (0/15/30/45/60/75/90) in session A. Session B repeats fogs 0 and 60 on the other GPU and server.
- Rig P1: settle 60, warm-up 60, wind 0, ClearNoon + fog, role_name = hero.

**Models:** UFLD-v2 (L1 decode), CLRNet R18, LaneATT R18. The frozen protocol lists 3 models, not 5.

**Labels:**
- Per-pose GT rows at 9/15/21/25/30/35 m.
- Primary error: curve-aware perpendicular lateral error on the local road plane, τ = 0.30 m.
- Sensitivity labels: τ = 0.15 and 0.50 m, and the frozen row-scaled label.
- In-band cells: |heading_rel| ≤ 10°.

### 1.2 STOP (M1 v2.1 STOP, acquisition amendment v2.1a-S)

**Protocol:**
- Frozen protocol: `results_continuation/m1v2_r2/protocols/M1V2_1_STOP_PROTOCOL.json` (sha256 `db17531c…681e`, 2026-11-19T22:42Z).
- Acquisition amendment: `results_continuation/m1v2_1_stop_acq/protocol/M1V2_1A_STOP_ACQ_AMENDMENT.json` (sha256 `3920b4e7…86dc`, 2026-11-21T17:24Z, before any detector-stage render).
- Detector-stage analysis plan: `results_continuation/m1v2_1_stop_acq/frozen/analysis_plan.json` (sha256 `54daab10…b828`, 2026-11-21T17:37Z, before any detector ran on these renders).

**Encounters:**
- Encounter list: `results_continuation/m1v2_1_stop_screen/frozen/encounter_list.json` (sha256 `68926b01…abfa`, 2026-11-20T20:27Z, before any detector run).
- 16 encounters (12 PRIMARY, 4 ROI_ONLY candidates) in Town05/07/12/13/15.
- Unit of analysis: the encounter (one approach per junction).

**Acquisition:**
- 30 evenly spaced poses over the eligible 8-60 m poses of each encounter (frozen `frozen/acq_frames.csv`, sha256 `e0941573…cd4e`).
- 7 fogs in session A; session B repeats fogs 0 and 60.
- 144 batches, 5,568 renders.

**Detectors and baselines:**
- YOLO26s and RF-DETR-L with thresholds frozen on the development route:
  - original: YOLO 0.041, RF-DETR 0.043;
  - fpb_0.05 (primary operating point): YOLO 0.034, RF-DETR 0.292.
- HSV: descriptive.
- Template: descriptive, added later (§6, A-T).

**Label definitions** (`continuation/m1v2_1_stop_acq/analyze_stop_v21a.py`, header lines 6-8):
- **miss:** no accepted box with IoU ≥ 0.5 to the ego sign's GT box.
- **spurious box:** an accepted box with IoU < 0.1 to the GT box.
- **signage:** a spurious box with IoU ≥ 0.1 to a projected ego-irrelevant sign (frozen `acq_other_signs.csv`).
- **spurious frame:** a frame with at least one spurious box.

---

## 2. Gate results

### 2.1 Lane gates

| Gate | Criterion (frozen) | Result | Source |
|---|---|---|---|
| L-G0 freeze | protocol + code sha frozen before acquisition | PASS. Protocol `491ba214`, amendment `91a33c23`. Code sha re-hashed 2026-11-23 and all match: `lane_v21a.py` `0d054e87`, `run_lane_v21a.sh` `b7043434`. | protocol files; `sha256sum` 2026-11-23 |
| L-G1 stability screen | r2 pixel screen, 37/37 | PASS (done in r2, adopted) | `m1v2_r2/R2_REPORT.md` |
| S-INIT (amendment A3) | elapsed after re-init within 0.10 s of reference | PASS on 252/252 batches. Elapsed 0.05-0.10 s, max abs diff 0.05 s, first-render frame offset 123 everywhere. | `m1v2_1a_lane/analysis/acquisition_checks.json` (sha `45045310…`) |
| L-G2 completeness | every batch decoded, frame count, camera pose < 1 cm | PASS on 252/252. No missing, duplicate or unplanned batches; no stale partial directories. | same; `LG2_completeness.csv` |
| L-G3 pixel part | session A vs B at fog 0/60, p95 mean abs dGrey ≤ 1e-3 | PASS on 56/56 route × fog pairs (fog 0 p95 max 3.99e-4; fog 60 max 2.32e-4) | `LG3_pixel.csv` |
| L-G3 label part | per route × model × fog (0, 60): flips ≤ 1 % of eligible cells AND ≤ 5 % of failure cells. Any failing model or fog excludes the whole route. | 167/168 pass. **Fail: `I116_Town06_straight`, LaneATT fog 0: 2 flips / 300 eligible (0.67 %) but 2 / 12 failure cells (16.7 % > 5 %).** Flips across all pairs: UFLD 9, CLRNet 1, LaneATT 3. Max flip share: 0.67 % of eligible, 16.7 % of failure cells. | `m1v2_1a_lane_eval/analysis/LG3_label_flips.csv` (sha `14ff86b0…`), `LG3_routes.csv`, `lane_results.json` (sha `ad1a82f4…`) |
| L-G3 stopping rule | > 25 % of routes fail → descriptive only | 1/28 = 3.6 %. Not triggered. | `lane_results.json` |
| L-G4 inference reproducibility | two passes byte-identical | PASS for all 3 models (UFLD `5cd958a9…`, CLRNet `a3c88286…`, LaneATT `3b72a68d…`; pass 1 = pass 2) | `lane_results.json`, `state/inference_sha256.txt` |
| L-G5 model sanity (calibration routes, PG6r) | 8 criteria; on a route whose 9 m GT has zero variance (std < 0.01 px), beats_trivial / corr_left / corr_right are not evaluable (user decision 2026-11-21) | PASS for all 3 models on both routes. On I126 (GT std 6e-4 px), 3 criteria are not evaluable. I032 conditional MAE: UFLD 0.58, CLRNet 0.45, LaneATT 1.76 px (trivial baseline 8.22). No model excluded. | `lane_results.json` → `L-G5` |
| L-G6 support | ≥ 12 primary routes from ≥ 4 towns after L-G3 | PASS: 21 routes, 6 towns | `lane_results.json` → `L-G6` |
| L-G7 leakage | monitor normalisation from calibration only | Not applicable (no monitor analysis in this stage) | — |
| No interim looks | no correctness read before all renders and both passes | Followed. The analysis plan was frozen 2026-11-21T17:32Z, before any inference CSV was opened, and the analysis code smoke-tested only on synthetic GT-derived predictions (stated in the plan). | `frozen/analysis_plan.json` (sha `070370a9…`) |

**Confirmatory set (21 routes, after excluding I116):**
- Town03: I003, I009, I018
- Town04: I035, I045, I046, I049, I050, I052, I072
- Town05: I086, I087, I093, I102
- Town06: I117, I132, I138, I140, I147
- Town07: I165
- Town10HD: I174

**GT freeze, attempt 1 (exclusion of an input, not of data):**
1. The first GT freeze (2026-11-21T17:12Z) failed its own equality check against the design-time GT tables. Evidence: `frozen/freeze_attempt1_FAILED.json`, `evidence/`.
2. GT cells were then recomputed from the rendered route CSVs and frozen at 17:14Z (`frozen/freeze.json`, cells sha `af3f61fc…`). This was before any inference output existed.
3. Agreement with the design-time GT:
   - eligible-cell gt_x difference: median 7e-5 px, p99 1.89 px, max 13.2 px;
   - 1 eligibility mismatch;
   - in-band far cells: 2,291 at design time vs 2,294 frozen (3 changed membership).
4. This is a GT-source change, decided before any outcome was known. See amendment A-G in §6.

### 2.2 STOP gates

| Gate | Criterion | Result | Source |
|---|---|---|---|
| Screen (SG1, SG3-SG5) | frozen screen; encounter list frozen before detectors | 16 encounters (12 PRIMARY), 5 towns, 11 expansion attempts (cap 40), stop reason target_reached. Scientific exclusions in screening: 8 (j19625, j11369, j5684, j1541, j14111, j3939, j15094, j6174). Technical exclusion: LM_Town13_j4277 (EXCLUDED_ONLINE_ERROR; incident I-1). | `m1v2_1_stop_screen/frozen/encounter_list.json` |
| S-INIT (amendment R2) | per-town elapsed after re-init within 0.10 s | PASS on 144/144, max abs diff 0.05 s | `m1v2_1_stop_acq/analysis/acquisition_checks.json` (sha `4d4395c2…`) |
| Completeness and pose | every batch, 30 poses, camera pose < 0.01 m | Original check: rc = 3, a pose failure on 99 Town12/13 batches (4.2-7.1 km offsets). After D-5 (frame correction only): PASS on 144/144, max deviation 8.6e-4 m. | `protocol/DEVIATIONS.md` (sha `3cf5d47e…`), `evidence/d5_*`, `logs/check_d5.log` |
| SG1 at acquisition (informational) | screen already applied | All unit × fog combinations ≤ 1e-3 except **LM_Town12_j15186 fog 0: ROI 0.043, global 0.016**. Recorded in D-5, no special handling. | `acquisition_checks.json` → `SG1_informational_p95` |
| **SG2 (blind)** | per encounter × detector (YOLO, RF-DETR) × fog (0, 60) × operating point (both) × label (miss, spurious): ≤ 1 flip (30 poses < 100). Failure excludes the encounter. | **2/16 fail → excluded** (§4.2) | `analysis/SG2_flips.csv` (sha `ebec4f69…`), `stop_results.json` (sha `83b328c1…`) |
| SG2 stopping rule | > 25 % of encounters fail → descriptive only | 12.5 %. Not triggered. | `stop_results.json` |
| Confirmatory condition | ≥ 10 encounters from ≥ 2 towns after SG2 | MET: 14 encounters (11 PRIMARY + 3 ROI_ONLY), 5 towns | `stop_results.json` → `after_SG2` |
| Inference reproducibility | pass 1 = pass 2 | Identical for YOLO, RF-DETR, HSV and template | `stop_results.json` → `inference_identity`; `template_descriptive.json` |
| Code identity | analysis code sha matches the plan | `analyze_stop_v21a.py` `a314e75e` matches. `infer_stop_v21a.py` `c209c1ff` matches. Re-hashed 2026-11-23. | `stop_results.json` → `code_sha_ok`; `sha256sum` |

**Composition after SG2 (14 encounters):**
- 11 PRIMARY: ALT_Town05_j1930_s533, D2_Town05_j359, D2_Town07_j260, D2_Town07_j402, LM_Town12_j15988, j5463, j7847, j7964, j8125, LM_Town13_j11100, j16147.
- 3 ROI_ONLY: LM_Town13_j12673, LM_Town13_j19359, LM_Town15_j1052. These enter H-S1/H-S2 only.
- By town: Town05 2, Town07 2, Town12 5, Town13 4, Town15 1.

---

## 3. Lane confirmatory results (H-L1, H-L2)

**Definitions** (frozen protocol + analysis plan):
- **d (H-L1):** per route, in-band eligible cells at 21/25/30 m, session A, inference pass 1. d = correctness at fog 0 minus the mean over fogs 60/75/90 of per-fog correctness. Positive d = loss under fog.
- **H-L2 difference:** d(UFLD) minus d(other model), per route.

**Statistics:**
- **Test:** one-sided exact sign-flip permutation test over the 21 route-level values (all 2^21 sign assignments of the route values; the statistic is the mean).
- **Holm families:** H-L1 has 3 tests (one per L-G5-passing model); H-L2 has 2 tests.
- **CIs:** percentile bootstrap, B = 10,000, seed 20261121. One resamples routes; the town-cluster bootstrap resamples towns with replacement and pools their routes.
- **LOTO:** leave-one-town-out mean.
- **α = 0.05** after Holm.

### 3.1 H-L1: fog-induced far-lane loss (per model)

H0: the route-level fog-0 vs fog-60/75/90 differences are symmetric about 0. H1 (one-sided): they are shifted positive, i.e. correctness is lower under fog.

| Model | mean d | median d | + / 0 / − (of 21) | route-bootstrap 95 % CI | town-bootstrap 95 % CI | p (one-sided) | Holm p | Decision | LOTO same sign |
|---|---|---|---|---|---|---|---|---|---|
| UFLD-v2 | **+0.346** | +0.267 | 16 / 2 / 3 | [0.164, 0.523] | [0.209, 0.476] | 9.86e-4 | **0.0030** | **Reject H0: fog loss** | yes (LOTO range 0.299-0.392) |
| CLRNet R18 | −0.124 | −0.033 | 5 / 5 / 11 | [−0.212, −0.047] | [−0.195, −0.047] | 0.998 | 0.998 | Do not reject | yes (all negative) |
| LaneATT R18 | +0.008 | 0.000 | 9 / 3 / 9 | [−0.106, 0.116] | [−0.145, 0.139] | 0.444 | 0.887 | Do not reject | no |

**Sensitivity** (descriptive, unadjusted one-sided p; `sensitivity_descriptive`):

| Model | τ = 0.15 m | τ = 0.50 m | row-scaled label |
|---|---|---|---|
| UFLD | +0.275 (15/21 positive, p 0.0015) | +0.394 (16/21, p 6.9e-4) | +0.341 (16/21, p 1.0e-3) |
| CLRNet | −0.059 | −0.090 | −0.130 |
| LaneATT | +0.008 | −0.056 | +0.008 |

All label variants agree with the primary result in direction.

**CLRNet's negative d is outside the hypothesis.** The test is one-sided, so the protocol makes no confirmatory claim about it. Descriptively, both bootstrap CIs lie entirely below 0, and every leave-one-town-out mean is negative. CLRNet in-band far correctness is therefore higher at fog 45-90 than at fog 0. For example at 21 m it goes from 0.859 at fog 0 to 0.954 at fog 90, and its availability over all cells rises from 0.779 at fog 0 to 0.866 at fog 90. **The mechanism is UNKNOWN**; see §7.3 for candidate explanations, none of them tested.

### 3.2 H-L2: UFLD's fog loss exceeds that of the other models

H0: the route-level differences d(UFLD) − d(other) are symmetric about 0. H1 (one-sided): they are positive.

| Contrast | mean diff | median | + / 0 / − | route-bootstrap 95 % CI | town-bootstrap 95 % CI | p (one-sided) | Holm p | Decision | LOTO same sign |
|---|---|---|---|---|---|---|---|---|---|
| UFLD − CLRNet | **+0.470** | +0.508 | 17 / 0 / 4 | [0.287, 0.651] | [0.300, 0.603] | 7.0e-5 | **1.4e-4** | **Reject** | yes |
| UFLD − LaneATT | **+0.338** | +0.389 | 16 / 1 / 4 | [0.165, 0.511] | [0.177, 0.521] | 6.4e-4 | **6.4e-4** | **Reject** | yes |

**Holm arithmetic (VERIFIED):**
- H-L1: 9.86e-4 × 3 = 2.96e-3; 0.444 × 2 = 0.887; 0.998 × 1.
- H-L2: 7.0e-5 × 2 = 1.4e-4; 6.4e-4 × 1.

### 3.3 Lane descriptive results (not confirmatory)

All values below are VERIFIED from `lane_results.json → descriptive`: 21 confirmatory routes, session A, primary label.

**In-band correctness at fog 0 → fog 90:**

| Distance | UFLD | CLRNet | LaneATT |
|---|---|---|---|
| 9 m | 0.990 → 0.974 | 0.990 → 0.992 | 0.890 → 0.996 |
| 21 m | 0.753 → 0.459 | 0.859 → 0.954 | 0.525 → 0.513 |
| 30 m | 0.594 → 0.050 | 0.715 → 0.793 | 0.474 → 0.213 |
| 35 m | 0.486 → 0.007 | 0.630 → 0.697 | 0.536 → 0.228 |

UFLD is non-monotonic between fogs: at 21 and 25 m its minimum is at fog 30, not fog 90. At 30 m the minimum is at fog 90 (0.050 vs 0.068 at fog 30).

**LaneATT** loses correctness at 30-35 m under heavy fog, but its d is ≈ 0 because it gains correctness at fog 45-60 and at short range. The primary metric (21-30 m, fog-0 vs mean of 60/75/90) averages these effects. This is a property of the frozen statistic, not evidence that LaneATT is fog-robust at 30-35 m.

**Availability over all cells (fog 0 → fog 90):**
- UFLD 0.634 → 0.383
- CLRNet 0.779 → 0.866
- LaneATT 0.452 → 0.453 (peak 0.540 at fog 45)

**Out-of-band clear-weather far correctness (curvature floor):** UFLD 0.106, CLRNet 0.079, LaneATT 0.014. All models largely fail on cells with |heading| > 10°, even in clear weather. This is why the confirmatory analysis is restricted to in-band cells.

**Per-tier mean d** (each tier has only 2-8 routes):

| Model | curve | junction | mild | straight | strong curve |
|---|---|---|---|---|---|
| UFLD | 0.355 | 0.439 | 0.702 | 0.267 | 0.033 |
| CLRNet | −0.161 | −0.012 | 0.017 | 0.000 | −0.322 |
| LaneATT | 0.027 | 0.068 | 0.113 | 0.418 | −0.273 |

**Descriptive routes (I007, I089, I057, I098):** d is undefined because they have no in-band far cells. That is why `descriptive_routes_d = {}`.

**Failure type is UNKNOWN.** The split between missing output and wrong geometry among failed cells was **not computed** in this stage. So it is UNKNOWN whether "fog removes far outputs, not accuracy" (dev §4) holds on the new scenes. The rendered UFLD availability drop is consistent with it (ASSUMED), but this was not tested. See the §10 checklist.

---

## 4. STOP confirmatory results (H-S1, H-S2, H-S3)

**Common definitions** (frozen protocol + analysis plan):
- **Miss rate:** per encounter, the miss rate over poses at 25-40 m (frozen GT distance), session A, inference pass 1.
- **Test:** exact two-sided binomial sign test over encounters, ties dropped.
- **Holm:** across the 4 tests actually run (H-S1, H-S2 YOLO, H-S2 RF-DETR, H-S3).
- **CIs:** encounter bootstrap of the mean difference, B = 10,000, seed 20261121.
- **Primary operating point:** fpb_0.05 (YOLO 0.034, RF-DETR 0.292). The original thresholds (0.041 / 0.043) are secondary and descriptive.

### 4.1 Why fpb_0.05 is primary (VERIFIED)

- The frozen protocol's H-S1 cites development figures "0.09 vs 0.24". Those come from the fpb_0.05 operating point (`docs/monitoring_m0_design.md`).
- The analysis plan fixed fpb_0.05 as primary at 2026-11-21T17:37Z, before any detector ran on the v2.1a renders.
- The choice was therefore made before any outcome was seen. It was not a post-hoc selection.

### 4.2 SG2 exclusions and confirmatory eligibility

**SG2 rule** (frozen protocol text, applied blind in the analysis code): at most 1 flip between session A and session B.
- Cells: each encounter × detector (YOLO, RF-DETR) × fog (0, 60) × operating point (original, fpb_0.05) × label (miss, spurious).
- Each cell has 30 poses, so the "≤ 1 %" branch (≥ 100 poses) never applies.
- Any failing cell excludes the whole encounter.

| Excluded encounter | Class | Failing cells (flips / 30 poses) | Likely cause |
|---|---|---|---|
| **LM_Town12_j15186** | PRIMARY candidate | fog 0 only:<br>• RF-DETR original, spurious: 4<br>• RF-DETR fpb_0.05, miss: 2<br>• YOLO original, spurious: 3<br>• YOLO fpb_0.05, spurious: 2<br>Also below threshold: RF-DETR original miss 1, RF-DETR fpb spurious 1. Fog 60: no failing cell. | Matches the only acquisition SG1 anomaly: fog 0 A/B pixel p95 ROI 0.043 (43× the 1e-3 screen threshold), global 0.016. So the two sessions differ *as images* around the sign. The encounter passed SG1 in the screening renders. **Root cause of the render difference UNKNOWN** (no investigation was run; S-INIT passed). |
| **LM_Town13_j14758** | ROI_ONLY candidate | RF-DETR original, spurious, fog 60: 2 flips. All YOLO cells and all fpb_0.05 cells: 0 flips. | Pixel SG1 is clean (fog 60 ROI 3.8e-5). Two poses near the original RF-DETR threshold (0.043) produce a spurious box in one session only (ASSUMED: threshold-proximity sensitivity to sub-1e-3 pixel noise). |

**HSV.** An earlier informal status note named HSV for j15186's failure. That was wrong. HSV flips are descriptive and not part of SG2. j15186 also has HSV fog-0 flips (1 miss, 8 spurious), but SG2 fails on YOLO and RF-DETR cells alone.

**Consequences:**
- 14/16 remain (12.5 % excluded, below the 25 % stopping rule).
- 11 PRIMARY and 3 ROI_ONLY in 5 towns, which meets the confirmatory condition (≥ 10 encounters from ≥ 2 towns).
- Exclusions are by the frozen rule. Both excluded encounters are dropped from every hypothesis and every descriptive STOP table in `stop_results.json`.

**Sensitivity (pre-specified, not decision-relevant): the r1 code variant.**
- Rule `g1_ok`: 0 flips allowed when there are fewer than 100 poses.
- It would fail **8/16 encounters (50 %)**: D2_Town05_j359, LM_Town12_j15186, LM_Town12_j5463, LM_Town13_j11100, LM_Town13_j12673, LM_Town13_j14758, LM_Town13_j16147, LM_Town13_j19359.
- That would trigger the > 25 % stopping rule, and all STOP results would be descriptive.

The analysis plan fixed the protocol text (≤ 1 flip) as the rule and the r1 variant as sensitivity only, before any output. So the confirmatory status stands. The paper must still report that **with a zero-flip tolerance, STOP would not have been confirmatory**. Most of the extra failures are single flips at fog 60 or fog 0 for one detector, threshold and label cell (`SG2_flips.csv`, column `pass_r1_code_sensitivity`).

### 4.3 H-S1 hypotheses and the meaning of "rejected"

**Statistic.** For each encounter i, Δᵢ = RF-DETR miss rate − YOLO miss rate, both at 25-40 m, each averaged over the 7 fogs. Δᵢ > 0 means YOLO misses less.

**Null hypothesis H0.** Among encounters with Δᵢ ≠ 0, positive and negative signs are equally likely: P(Δ > 0 | Δ ≠ 0) = 0.5. In words: across encounters, neither detector systematically misses fewer far STOP signs.

**Alternative H1 (two-sided).** P(Δ > 0 | Δ ≠ 0) ≠ 0.5. The protocol states the *expected direction* (YOLO lower, from the development route: 0.09 vs 0.24), but the frozen test is two-sided.

**Meaning of "rejected".**
- H0 is rejected at family-wise α = 0.05 (Holm over 4 tests), and the observed direction is YOLO lower.
- This means: on these 14 encounters at this operating point, the per-encounter direction "YOLO misses fewer 25-40 m STOP signs than RF-DETR" is too consistent to be explained by a symmetric coin-flip null.
- It does **not** mean:
  - that the size of the difference is established (the bootstrap CI below measures that);
  - that YOLO is better at any other threshold;
  - that the result holds beyond these CARLA assets;
  - that YOLO is the better detector overall. YOLO produces more spurious frames at this operating point (§4.4).

### 4.4 H-S1 results

| Operating point | YOLO lower / RF-DETR lower / ties | mean Δ | median Δ | 95 % CI (encounter bootstrap) | p (two-sided) | Holm p | Decision |
|---|---|---|---|---|---|---|---|
| **fpb_0.05 (primary)** | 10 / 1 / 3 | **+0.192** | +0.111 | **[0.096, 0.297]** | 0.0117 | **0.0469** | **H0 rejected (YOLO lower)** |
| original (secondary, descriptive) | 6 / 2 / 6 | +0.008 | 0.000 | [−0.014, 0.027] | 0.289 | 1.0 (as a 4-test family) | not significant |

**H-S1 is significant at fpb_0.05 but not at the original detector thresholds.**
- At the original thresholds the mean difference shrinks by a factor of about 23 (0.192 → 0.008), and the CI includes 0.
- The confirmatory H-S1 claim must always carry the operating point: "at the development-calibrated common FP budget (fpb 0.05) thresholds".

**Why it depends on the operating point (VERIFIED from per-encounter values):**
- RF-DETR's fpb_0.05 threshold (0.292) is about 7× its original threshold (0.043). YOLO's thresholds barely change (0.034 vs 0.041).
- The effect is therefore driven by RF-DETR losing far detections at its higher threshold. Per encounter, RF-DETR's fpb_0.05 mean 25-40 m miss rate is 0.000-0.714 vs 0.000-0.304 at original. YOLO is essentially unchanged.

**Fragility:**
1. 10/11 non-tied encounters gives two-sided p = 2 × 12/2048 = 0.0117. Holm × 4 gives 0.0469.
2. If one YOLO-favouring encounter became a tie (9/10), p = 0.021 and Holm p = 0.084, so not significant.
3. The protocol's own power statement anticipated this: 9/10 gives p = 0.021.
4. LM_Town12_j8125 is the single RF-DETR-favouring encounter, with Δ = −0.018 (1 pose).

**The common FP budget does not transfer to these scenes (VERIFIED, descriptive):**
- Spurious-frame rates on the 14 encounters, session A, all fogs:

  | Operating point | YOLO | RF-DETR |
  |---|---|---|
  | fpb_0.05 | **0.263** | **0.111** |
  | original | 0.249 | 0.660 |

- At "fpb_0.05", YOLO therefore produces about 2.4× RF-DETR's spurious-frame rate. **H-S1 is not a comparison at matched false-positive rates on the new scenes.**
- Many of these spurious boxes are real but ego-irrelevant signs (signage share: YOLO 0.59, RF-DETR 0.91 at fpb_0.05), so "spurious" ≠ "hallucinated" (§4.6).
- The paper must not describe H-S1 as "at a common FP budget" without this qualification.

### 4.5 H-S2: fog raises 25-40 m misses (per detector)

**Statistic:** per encounter, the mean miss rate over fogs 60/75/90 minus the fog-0 miss rate. Positive = more misses in fog.

**Hypotheses:** H0 is symmetric signs; H1 is two-sided.

| Detector, operating point | + / − / ties | mean | 95 % CI | p | Holm p | Decision |
|---|---|---|---|---|---|---|
| YOLO, fpb_0.05 | 4 / 2 / 8 | +0.047 | [−0.024, 0.142] | 0.688 | 1.0 | not significant |
| RF-DETR, fpb_0.05 | 6 / 4 / 4 | +0.068 | [−0.104, 0.234] | 0.754 | 1.0 | not significant |
| YOLO, original (secondary) | 4 / 2 / 8 | +0.022 | [−0.090, 0.140] | 0.688 | — | not significant |
| RF-DETR, original (secondary) | 3 / 2 / 9 | +0.033 | [−0.089, 0.170] | 1.0 | — | not significant |

**Interpretation:**
- Most encounters have zero misses at 25-40 m in both clear and fog (many ties). So within 40 m, fog up to level 90 does not systematically increase STOP misses on these encounters.
- The fog-related misses are concentrated in a few encounters:
  - ALT_Town05_j1930_s533: YOLO 0 → 0.54; RF-DETR fpb 0.375 → 0.917.
  - D2_Town05_j359, D2_Town07_j260, D2_Town07_j402.
  - LM_Town13_j19359 for RF-DETR.
- Several Town13 encounters show *more* RF-DETR fpb_0.05 misses at fog 0 than in fog. For example LM_Town13_j11100: 0.75 at fog 0 vs 0.375 in fog.

### 4.6 H-S3: spurious boxes are mostly ego-irrelevant signage

**Statistic:**
- Population: PRIMARY encounters with ≥ 5 spurious detector-frames.
- Pooling: YOLO and RF-DETR boxes, session A, all fogs.
- Per encounter: the share of spurious boxes with IoU ≥ 0.1 to a projected ego-irrelevant sign, minus 0.5.

**Hypotheses:** H0 is symmetric signs about 0.5; H1 is two-sided.

| Operating point | qualifying encounters | > 0.5 / < 0.5 | median share | 95 % CI (mean share) | p | Holm p | Decision |
|---|---|---|---|---|---|---|---|
| fpb_0.05 (primary) | 9 | 8 / 1 | 0.963 | [0.640, 0.961] | 0.039 | **0.117** | **not significant after Holm** |
| original (secondary) | 11 | 5 / 6 | 0.471 | [0.297, 0.584] | 1.0 | — | not significant |

**Holm order (VERIFIED):** H-S1 0.0117 × 4 = 0.047; H-S3 0.039 × 3 = 0.117; then the two H-S2 tests, both capped at 1.0.

**Interpretation:**
- At fpb_0.05, most spurious boxes on most encounters land on real but ego-irrelevant signs. 7 of 9 encounters have a share ≥ 0.82.
- The exceptions are LM_Town13_j16147 (0.67) and LM_Town12_j15988 (0.17, the only share below 0.5). D2_Town05_j359 does not qualify (only 3 spurious frames).
- This matches the development-route GT check, but it is **not confirmed** at the family-wise level.
- At the original thresholds the share is about one half: RF-DETR original produces many non-signage spurious boxes (pooled signage share 0.40).
- The dev claim "spurious STOP boxes are mostly real non-applicable signage" therefore holds descriptively only at fpb_0.05, and is operating-point and detector dependent.

### 4.7 STOP descriptive results

**Miss rate by distance band × fog** (14 encounters, session A; acquisition poses start at 8 m, so the first band is effectively 8-15 m):
- YOLO and RF-DETR at both operating points: 0 misses at 8-25 m, except RF-DETR fpb_0.05 at 15-25 m (≤ 0.038).
- At 25-40 m: YOLO fpb 0.000-0.153; RF-DETR fpb 0.144-0.390. Both are highest at fog 90.
- At 40-60 m:

  | Detector, operating point | Miss rate range across fogs |
  |---|---|
  | YOLO fpb_0.05 | 0.503-0.632 |
  | YOLO original | 0.542-0.639 |
  | RF-DETR fpb_0.05 | 0.742-0.807 |
  | RF-DETR original | 0.252-0.374 |

- So the ranking reverses with the operating point at 40-60 m. At original thresholds RF-DETR misses far fewer distant signs than YOLO (also the development finding at manuscript thresholds).

**Spurious-frame rate and signage share:** see §4.4.

---

## 5. Descriptive-only baselines

### 5.1 HSV colour baseline

- Its single runtime output is reported as "original"; it has no threshold sweep. It is not part of any hypothesis or of SG2.
- **Miss rate:** 0.39-0.61 at 8-15 m, and 0.94-1.00 at 15-60 m, across all fogs.
- **Spurious-frame rate:** 0.200, of which only 0.17 % are signage.
- Inference pass 1 = pass 2.
- A/B flips are mostly 0, except j15186 fog 0 and isolated single flips (e.g. LM_Town12_j8125, 1 spurious flip at fogs 0 and 60).
- **Conclusion:** the HSV detector, tuned on the development route, does not function as a far-range STOP detector on these scenes.

### 5.2 Template baseline (Git LFS)

**Provenance (VERIFIED):**
- The frozen template (`results/sign_template_iou/stop_template.png` and its mask) was a Git LFS pointer on the server and locally.
- With user approval (2026-11-21 18:00 UTC), it was fetched through the LFS batch API from the repository origin.
- The SHA-256 of each downloaded object equals its pointer oid, and the sizes match:
  - template `ae65261e…`, 10,545 B;
  - mask `2705dc3b…`, 435 B.
- Evidence: `m1v2_1_stop_acq/evidence/template_lfs/verification.json`.
- Frozen threshold: 0.9361992478370667. No retuning.
- It ran after the STOP eval had completed (21:25-21:47 UTC, 2026-11-22). Code: `template_baseline_v21a.py` (sha `cca99b80…`).

**Results** (`analysis/template_descriptive.json`, sha `b6507385…`, labelled "DESCRIPTIVE ONLY (not part of H-S1..H-S3)"):
- Miss rate:
  - 8-15 m: 0.88-0.99
  - 15-25 m: 0.96-1.00
  - 25-60 m: 1.00 at every fog
- Spurious-frame rate 0.025, signage share 0.
- A/B flips 0; pass 1 = pass 2.

**Conclusion:**
- The template matcher essentially never fires on the new scenes. This is a functional failure (ASSUMED cause: scale/appearance mismatch with the development template), not a fog effect.
- It must not be presented as a fog-robustness comparison.
- It was not in the detector-stage analysis plan as frozen at 17:37Z (it was recorded there as "not run: LFS pointer"). It was added afterwards as descriptive-only: amendment A-T, §6.

---

## 6. Protocol amendments and deviations

**Timeline (all UTC).** "Outcome-blind" means no detector or model correctness outcome of that stage had been seen when the change was made.

| ID | Time | Stage | What changed | Why | Outcome-blind? | Potential impact on validity |
|---|---|---|---|---|---|---|
| **D-1** | 2026-11-19 17:36 | r2 STOP screen analysis (`analyze_r2_stop.py`, new sha `98e4f43c…`) | SG4b (sign governs the ego lane) for Town05/07 units now walks forward from the route pose nearest the sign | The online check used the first kept pose ≥ 8 m from the sign | Yes (before any analysis output; screening only, no detectors) | Low: affects only which encounters pass screening. Superseded in effect by D-3. |
| **D-2** | 2026-11-19 22:35 | r2 STOP analysis | Bug fix: `sg.align` (the pandas method) → `sg["align"]` (the column) | The analysis crashed (rc = 1) | Yes (crash; no output) | None: gate definition and threshold (SG4d ≥ 0.5) unchanged |
| **D-3** | 2026-11-19 22:40 | r2 STOP analysis | SG4b walk now starts at the route pose nearest the sign. D-1 had wrongly assumed row 0 is nearest; route CSVs run far → near. | Implements the frozen SG4b text | **No: found after the first analysis output (outcome-aware on screening).** It flipped 3 encounters to PRIMARY. | Medium in principle (selection), mitigated:<br>• screening outcome only, no detector outputs existed;<br>• applied identically to all encounters;<br>• no threshold changed;<br>• the D-3 audit (`D3_AUDIT.md`) found post-D3 accepts 12/12 true triggers and 0/54 wrong lanes;<br>• pre-fix result kept (`stop_r2_encounters.preD3.csv`, `logs/analysis.log`).<br>Report it as a disclosed outcome-aware fix to the screen. |
| **D-4** | 2026-11-19 22:42 | STOP protocol draft, before freezing | Added a fog-60 SG1 re-screen of the 9 r2 large-map encounters (screened at fog 0 only) before freezing the encounter list | Protocol consistency: the screen requires SG1 at fog 0 and 60 | Yes (before freeze; no detectors) | Positive (stricter). 4 of the 9 were dropped (j19625, j11369, j5684, j1541). |
| **A-L (v2.1a Lane)** | 2026-11-20 20:16 | Lane acquisition | World re-init (`load_world`, synchronous) before every batch; S-INIT gate ≤ 0.10 s; full re-render of 252 batches; v2.1 renders excluded and preserved read-only | v2.1 L-G3 pixel failed on 15/28 routes (fog 0). Cause: CARLA sky/cloud state depends on simulation time since `load_world`, and sessions A/B reached fog 0 at different elapsed times. Diagnostic: 8/8 pairs pass with a reload. | Yes. No inference had run on any v2.1 or v2.1a lane render. | Low. v2.1 failure evidence preserved (`evidence/v21_lg3_failure/`, preservation manifest 13,126 files). Gates and thresholds unchanged. Side effect: all fogs now render at the same simulation time after re-init, which removes a sky-state confound between fog levels (§7.3). |
| **A-G (Lane GT source)** | 2026-11-21 17:12 → 17:14 | Lane eval freeze | GT cells recomputed from the rendered route CSVs instead of design-time tables (attempt 1 failed equality) | Design-time tables differ slightly from the rendered geometry | Yes (no inference output existed) | Low: 3/2,294 in-band far cells changed membership; 1 eligibility change |
| **A-D (Lane analysis decisions)** | 2026-11-21 ~17:30 (before the analysis plan was frozen at 17:32) | Lane analysis plan | User decisions: (a) L-G3 label flips strict per route × model × fog, whole route excluded; (b) L-G5 "not evaluable" where the calibration GT has zero variance (I126) | The frozen texts left these undefined | Yes (frozen before inference outputs were read) | (a) is the stricter reading; it excluded I116. (b) relaxes 3 of 8 criteria on one calibration route only; all models pass the 5 remaining ones there, and all 8 on I032. |
| **A-S (v2.1a-S STOP)** | 2026-11-21 17:24 | STOP acquisition | Same per-batch re-init + S-INIT for STOP; 30 poses per encounter; 900 s client timeout | Same as A-L (user chose "reload every batch") | Yes (before any detector-stage render) | Low; mirrors A-L |
| **A-T (template)** | approved 2026-11-21 18:00, ran 2026-11-22 21:25 | STOP descriptive | Template baseline added as descriptive-only after fetching the LFS objects (hash-verified) | The frozen plan listed the template as "not run (LFS pointer)" | Yes (descriptive; never enters a hypothesis) | None on confirmatory results |
| **I-1 (incident)** | 2026-11-20 | STOP screen | Watchdog (900 s); 2 technical attempts → EXCLUDED_ONLINE_ERROR; resume-order fix (`INCIDENT_I1.md`) | CARLA server hang after a sensor `queue.Empty` | Yes (screening; no detectors) | Low: j4277 was a technical exclusion that counts toward the cap; j6174 GT later OK. |
| **D-5** | written 2026-11-22 before the corrected check; check 21:09 | STOP acquisition pose check | Pose comparison done in the global frame: global = recorded + O, where O is the per-unit world-origin rebase measured by a CARLA API probe (`D5_ORIGIN_TABLE.json` `70c5d276…`). Implemented as a one-line patch of the frozen check (`check_d5.py` `042829a2…`). | Large maps rebase the origin; `image.transform` is relative to the rebased origin O | Yes. No detector had run (eval and template were blocked by design until the check passed). | Very low:<br>• tolerance unchanged (0.01 m), no re-render;<br>• the API probe independently shows cameras within 7.3e-4 m of plan;<br>• O measured, not inferred from the acquisition data;<br>• original failed check preserved (manifest `6c2fef4e…`). |

**Not deviations (recorded for completeness):**
- Template A/B flips are 0.
- j15186's SG1 anomaly was recorded and left to SG2, with no special handling.
- The GPU contention log (`logs/gpu_monitor.csv`) records sharing of GPU0 with another user's job during STOP acquisition (idle-check policy, no preemption). Renders passed S-INIT, completeness and pose checks, so ASSUMED no effect beyond what SG2 measures.

---

## 7. Interpretation, scope and limits

### 7.1 Confirmatory vs descriptive

**Confirmatory (family-wise α = 0.05, frozen tests):**
- H-L1 UFLD-v2: fog-induced in-band far-lane correctness loss on 21 routes in 6 towns.
- H-L2: UFLD's loss is larger than CLRNet's and LaneATT's.
- H-S1 at fpb_0.05: YOLO misses fewer 25-40 m STOP signs than RF-DETR, with the caveats in §4.4.

**Not confirmed:**
- H-L1 for CLRNet and LaneATT.
- H-S2 (fog effect within 40 m) for both detectors.
- H-S3 (signage share).

**Descriptive only:**
- per-distance and per-tier tables;
- CLRNet's improvement under fog;
- LaneATT's 30-35 m loss at fogs 75/90;
- out-of-band floor;
- the 40-60 m STOP band;
- spurious-frame rates;
- all original-threshold STOP results;
- HSV and template;
- all sensitivity variants.

### 7.2 Scene diversity

**Lane:**
- 21 routes in 6 towns (Town03/04/05/06/07/10HD). Town04 contributes 7 and Town06 5, so towns are unbalanced. Town07 and Town10HD contribute 1 route each.
- Town-cluster CIs and leave-one-town-out checks agree with the route-level results for UFLD and for H-L2.
- Tier coverage is uneven: 2 straight, 2 mild, 4 strong-curve routes.
- The strong-curve tier is floor-limited: the mean d for UFLD is 0.03 because clear-weather far correctness is already low.
- The confirmatory set excludes all out-of-band (|heading| > 10°) cells. **The results say nothing about far-lane perception on sharp curves**, where all three models largely fail even in clear weather (floor 1-11 %).

**STOP:**
- 14 encounters in 5 towns, but 9/14 are on the large maps (Town12 5, Town13 4).
- These are a different asset set from the Town10HD development route. That is the transfer question the protocol posed, but it means the "independent scenes" are dominated by two maps.
- Town05 and Town07 contribute 2 each, Town15 1.
- There is one sign type (STOP), one weather family (ClearNoon + fog), and one time of day.

### 7.3 Model-specific failures and confounds

**Model specificity:**
- The far-lane fog loss replicates for UFLD-v2 on new scenes. It does not appear (on the H-L1 statistic) for CLRNet or LaneATT.
- This extends the §5 dev-route finding ("model-specific loss") from 1 straight route to 21 curved, junction and straight routes.
- LaneATT's descriptive 30-35 m decline at fogs 75/90 shows that "fog-invariant" is too strong for LaneATT outside 21-30 m.

**CLRNet improving in fog (UNKNOWN mechanism).** Candidate explanations, none tested:
- fog suppresses far background clutter that otherwise produces wrong lanes;
- fog changes contrast so that CLRNet's lane-existence decision fires more often (availability rises 0.78 → 0.87);
- the ClearNoon sky/sun glare at fog 0 hurts CLRNet.

Separating these would need the missing-vs-wrong failure split (§3.3) and visual inspection, which would be a new analysis.

**Cloud and lighting confound:**
- The v2.1 failure showed that CARLA sky/cloud state changes with simulation time.
- v2.1a and v2.1a-S re-initialise the world before every batch, and S-INIT verifies the same elapsed time (± 0.05 s). Every fog level and both sessions therefore render the same cloud/sun state. VERIFIED: S-INIT pass, 56/56 lane pixel pairs pass.
- This removes the time-varying sky confound *between conditions*.

It does **not** remove:
1. **Fog interaction with lighting.** CARLA fog also changes sky and ambient appearance (scattering), not only visibility. So "fog effect" means "CARLA fog-parameter effect", including global luminance and contrast changes.
2. **A single lighting condition.** ClearNoon, wind 0, one sun position. No other time of day or weather type was tested.
3. **Render instability for specific assets.** j15186 (STOP, fog 0, 0.043 ROI difference) shows that the sessions can still differ around a specific asset. The cause is UNKNOWN. It is handled by SG2 exclusion, not explained.

**Simulator-to-real gap:** all models are CULane/COCO-style models applied to CARLA renders. Nothing here addresses real-world fog.

### 7.4 Limits on generalisation

- **Statistical unit and power:**
  - Lane has n = 21 routes. The smallest attainable p is 2^-21, and the town-level uncertainty uses only 6 towns.
  - STOP has n = 14 encounters, with 3 ties in H-S1.
  - H-S1 passes Holm by a margin of 0.003.
- **Operating-point dependence:** H-S1 and H-S3 change qualitatively between thresholds. The fpb_0.05 thresholds were calibrated on the development route and do not equalise false positives on new scenes.
- **Sensitivity of eligibility:**
  - STOP confirmatory status depends on the frozen ≤ 1-flip SG2 rule. A zero-flip rule makes it descriptive.
  - Lane eligibility is robust: 1/28 routes fail with the stricter per-fog reading.
- **Distance ceilings:**
  - Lane confirmatory distances are 21-30 m.
  - STOP confirmatory distances are 25-40 m, where H-S2 shows little fog effect. Fog effects are larger at 40-60 m, but that band is descriptive.
- **Not tested here:** monitoring (Q3 and L-G7 not run), the effect of failure labels on monitors, other weather, and real data.

---

## 8. Reproducibility

### 8.1 Frozen inputs and outputs (sha256, re-hashed 2026-11-23 on the server)

| File | sha256 |
|---|---|
| `results_continuation/m1v2_r2/protocols/M1V2_1_LANE_PROTOCOL.json` | `491ba2140162930d4676de0b31155b8ab71f583b9ad00d91085430358710169f` |
| `results_continuation/m1v2_r2/protocols/M1V2_1_STOP_PROTOCOL.json` | `db17531ce6464b783860db18a05f973fd584c4e94f515cd1d120f8739012681e` |
| `results_continuation/m1v2_1a_lane/protocol/M1V2_1A_LANE_AMENDMENT.json` | `91a33c238b2590d5e31a1fe95568404c4e9064fcef2621a46e8e03628a286366` |
| `results_continuation/m1v2_1a_lane/analysis/acquisition_checks.json` | `4504531058fd9c60f72bfd825886ba6498392ce3fc01f8193a8615a7a04cb2f2` |
| `results_continuation/m1v2_1a_lane_eval/frozen/freeze.json` | `ac4aa30667f7f9664cb74d84982fdd7a477caddade379b8629ccb6af7d95ec2c` |
| `results_continuation/m1v2_1a_lane_eval/frozen/lane_gt_cells.csv.gz` | `af3f61fcb455c71757ff5fc521cf953debecd3ac0149ed856bea1b6566e0b28e` |
| `results_continuation/m1v2_1a_lane_eval/frozen/analysis_plan.json` | `070370a9316c3de83a982e782b567f715fd547494e171479a43a0719bdbc05d6` |
| `results_continuation/m1v2_1a_lane_eval/inference/lane_ufld_pass{1,2}.csv` | `5cd958a93a4cd2928c5640bc8a29d2f8f4b67584e24458f41e5e0a07b475624f` |
| `results_continuation/m1v2_1a_lane_eval/inference/lane_clrnet_pass{1,2}.csv` | `a3c8828645a879df221b67e8b89126938476a86c91ff85417f95b8a6982e7cc7` |
| `results_continuation/m1v2_1a_lane_eval/inference/lane_laneatt_pass{1,2}.csv` | `3b72a68d0a9091210daf3ac66e012a25b992c5198e5f973a8de6f09e1217489e` |
| `results_continuation/m1v2_1a_lane_eval/analysis/lane_results.json` | `ad1a82f44b378f090fd868bbcead157fd19caf652ecfd109daa2389625f469fc` |
| `results_continuation/m1v2_1a_lane_eval/analysis/LG3_label_flips.csv` | `14ff86b04c2a974b805a1d5e2a31ff2f3798be787beff72e19f581d3001c361d` |
| `results_continuation/m1v2_1a_lane_eval/analysis/LG3_routes.csv` | `d901ca84b53bc0b92b86fd856e8701f2dfa7d5832d964d50034a942057e2c54e` |
| `results_continuation/m1v2_1a_lane_eval/analysis/route_correctness_inband_far_ufld.csv` | `3e09b77f58a279be3888f277620ea14b1ab88ef36fc1db60e663d466812e6ad1` |
| `results_continuation/m1v2_1a_lane_eval/analysis/route_correctness_inband_far_clrnet.csv` | `4bc8586ce9b31cdf1cab0f5f8de6609acc856070b98fa2bbfd7c15c043de227f` |
| `results_continuation/m1v2_1a_lane_eval/analysis/route_correctness_inband_far_laneatt.csv` | `1ed44b4afee245c148faa055f5782b2b940a59be51e47ccb879b6c9e9f819423` |
| `results_continuation/m1v2_1_stop_screen/frozen/encounter_list.json` | `68926b011931b8178429aa13c511f68e473a18d22d3c16e7e9a0c502f076abfa` |
| `results_continuation/m1v2_1_stop_acq/protocol/M1V2_1A_STOP_ACQ_AMENDMENT.json` | `3920b4e7ee53334ecc2982bd53e0f7ce0e29c5b9c4f8b1f63f0a4ed6b03186dc` |
| `results_continuation/m1v2_1_stop_acq/protocol/DEVIATIONS.md` | `3cf5d47e42f021cd0ab63b75f092c62758fb2c99b9fe493615ac940ef9d436a0` |
| `results_continuation/m1v2_1_stop_acq/protocol/D5_ORIGIN_TABLE.json` | `70c5d2762a677108aecc632daeb27cea73df6fc057c5d8e43f6d532421fab0c3` |
| `results_continuation/m1v2_1_stop_acq/frozen/analysis_plan.json` | `54daab10373b4cb61727b1ec2d9d52ee923f260525b7e7d31eb22a52e093b828` |
| `results_continuation/m1v2_1_stop_acq/frozen/acq_frames.csv` | `e0941573b751fcfb68578d8240f28005d5499e816b154d48479a8c0dfbe1cd4e` |
| `results_continuation/m1v2_1_stop_acq/frozen/acq_other_signs.csv` | `41c3db7b7a807f9d7e08b83bbb8df0de4d8d3da6cafddbe1ccb2e8bd3bb124ca` |
| `results_continuation/m1v2_1_stop_acq/analysis/acquisition_checks.json` | `4d4395c2b36985cf992a7971035b28127356384e07c82c473a9e3c61fec576c0` |
| `results_continuation/m1v2_1_stop_acq/inference/stop_yolo_pass1.csv` (= pass 2) | `bf84ae2bf4a9bcbec875853f261360f74d16bb49d5462ccd5a9598b40215c64b` |
| `results_continuation/m1v2_1_stop_acq/inference/stop_rfdetr_pass1.csv` (= pass 2) | `b32b8a9aa522c402c17773708033aa9993e831a5f64307a48ccc3d4d6b76f4b7` |
| `results_continuation/m1v2_1_stop_acq/inference/stop_hsv_pass1.csv` (= pass 2) | `74163d765d9297f1ba7b266df5951feb2912c0a510c9434379506d9475f97786` |
| `results_continuation/m1v2_1_stop_acq/inference/stop_template_pass1.csv` (= pass 2) | `efde3f5d5b3e6b568aa5b013bb719a369bb787d22005673072d60e9f1f80933f` |
| `results_continuation/m1v2_1_stop_acq/analysis/stop_results.json` | `83b328c131e255f915c75a2bd17ae52a934447236a587af776b5deb19f04542a` |
| `results_continuation/m1v2_1_stop_acq/analysis/SG2_flips.csv` | `ebec4f69443f36f0be679fab8ee675f4d06c5cfdd6e5a66e707d9deb88988588` |
| `results_continuation/m1v2_1_stop_acq/analysis/stop_labels_v21a.csv.gz` | `631ef7cbe0ae71540dbf82bc78514b52fad5152d486be6291659407161a2f79c` |
| `results_continuation/m1v2_1_stop_acq/analysis/template_descriptive.json` | `b65073854744007d5791d1cf78df17cd33d26243a5b3e4ef04b6cc05df9b95d1` |
| `results_continuation/m1v2_1_stop_acq/analysis/template_labels_v21a.csv.gz` | `81ace735eeea457d9bfe05fa0c6d28677e1ee1d26a461a2c23a6555b558baf0f` |

**Code (sha256; each equals the value frozen in its protocol, amendment or plan):**

| Script | sha256 (prefix) |
|---|---|
| `continuation/m1v2_1a/lane_v21a.py` | `0d054e87` |
| `continuation/m1v2_1a/run_lane_v21a.sh` | `b7043434` |
| `continuation/m1v2_1a_eval/freeze_eval.py` | `987a4ba9` |
| `continuation/m1v2_1a_eval/infer_lane_v21a.py` | `6ff5903d` |
| `continuation/m1v2_1a_eval/analyze_lane_v21a.py` | `fd0911d8` |
| `continuation/m1v2_1a_eval/run_lane_eval.sh` | `fd0ac280` |
| `continuation/m1v2_1_stop_acq/stop_acq_v21a.py` | `106402ec` |
| `continuation/m1v2_1_stop_acq/run_stop_acq.sh` | `6c68892f` |
| `continuation/m1v2_1_stop_acq/infer_stop_v21a.py` | `c209c1ff` |
| `continuation/m1v2_1_stop_acq/analyze_stop_v21a.py` | `a314e75e` |
| `continuation/m1v2_1_stop_acq/template_baseline_v21a.py` | `cca99b80` |
| `continuation/m1v2_1_stop_acq_d5/check_d5.py` | `042829a2` |
| `continuation/m1v2_1_stop_acq_d5/run_check_d5.sh` | `bef02068` |

The analysis scripts assert their own frozen sha at start (`analyze_lane_v21a.py` line 228).

### 8.2 Commands (server; environments under `~/miniconda3/envs`)

**Re-running an analysis overwrites `analysis/` in place.** To verify, snapshot first and compare hashes. The analysis is deterministic (seeded bootstrap, exact tests).

```bash
cd ~/Do_with_collected_data/scdf
# 0) verify frozen files (read-only)
sha256sum results_continuation/m1v2_1a_lane_eval/analysis/lane_results.json \
          results_continuation/m1v2_1_stop_acq/analysis/stop_results.json \
          results_continuation/m1v2_1_stop_acq/analysis/template_descriptive.json

# 1) Lane acquisition (GPU; resumable; already COMPLETED, re-running only resumes or checks)
bash continuation/m1v2_1a/run_lane_v21a.sh
# 2) Lane freeze + inference (CPU) + gate orchestration (completed)
bash continuation/m1v2_1a_eval/run_lane_eval.sh
#    environments: scdf-carla (freeze/analysis), scdf-ufld (UFLD), scdf-laneatt (CLRNet and LaneATT)
# 3) Lane analysis (deterministic; overwrites analysis/)
cp -a results_continuation/m1v2_1a_lane_eval/analysis /tmp/lane_analysis_snapshot
cd /tmp && ~/miniconda3/envs/scdf-carla/bin/python -I ~/Do_with_collected_data/scdf/continuation/m1v2_1a_eval/analyze_lane_v21a.py

# 4) STOP acquisition (GPU; completed) and D-5 corrected acquisition check (CPU)
bash continuation/m1v2_1_stop_acq/run_stop_acq.sh
bash continuation/m1v2_1_stop_acq_d5/run_check_d5.sh
# 5) STOP detector inference x2 + analysis (CPU; env scdf-det)
bash continuation/m1v2_1_stop_acq/run_stop_eval.sh
#    analysis alone (overwrites analysis/; snapshot first):
cp -a results_continuation/m1v2_1_stop_acq/analysis /tmp/stop_analysis_snapshot
cd /tmp && ~/miniconda3/envs/scdf-det/bin/python -I ~/Do_with_collected_data/scdf/continuation/m1v2_1_stop_acq/analyze_stop_v21a.py
# 6) Template baseline (descriptive; env scdf-det)
bash continuation/m1v2_1_stop_acq/run_template.sh
```

**tmux sessions used:**
- `scdf-m1v2-1a-lane`, `scdf-m1v2-1a-lane-eval`
- `scdf-m1v2-stop-acq`, `scdf-m1v2-stop-eval`, `scdf-m1v2-stop-template`
- `scdf-d5-probe` (D-5 probe)

### 8.3 Results → code → file mapping

| Reported result | Producing code (function or section) | Output field |
|---|---|---|
| S-INIT, L-G2, L-G3 pixel (lane) | `m1v2_1a/lane_v21a.py` (check command) | `m1v2_1a_lane/analysis/acquisition_checks.json`, `LG3_pixel.csv`, `SINIT_batches.csv`, `LG2_completeness.csv` |
| GT cells | `m1v2_1a_eval/freeze_eval.py` | `m1v2_1a_lane_eval/frozen/freeze.json`, `lane_gt_cells.csv.gz` |
| Lane predictions | `m1v2_1a_eval/infer_lane_v21a.py` | `inference/lane_{ufld,clrnet,laneatt}_pass{1,2}.csv` |
| L-G3 labels, L-G4, L-G5, L-G6 | `analyze_lane_v21a.py` → `lg3`, `lg4`, `lg5`, main (L-G6) | `lane_results.json` → `L-G3` … `L-G6`; `LG3_label_flips.csv`, `LG3_routes.csv` |
| H-L1, H-L2, sensitivity | `analyze_lane_v21a.py` → `route_d` + sign-flip test + bootstrap | `lane_results.json` → `H-L1`, `H-L2`, `sensitivity_descriptive`; `route_correctness_inband_far_*.csv` |
| Lane descriptive tables | `analyze_lane_v21a.py` lines 254-262 | `lane_results.json` → `descriptive` |
| STOP pose check (D-5) | `m1v2_1_stop_acq_d5/check_d5.py` (frozen `cmd_check` + 1 line) | `m1v2_1_stop_acq/analysis/acquisition_checks.json`, `completeness.csv`, `sg1_pixel_pairs.csv`, `SINIT_batches.csv` |
| STOP detections | `m1v2_1_stop_acq/infer_stop_v21a.py` | `inference/stop_{yolo,rfdetr,hsv}_pass{1,2}.csv` |
| STOP labels (miss / spurious / signage) | `analyze_stop_v21a.py` (label builder, `iou`, lines ~61-95) | `analysis/stop_labels_v21a.csv.gz` |
| SG2 | `analyze_stop_v21a.py` (SG2 block, run blind first) | `analysis/SG2_flips.csv`; `stop_results.json` → `SG2`, `after_SG2` |
| H-S1, H-S2, H-S3 (both operating points) | `analyze_stop_v21a.py` (hypotheses block) | `stop_results.json` → `hypotheses`, `secondary_original_op_descriptive` |
| STOP descriptive tables | `analyze_stop_v21a.py` lines 216-221 | `stop_results.json` → `descriptive` |
| Template | `template_baseline_v21a.py` | `inference/stop_template_pass{1,2}.csv`; `analysis/template_descriptive.json`, `template_labels_v21a.csv.gz` |

---

## 9. Consistency audit against Sections 1-7 (`docs/FINAL_CONSOLIDATION.md`, 2026-11-19)

| # | Existing claim (location) | Status after Section 8 | Required revision |
|---|---|---|---|
| C1 | "No result here is independent validation, except the M1-Lane material, which is exploratory" (header) | **Outdated** | M1 v2.1a Lane and M1 v2.1 STOP are now confirmatory independent-scene results under frozen protocols. M1-Lane v1 (VB1 fail) stays exploratory and must be presented as the superseded first attempt. |
| C2 | §8 STOP: "not feasible: 9 independent physical-STOP intersections in 2 towns" (row 8 STOP; checklist §8 "STOP infeasible") | **Wrong now** | Large maps (Town12/13/15) made it feasible: 14 encounters, 5 towns, after screening and SG2. Rewrite §8 and the outline item 7 ("New scenes (exploratory)") to cover both tasks, confirmatory. |
| C3 | §5 / §2: CLRNet and LaneATT "availability = correctness 1.00 at every fog"; "Fog does not degrade geometry for any model" | **Dev-route only** | On new scenes, CLRNet/LaneATT availability is 0.45-0.87 and far correctness is < 1 even in clear weather. LaneATT 30-35 m correctness falls at fogs 75/90 (descriptive). Scope these statements to the straight dev route. "Fog does not degrade geometry" is UNTESTED on new scenes (failure-type split not computed). |
| C4 | §2 wording: "UFLD-v2 increasingly withholds its far lane estimate, while CLRNet and LaneATT keep producing far estimates…"; "Whether far estimates in fog are supported by visible markings cannot be determined on a straight route" | **Partly answered** | Curved, junction and mild routes now confirm UFLD's far-correctness loss (H-L1) and its model specificity (H-L2). Revise to: "On 21 independent routes, UFLD-v2's in-band far-lane correctness drops under fog (+0.35, Holm p = 0.003); CLRNet and LaneATT show no such loss on the frozen statistic." Do not say "withholds" for the new scenes until the missing-vs-wrong split is computed. |
| C5 | Lane "far-range loss … UFLD-specific" (§5 table) | **Supported** (H-L2) | Keep; cite H-L2. Add that CLRNet is descriptively *better* in fog (not hypothesised). |
| C6 | §3: "at a common 0.05 FP/frame budget YOLO has higher coverage and longer sustained range; YOLO beats RF-DETR in 35/35 paired trials" | **Supported on new scenes at fpb_0.05 (H-S1), with qualifications** | Add: (i) not significant at the original thresholds; (ii) the fpb_0.05 thresholds do not give equal FP rates on new scenes (YOLO 0.263 vs RF-DETR 0.111 spurious frames per frame); (iii) the Holm margin is narrow. Never write "at a common FP budget" for the new scenes. |
| C7 | §3: "At the manuscript thresholds RF-DETR has higher coverage at many-fold FP boxes" | **Partly supported** | New scenes at original thresholds: RF-DETR misses fewer at 40-60 m (0.25-0.37 vs YOLO 0.54-0.64; descriptive) with a spurious-frame rate of 0.66 vs 0.25. At 25-40 m there is no difference (H-S1 original: +0.008, n.s.). Wording should be distance-specific. |
| C8 | §3 GT and §3 monitoring: "spurious STOP labels mostly non-applicable signage (91 % / 88 % / 21 % / 78 %)" | **Descriptively consistent at fpb_0.05 only; not confirmed** | H-S3 is not significant after Holm (p = 0.117). Pooled signage share on new scenes: YOLO 0.62 / 0.59, RF-DETR 0.40 / 0.91 (original / fpb_0.05). State it as descriptive and operating-point dependent. |
| C9 | §4: "fog removes far outputs, not accuracy" (UFLD) | **Untested on new scenes** | Keep for the dev route. Add the missing-vs-wrong split for new scenes as a checklist item (needs approval; it is a new descriptive analysis of existing labels). |
| C10 | Implicit "fog degrades STOP detection" (dev results 5.1) | **Not confirmed within 40 m** (H-S2) | On new scenes, fog 60-90 does not systematically raise 25-40 m misses. Fog-related misses are concentrated in a few encounters and at 40-60 m (descriptive). |
| C11 | §7 monitoring findings (image-only detects fog, not failure; decision coupling) | **Unchanged, dev-route only** | Section 8 ran no monitor (L-G7 / Q3 not applicable). Do not imply monitoring was validated on new scenes. |
| C12 | §4 "M1-Lane status": Town07 "unseen-town generalisation unsupported (n = 1 route, unstable)" | **Updated** | Town07 now contributes 1 stable confirmatory lane route (I165, L-G3 pass) and 2 STOP encounters. Unseen-town generalisation is supported for Town03/04/05/06/07/10HD (lane) and Town05/07/12/13/15 (STOP), with the caveats in §7.2. The v1 Town07 instability remains "cause unknown"; v2.1a explains the *sky* instability (sim-time dependence), not the v1 vegetation one. Keep them separate. |
| C13 | §5 Corrections: "Town07 'wind-animated foliage' → cause unknown" | **Still correct**; add the sky finding | Add: the v2.1 L-G3 failure was explained (cloud state depends on sim time since `load_world`) and fixed by per-batch re-init. Do not claim this also explains the v1 vegetation instability (UNKNOWN). |
| C14 | §7 checklist: "§3 … HSV/Template … not sweepable" / outline 3: STOP models HSV, template, YOLO, RF-DETR | **Needs a caveat** | On new scenes, HSV and template are non-functional far-range detectors (§5). Present them as baselines that fail to transfer, not as fog comparisons. |
| C15 | §8 outline item 7 "New scenes (exploratory)" and §9 blocker 3 | **Outdated** | Blocker 3 is resolved: the pre-registered v2 exists. The outline needs a confirmatory Section 8 with a gates table, amendments D-1 to D-5, and the v1 failure as history. |
| C16 | §1 header "HEAD d68e1319 + uncommitted"; archives `…20261119` | **Outdated** | The archive predates all v2/v2.1/v2.1a work. It needs a refresh before the manuscript is submitted (§10). |

---

## 10. Remaining checklist before manuscript preparation

**Items needing user approval** (new analysis or compute; none was run for this report):
1. Lane failure-type split on new scenes (missing output vs wrong geometry among failed cells, per model × fog × distance).
   - Read-only tabulation of the existing `lane_labels_v21a.csv.gz`, labelled post-hoc descriptive.
   - Needed to keep or drop the "withholds output" wording (C4, C9) and to explain CLRNet's improvement in fog.
2. Optional: visual inspection of LM_Town12_j15186 fog-0 A/B frames, to describe the render difference behind its SG2 exclusion (descriptive, no re-render).
3. Optional: spurious-frame-rate-matched comparison of YOLO vs RF-DETR on the new scenes. This is a new post-hoc operating point and must be labelled exploratory. It would show how much of H-S1 is a threshold-transfer effect.

**Documentation (no approval needed beyond writing):**

4. Update `docs/FINAL_CONSOLIDATION.md`, or supersede it with a v2, using revisions C1-C16. Do not modify the frozen results.
5. Manuscript Section 8 table set:
   - gates (§2);
   - H-L1/H-L2 table (§3.1-3.2);
   - H-S1/H-S2/H-S3 table at both operating points (§4);
   - amendments table (§6).
6. Manuscript figures (from existing outputs only):
   - lane correctness vs fog per distance per model (`descriptive.by_distance_fog_inband`);
   - route-level d forest plot (`route_correctness_inband_far_*.csv`);
   - STOP miss by band × fog for both operating points;
   - per-encounter H-S1 Δ plot.
   Plotting is not new analysis, but the figures need to be generated.
7. State the H-S1 operating-point dependence, fragility and FP-rate mismatch in the abstract-level claims (§4.4).
8. State the SG2 r1-variant sensitivity (8/16 → would be descriptive) in limitations (§4.2).

**Archival and housekeeping (each needs approval):**

9. Refresh the archive (the `scdf_continuation_20261119` archive predates v2/v2.1/v2.1a) with hash verification. Exclude renders unless requested.
10. Decide whether to commit the continuation code and results (still uncommitted on `continuation/phase2`; never pushed).
11. Release the idle tmux sessions listed in §8.2, after the user confirms they are no longer needed.

**Still unresolved from Sections 1-7 (unchanged):**
- Tier B image-level reproduction.
- STOP energy/Mahalanobis on the dev route. `FINAL_CONSOLIDATION.md` §7 says "not implemented", but `results_continuation/stop_monitoring/SECTION7_COMPLETION_REPORT.md` (eval_run_3/4) reports them implemented. Reconcile the two before citing.
- Related-work preprint and venue checks (Keser, Becker, Sun et al.).
- Fourier normalisation text fix.
- Removal of the 13.89× claim.
- Lane-gate wording.
