# Section 8 follow-up: failure types, FP-matched STOP comparison, claim audit

- **Written:** 2026-11-23 (UTC)
- **Server repo:** `~/Do_with_collected_data/scdf`, branch `continuation/phase2`. Nothing committed or pushed.
- **Companion report:** `results_continuation/section8_validation/SECTION8_INDEPENDENT_SCENE_REPORT.md` (sha256 `444fb283…`), cited below as "S8".

**Status: every analysis in this report is EXPLORATORY / POST-HOC.**
- It does not replace, re-test or reinterpret any frozen hypothesis (H-L1, H-L2, H-S1, H-S2, H-S3), gate, threshold or protocol.
- The confirmatory results remain exactly as reported in S8.
- The p-values here are unadjusted and descriptive. They are not confirmatory evidence.
- No rendering, model inference or retraining was done. Inputs are frozen label and detection files, read only. Outputs are written only to `results_continuation/section8_followup/`.

**Evidence labels:**
- **VERIFIED:** computed from frozen files by the code listed in §5.
- **ASSUMED:** an interpretation that the data are consistent with but do not establish.
- **UNKNOWN:** not determinable from existing outputs.

---

## 1. Lane v2.1a failure types (F1, F1b)

**Scope:** session A, inference pass 1, the 21 confirmatory routes (after L-G3), primary label (τ = 0.30 m). The main set is in-band (|heading| ≤ 10°) at 21/25/30 m, which is the set H-L1 uses. It has 1,844 cells per model and fog.

**Failure taxonomy of a failed cell:**
- **missing:** one or both ego boundaries absent at the GT row. In the frozen labels this is identical to `available = 0`: 73,811 / 73,811 cells. VERIFIED.
- **invalid:** both boundaries present, but the frozen width/straddle check fails.
- **wrong:** both present and valid, but the perpendicular error is > 0.30 m.

**Checks:**
- The route-level d recomputed here equals the frozen `route_correctness_inband_far_*.csv` values (max abs diff 1e-16).
- The decomposition d = Δ(missing rate) + Δ(wrong rate) holds exactly per route.

### 1.1 Composition by model and fog (in-band, 21-30 m; VERIFIED, `lane/T2_…csv`)

| Model | fog | fail rate | missing share of failures | availability | correct given output present | median error of present outputs (m) |
|---|---|---|---|---|---|---|
| UFLD-v2 | 0 | 0.304 | 0.886 | 0.731 | 0.953 | 0.046 |
| UFLD-v2 | 30 | 0.723 | 0.998 | 0.278 | 0.994 | 0.078 |
| UFLD-v2 | 90 | 0.672 | 1.000 | 0.328 | 1.000 | 0.062 |
| CLRNet | 0 | 0.163 | 0.319 | 0.948 | 0.883 | 0.032 |
| CLRNet | 45 | 0.091 | 0.210 | 0.981 | 0.927 | 0.036 |
| CLRNet | 90 | 0.100 | 0.000 | 1.000 | 0.900 | 0.040 |
| LaneATT | 0 | 0.478 | 0.966 | 0.538 | 0.970 | 0.022 |
| LaneATT | 45 | 0.421 | 0.889 | 0.626 | 0.925 | 0.032 |
| LaneATT | 90 | 0.604 | 0.916 | 0.447 | 0.886 | 0.057 |

**Route-level decomposition of the frozen H-L1 statistic d** (mean over 21 routes; route-bootstrap 95 % CI, B = 10,000, seed 20261123; `lane/T4_…csv`, `lane_failure_summary.json`):

| Model | d (frozen) | Δ missing rate (fog-hi − fog 0) | Δ wrong rate | Δ correct-given-present |
|---|---|---|---|---|
| UFLD-v2 | +0.346 | **+0.394** [0.201, 0.585] | −0.048 [−0.114, 0.000] | +0.003 [0.000, 0.010] (15 routes defined) |
| CLRNet | −0.124 | **−0.103** [−0.188, −0.031] | −0.021 [−0.104, 0.052] | −0.033 [−0.112, 0.036] |
| LaneATT | +0.008 | −0.063 [−0.219, 0.077] | +0.072 [−0.002, 0.180] | +0.078 [−0.015, 0.229] (14 routes defined) |

Sign convention: d = fog-0 correctness minus fog-hi correctness, so positive d = loss. The Δ columns are fog-hi minus fog 0, so a positive Δ missing rate = more missing cells in fog.

**Pose-matched transitions:** the same route, pose and distance at fog 0 compared with fog 60, 75 and 90 (`lane/T5_…csv`).

| Model | fog-0 correct → fog-hi missing | fog-0 correct → fog-hi wrong | fog-0 wrong → fog-hi correct | fog-0 wrong → fog-hi missing | fog-0 missing → fog-hi correct |
|---|---|---|---|---|---|
| UFLD-v2 | 59.1 % (2,276 / 3,852) | 0.03 % (1) | 0 % | **100 %** (192 / 192) | 25.5 % |
| CLRNet | 0.04 % | 2.3 % (105 / 4,629) | **51.7 %** (318 / 615) | 0 % | 56.3 % (with 39.6 % → wrong) |
| LaneATT | 23.6 % | 1.2 % | 7.8 % | 86.7 % | 15.7 % |

### 1.2 Discriminative cells (F1b, `lane/T7_…csv`)

**Definition:**
- The frozen GT defines the straight-continuation baseline B3 only at 25 m (1,377 cells with a value; 825 of them B3-fail). VERIFIED.
- A discriminative cell is an in-band, 25 m cell where B3 fails, i.e. extending the near lane straight is wrong.
- There are only 181 such cells in the confirmatory set, across 10 routes, and 150 of them come from 3 routes (I049, I050, I072). So this check is small and concentrated.

| Model | correct, fog 0 → fog 90 | availability | correct given present |
|---|---|---|---|
| CLRNet, discriminative | 0.845 → **0.768** | 0.906 → 1.000 | 0.933 → 0.768 |
| CLRNet, B3-passing | 0.941 → 0.990 | 0.951 → 1.000 | 0.990 → 0.990 |
| UFLD, discriminative | 0.376 → 0.304 (minimum 0.055 at fog 15) | 0.503 → 0.304 | 0.747 → 1.000 |
| LaneATT, discriminative | 0.028 → 0.000 | 0.039 → 0.017 | — |

### 1.3 Interpretation (only where the data support it)

**UFLD-v2: the fog loss is output withdrawal.** VERIFIED.
- The whole H-L1 effect comes from missing outputs. The Δ missing rate (+0.394) exceeds d, and the wrong rate slightly *falls*.
- Under fog, UFLD's surviving outputs are almost always correct: 0.994-1.000 correct given present, and 100 % at fogs 75/90.
- Pose-matched, no fog-0 correct cell becomes wrong in fog (1 of 3,852). Every fog-0 wrong cell becomes missing.
- Missing outputs are mainly both boundaries or the right boundary. The left boundary alone is rarely missing (≤ 24 cells per fog).
- The dev-route statement "fog removes far outputs, not accuracy" therefore **generalises to the 21 independent routes for UFLD-v2**.
- Why UFLD withholds (existence-head decision vs visibility) is not established here. On the dev route the existence probability was decision-coupled (Section 7).

**CLRNet: the apparent fog improvement is mostly more outputs, plus a geometry gain on some curves. It is not evidence of better far perception.**
- About 83 % of the mean d comes from fewer missing cells. CLRNet emits both boundaries in 100 % of in-band far cells at fog 75-90, vs 94.8 % at fog 0. The wrong-rate change is not distinguishable from 0 [−0.104, 0.052].
- The route pattern is heterogeneous (VERIFIED, T4):
  1. **Availability gain:** on strong curves and I132, CLRNet's fog-0 outputs often omit a boundary. In fog they are always present:
     - I052: 0.33 → 0.94
     - I009: 0.56 → 0.97
     - I138: 0.52 → 0.97
     - I174: 0.62 → 1.00

     But on I138, I174 and I132 the newly present outputs are often wrong: correct-given-present falls 0.71 → 0.58, 0.71 → 0.61 and 1.00 → 0.75.
  2. **Geometry gain:** on several curves, CLRNet's fog-0 outputs are present but wrong, and become more often correct in fog:
     - I045: correct-given-present 0.30 → 0.89
     - I046: 0.53 → 0.84
     - I086: 0.35 → 0.57
     - I050: 0.71 → 0.89

     Pose-matched, 51.7 % of fog-0 wrong cells become correct in fog, and 2.3 % of correct cells become wrong.
- On the discriminative cells, where curvature information is needed, CLRNet gets *worse* in fog (0.845 → 0.768), and its extra fog outputs there are often wrong (correct-given-present 0.933 → 0.768). The fog "improvement" is concentrated on cells where straight continuation would also be correct (B3-passing: 0.941 → 0.990).
- **Supported reading** (descriptive): in fog, CLRNet commits to an output on every far cell. Those outputs are right where the road continues near-straight and degrade where the road bends.
- Why CLRNet's clear-weather outputs are wrong or missing on those routes is **UNKNOWN**. Untested hypotheses: clear-weather far distractors (shadows, adjacent lanes, road edges) that fog suppresses. Testing them would need image inspection or feature attribution, which was not done.
- n = 181 discriminative cells, dominated by 3 routes, so this is indicative only.

**LaneATT: d ≈ 0 hides two opposing effects.** VERIFIED.
- Fog reduces missing outputs at mid fog: availability peaks at fog 45 (0.626) and the near-range 9-15 m gain is large (9 m: 0.890 → 0.996).
- Fog also adds wrong outputs: Δ wrong +0.072.
- At 30-35 m, availability collapses at fog 90 (0.22-0.25).
- On discriminative cells LaneATT is ≈ 0 % correct in every fog, so it cannot follow far curvature even in clear weather on these routes.

**Out-of-band cells** (|heading| > 10°, 21-30 m; T1): at fog 0, 255 of UFLD's 1,088 failures are wrong positions. At fog 90 all 1,203 failures are missing (no wrong outputs). CLRNet's wrong-position failures *rise* from 483 to 687.

---

## 2. Exploratory YOLO26s vs RF-DETR-L at empirically matched FP rates (F2)

**Scope:**
- The 14 encounters after SG2 (11 PRIMARY + 3 ROI_ONLY), session A, all 7 fogs, 30 poses: 2,940 frames per detector.
- Frozen boxes with confidence ≥ 0.001 (all boxes saved by the frozen inference).
- Label definitions identical to the frozen `analyze_stop_v21a.py`.
- **Thresholds are chosen on the evaluation scenes themselves (in-sample).** That is why this is exploratory.

**Validation:**
- At the frozen thresholds this code reproduces the frozen per-encounter H-S1 miss rates (max abs diff 4.6e-5, which is rounding of the frozen JSON to 4 decimals).
- It reproduces the frozen spurious-frame rates exactly.

**FP metrics:**

| Metric | Definition |
|---|---|
| FPB (primary) | spurious boxes per frame (IoU < 0.1 to the ego GT box) |
| SFR | spurious-frame rate |
| FPB_nonsig | spurious boxes not on projected ego-irrelevant signage, per frame |
| FPB_unmatched | boxes with IoU < 0.5 per frame |

**Matching rule:** for a target rate r, each detector uses its most permissive threshold with FP ≤ r. "Nearest achievable" was run as a sensitivity and gave identical results for the anchors.

**Effect statistic:** per encounter, D = RF-DETR − YOLO miss rate at 25-40 m, mean over the 7 fogs. This is the same statistic as H-S1; positive D means YOLO misses less.

**Uncertainty:**
- exact two-sided sign test (unadjusted);
- encounter bootstrap with thresholds fixed (B = 10,000);
- encounter bootstrap with thresholds **re-calibrated inside each resample** (B = 2,000);
- leave-one-encounter-out (LOEO) calibration.

### 2.1 The frozen H-S1 operating points are far apart in FP rate (VERIFIED)

| Frozen threshold | FPB | SFR | FPB_nonsig |
|---|---|---|---|
| YOLO fpb_0.05 = 0.034 | 0.429 | 0.263 | 0.175 |
| RF-DETR fpb_0.05 = 0.292 | 0.127 | 0.111 | 0.011 |
| YOLO original = 0.041 | 0.391 | 0.249 | 0.150 |
| RF-DETR original = 0.043 | 2.697 | 0.660 | 1.620 |

On the new scenes, the frozen H-S1 comparison (fpb_0.05) puts YOLO at **3.4× RF-DETR's spurious-box rate** (15.6× for non-signage spurious boxes).

### 2.2 Matched comparisons

**Matching accuracy:**
- FPB matching is exact: |FPB_yolo − FPB_rfdetr| = 0 at every target, because there are enough boxes for fine steps.
- SFR and fog-0-calibrated variants match to within 0.002-0.13 (listed in `stop/stop_fp_matched_table.csv`).

| Comparison (FPB, all-fog calibration) | thr YOLO | thr RF-DETR | matched FPB | mean D | 95 % CI (fixed thr) | 95 % CI (re-calibrated) | YOLO / RF / ties | p (unadj.) |
|---|---|---|---|---|---|---|---|---|
| **Anchor: RF-DETR frozen 0.292, YOLO matched** | 0.351 | 0.292 | 0.127 | **−0.041** | [−0.167, 0.088] | — | 4 / 10 / 0 | 0.18 |
| **Anchor: YOLO frozen 0.034, RF-DETR matched** | 0.034 | 0.128 | 0.429 | **+0.076** | [0.026, 0.130] | — | 7 / 2 / 5 | 0.18 |
| target 0.01 | 0.793 | 0.685 | 0.010 | −0.147 | [−0.249, −0.049] | [−0.274, 0.013] | 3 / 10 / 1 | 0.092 |
| target 0.02 | 0.723 | 0.617 | 0.020 | −0.156 | [−0.262, −0.045] | [−0.295, −0.004] | 3 / 11 / 0 | 0.057 |
| target 0.05 | 0.608 | 0.444 | 0.050 | −0.196 | [−0.319, −0.065] | [−0.327, 0.042] | 3 / 11 / 0 | 0.057 |
| target 0.10 | 0.437 | 0.332 | 0.100 | −0.084 | [−0.227, 0.066] | [−0.252, 0.126] | 4 / 10 / 0 | 0.18 |
| target 0.20 | 0.177 | 0.213 | 0.200 | +0.044 | [−0.037, 0.126] | [−0.095, 0.150] | 6 / 4 / 4 | 0.75 |
| target 0.30 | 0.069 | 0.162 | 0.300 | +0.079 | [0.023, 0.137] | [−0.000, 0.146] | 7 / 4 / 3 | 0.55 |
| target 0.50 | 0.025 | 0.116 | 0.500 | +0.072 | [0.022, 0.129] | [0.019, 0.131] | 7 / 2 / 5 | 0.18 |

**Sensitivity** (full table in `stop/stop_fp_matched_table.csv`):
- **LOEO calibration:** the same sign pattern holds. Mean D is −0.130 / −0.157 / −0.181 / −0.087 at targets 0.01 / 0.02 / 0.05 / 0.10, and +0.042 / +0.076 / +0.068 at 0.2 / 0.3 / 0.5. The smallest p is 0.092.
- **Fog-0-only calibration:** same pattern. Crossover between 0.1 and 0.2 FPB.
- **SFR metric:** same pattern. Crossover near SFR 0.1-0.2.
- **FPB_nonsig** (counting only spurious boxes that are not real signs): the crossover moves lower, between 0.02 and 0.05 non-signage boxes per frame. At ≥ 0.05, YOLO misses less (+0.055 to +0.071; fixed-threshold CIs exclude 0; sign-test p ≥ 0.18).
- **FPB_unmatched:** essentially identical to FPB.

**Heterogeneity** (anchor at RF-DETR 0.292, VERIFIED per-encounter values):
- The 4 encounters where YOLO misses less are all Town13: j11100, j12673, j16147, j19359.
- The 10 where RF-DETR misses less are in Town05, 07, 12 and 15.

### 2.3 Interpretation (exploratory)

1. The frozen H-S1 result ("YOLO misses fewer 25-40 m STOP signs at fpb_0.05") is **not robust to matching false-positive rates on the new scenes**. At RF-DETR's frozen operating point, a YOLO threshold with the same FP rate misses *more* (D = −0.041, 10 of 14 encounters favour RF-DETR, not significant). VERIFIED.
2. The ranking **depends on the FP budget**:
   - RF-DETR misses less at low budgets (≤ 0.1 spurious boxes per frame; at 0.01-0.05, fixed-threshold CIs exclude 0 and 10-11/14 encounters favour RF-DETR);
   - YOLO misses less at high budgets (≥ 0.3; CIs exclude 0, about 7 vs 2-4).

   No matched comparison reaches unadjusted p < 0.05 with the sign test. With threshold re-calibration in the bootstrap, only targets 0.02 (RF-DETR better) and 0.5 (YOLO better) have CIs excluding 0.
3. **Wording consequence:** the frozen H-S1 rejection stands as a statement about the two pre-registered thresholds. It must **not** be summarised as "YOLO detects far STOP signs better than RF-DETR at a common FP budget". At matched FP rates on these scenes the comparison is budget-dependent and inconclusive.
4. Limitations:
   - in-sample threshold selection (LOEO mitigates this, with the same pattern);
   - 14 encounters;
   - one sign class;
   - FP counted only on the 2,940 evaluated frames (all with an ego sign in view; no sign-free frames);
   - "spurious" includes real ego-irrelevant signs (see the FPB_nonsig sensitivity).

---

## 3. Claim audit C1-C16 (+ C17-C19) against Sections 1-8

**Sources:**
- `docs/FINAL_CONSOLIDATION.md` (FC; written 2026-11-18 22:45 UTC by mtime, header date 2026-11-19), which is the Sections 1-7 matrix;
- the supporting reports named in FC;
- `results_continuation/stop_monitoring/SECTION7_COMPLETION_REPORT.md` (S7; 2026-11-18 23:25 UTC);
- S8 and this report.

Verdicts: **KEEP** (still correct), **SCOPE** (correct only for the stated subset), **REVISE**, **REMOVE**.

| # | Claim (where) | Evidence now | Verdict | Corrected wording for the manuscript |
|---|---|---|---|---|
| C1 | "No result here is independent validation, except M1-Lane, which is exploratory" (FC header) | S8: frozen-protocol Lane (21 routes / 6 towns) and STOP (14 encounters / 5 towns) | REVISE | "Development-route results (Sections 3-7) are not independent validation. Section 8 reports confirmatory independent-scene results under frozen protocols for lane (M1 v2.1a) and STOP (M1 v2.1); the first M1-Lane attempt failed its stability gate and is reported as exploratory history." |
| C2 | "Independent STOP scenes not feasible: 9 intersections in 2 towns" (FC §1 row 8; §7 checklist §8) | S8 §2.2: large maps gave 16 screened encounters, 14 after SG2, 5 towns | REVISE | "Small-map STOP inventory was insufficient; using the large maps (Town12/13/15) plus Town05/07, 14 independent STOP encounters in 5 towns passed screening and the blind SG2 stability gate." |
| C3 | CLRNet/LaneATT "availability = correctness 1.00 at every fog"; "fog does not degrade geometry for any model" (FC §1 row 5, §2) | F1: on new scenes CLRNet in-band far availability 0.948-1.000, correctness given present 0.874-0.927. LaneATT availability 0.447-0.626, correctness given present 0.886-0.970 and falling in heavy fog; LaneATT adds wrong outputs in fog (+0.072). UFLD's present outputs stay correct (≥ 0.953). | SCOPE + REVISE | "On the straight development route, all available outputs of all three models were geometrically correct. On 21 independent routes, UFLD-v2's outputs that survive fog remain correct (≥ 95 %), whereas LaneATT's conditional correctness declines in heavy fog and CLRNet's varies by route (exploratory, §1)." |
| C4 | "UFLD-v2 increasingly withholds its far lane estimate, while CLRNet and LaneATT keep producing far estimates…" (FC §2 wording) | F1: UFLD loss is 100 % missing outputs (Δ missing +0.394 vs d +0.346; correct given present → 1.00). CLRNet produces outputs everywhere in fog. LaneATT withholds at 30-35 m in heavy fog. | REVISE (now verified for UFLD) | "Under fog, UFLD-v2 withholds its far lane estimate rather than producing wrong ones; this holds on the development route and on 21 independent routes (H-L1 confirmatory; the failure-type split is exploratory). CLRNet keeps producing far estimates in fog; LaneATT's far availability also falls at 30-35 m in heavy fog." |
| C5 | Far-range loss is UFLD-specific (FC §5 table) | H-L2 confirmatory | KEEP + add | Keep, citing H-L2. Add: "CLRNet's far in-band correctness is higher under fog (descriptive); this is driven by output availability and, on discriminative cells, CLRNet becomes less accurate in fog (§1.3)." |
| C6 | "At a common 0.05 FP/frame budget YOLO has higher coverage…; 35/35 paired trials" (FC §1 row 3) | Dev claim unchanged. New scenes: frozen H-S1 significant at fpb_0.05, but the dev-calibrated thresholds give YOLO 3.4× RF-DETR's FPB. At matched FPB the ranking is budget-dependent (F2). | SCOPE + REVISE | Dev: keep, as "calibrated on the development pilot". New scenes: "With thresholds calibrated on the development route, YOLO26s missed fewer 25-40 m STOP signs than RF-DETR-L (H-S1, 10/11 non-tied encounters, Holm p = 0.047). These thresholds did not transfer: on the new scenes YOLO produced 3.4× more spurious boxes per frame. When false-positive rates were matched empirically (exploratory), RF-DETR missed fewer signs at low FP budgets and YOLO at high budgets, with no significant difference." |
| C7 | "At the manuscript thresholds RF-DETR has higher coverage at many-fold FP boxes" (FC §1 row 3) | New scenes, original thresholds: 25-40 m no difference (H-S1 secondary +0.008); 40-60 m RF-DETR misses 0.25-0.37 vs YOLO 0.54-0.64 at 6.9× the FPB (2.70 vs 0.39) | SCOPE | "At the original thresholds RF-DETR-L detects more distant (40-60 m) STOP signs than YOLO26s at roughly seven times the spurious-box rate; at 25-40 m the two do not differ (independent scenes, descriptive)." |
| C8 | Spurious STOP is mostly non-applicable real signage (91 / 88 / 21 / 78 %) (FC §1 row 3, §3) | H-S3 not significant after Holm (p = 0.117). Pooled signage share on new scenes: YOLO 0.62 / 0.59, RF-DETR 0.40 / 0.91 (original / fpb). | SCOPE | "On the development route most spurious STOP boxes were real, ego-irrelevant signs. On independent scenes this held descriptively at the fpb-0.05 thresholds (median per-encounter share 0.96) but was not confirmed (H-S3, Holm p = 0.12) and does not hold for RF-DETR at its original threshold (0.40)." |
| C9 | "Fog removes far outputs, not accuracy" (FC §1 row 4, UFLD) | F1: generalises for UFLD on 21 routes (exploratory split of a confirmatory effect) | KEEP + extend | "For UFLD-v2, fog removes far outputs rather than degrading their accuracy, on the development route and on 21 independent routes." Do not extend to CLRNet or LaneATT. |
| C10 | Fog degrades STOP detection (FC outline 5.1, implied) | H-S2 not confirmed for either detector (25-40 m); misses concentrated in few encounters and at 40-60 m | REVISE | "Within 40 m, fog up to the heaviest level did not systematically increase STOP misses on independent scenes (H-S2 not confirmed); fog-related misses were concentrated in a few encounters and at 40-60 m (descriptive)." |
| C11 | Monitoring findings (image-only = fog detector; decision coupling) (FC §1 row 7, §3; S7) | No monitor evaluated on new scenes (L-G7 / Q3 not run) | SCOPE | Add to every monitoring claim: "(development route only; monitors were not evaluated on the independent scenes)". |
| C12 | Town07 "unseen-town generalisation unsupported (n = 1 route, unstable)" (FC §4) | S8: Town07 has 1 stable confirmatory lane route (I165) and 2 STOP encounters | REVISE | "The first M1-Lane attempt could not support unseen-town claims (Town07 render instability). In M1 v2.1a, with per-batch world re-initialisation, routes from six towns including Town07 passed the repeat-stability gate." |
| C13 | Town07 "wind-animated foliage" → "cause unknown" (FC §5) | v2.1 L-G3 failure explained (sky/cloud state depends on sim time since `load_world`; fixed by per-batch re-init). The v1 vegetation cause remains unknown. | KEEP + add | "The v2.1 repeat-stability failure was traced to simulation-time-dependent sky state and removed by re-initialising the world before every batch; the earlier Town07 vegetation instability remains unexplained." |
| C14 | HSV and template as STOP baselines (FC outline 3; §7) | S8 §5: on new scenes HSV misses 39-61 % at 8-15 m and ≥ 94 % beyond 15 m; template misses ≥ 88 % everywhere | REVISE | "The colour (HSV) and template baselines, tuned on the development route, did not transfer to the independent scenes (template ≥ 88 % misses at every distance); they are reported descriptively and not compared under fog." |
| C15 | Outline item 7 "New scenes (exploratory)"; §9 blocker 3 (FC §8-9) | Pre-registered v2 exists and is confirmatory | REVISE | Outline 7 becomes "Independent scenes (confirmatory): design, gates, amendments D-1 to D-5, results; first attempt (exploratory, failed gate) as history". Blocker 3 is resolved. |
| C16 | FC header "HEAD d68e1319 + uncommitted"; archive `…20261119` | Archive predates all v2 work; still uncommitted | REVISE | State the archive and commit status at submission time. Archive refresh pending approval. |
| **C17** | Section 7 monitor implementation: FC §7 checklist "STOP energy/Mahalanobis not implemented (needs detector re-run)"; FC §9 blocker 4; `docs/related_work_section2.md` lines 116-117 ("STOP: not implemented"); `docs/phase2b_completion_report.md` lines 125/158 | S7 (written 40 min after FC, 23:25 vs 22:45 UTC) reports them implemented after the detector re-run: `stop_maha` (Lee 2018, Ledoit-Wolf, LOO clear calibration) and `stop_energy_top` (Liu 2020, adapted to sigmoid heads), in `results_continuation/stop_monitoring/eval_run_3` (= `eval_run_4`, identical). Runs 1/2 superseded (positional-encoding hook bug). Re-runs reproduce the frozen labels (YOLO 3,045/3,045; RF-DETR misses 3,045/3,045, spurious 3,041/3,045). | REVISE (stale) | "STOP energy (adapted from Liu et al. 2020 to sigmoid detection heads) and Mahalanobis (Lee et al. 2018) scores were computed from re-run detectors that reproduce the frozen detections (development route). Energy is near-equivalent to the decision variable (miss AUROC 0.93-1.00); Mahalanobis behaves as a fog detector (83-87 % false alarms at α = 0.05). MC-Dropout and learned introspection were not implemented (justified in S7 §2)." Also record: the RF-DETR package version differs from the original (checkpoint behaviour verified on all frames). Update FC §7 / §9 and related-work Table rows 116-117. |
| **C18** | S8 §7.3: CLRNet fog improvement, "mechanism UNKNOWN; candidates …" | F1 resolves the composition (availability, plus a route-specific geometry gain; worse on discriminative cells). The network-level cause is still unknown. | REVISE | Use the §1.3 wording above. |
| **C19** | S8 §4.4: H-S1 "not at matched false-positive rates" | F2 quantifies it (3.4× FPB; matched results budget-dependent) | KEEP + add | Add the §2.3 wording, labelled exploratory. |

**Also correct (operational, not a paper claim):** the leftover pilot GPU logger **PID 3417593 is still running**.
- It was started 5 days 16 h ago. It is a `bash` loop running `nvidia-smi` every 15 s while `pgrep -f scdf_pilot_worker` matches, and that pattern matches the loop itself.
- It last appended to `results_continuation/m1_lane_pilot/logs/gpu_samples.csv` at 17:21 UTC today (2.7 MB).
- An earlier status note in this session said it had stopped. That note was wrong because its `pgrep` pattern did not match the process.
- It was not killed. Killing it needs your approval.

---

## 4. What changes for the manuscript

**Confirmatory (unchanged from S8):**
- H-L1 for UFLD and H-L2 confirmed.
- H-S1 rejected (in favour of YOLO) at the frozen fpb_0.05 thresholds only.
- H-S2 and H-S3 not confirmed.

**Exploratory (this report), to be labelled as such in the paper:**
1. UFLD-v2's confirmed fog loss is output withdrawal, with no loss of geometric accuracy.
2. CLRNet's fog "gain" comes from committing to outputs, and it is less accurate where curvature matters.
3. LaneATT's null d masks opposing effects.
4. The STOP detector ranking is FP-budget-dependent once FP rates are matched on the new scenes. The frozen H-S1 compares unequal FP rates.

---

## 5. Reproducibility

**Code:** `results_continuation/section8_followup/code/` (sha256, `logs/code_sha256.txt`):

| Script | sha256 (prefix) |
|---|---|
| `lane_failure_types.py` | `30d79ed6` |
| `lane_b3_discriminative.py` | `ebfe7c25` |
| `stop_fp_matched.py` | `83d1ddab` |
| `run_followup.sh` | `ae3400a2` |

The scripts assert the sha256 of their frozen inputs.

**Inputs (read-only, verified unchanged after the run):**

| File | sha256 (prefix) |
|---|---|
| `m1v2_1a_lane_eval/analysis/lane_labels_v21a.csv.gz` | `9da0f464` |
| `m1v2_1a_lane_eval/analysis/lane_results.json` | `ad1a82f4` |
| `m1v2_1a_lane_eval/frozen/lane_gt_cells.csv.gz` | `af3f61fc` |
| `m1v2_1_stop_acq/analysis/stop_results.json` | `83b328c1` |
| `m1v2_1_stop_acq/inference/stop_yolo_pass1.csv` | `bf84ae2b` |
| `m1v2_1_stop_acq/inference/stop_rfdetr_pass1.csv` | `b32b8a9a` |
| `m1v2_1_stop_acq/frozen/acq_frames.csv` | `e0941573` |
| `m1v2_1_stop_acq/frozen/acq_other_signs.csv` | `41c3db7b` |

No file outside `section8_followup/` was written by this work. The only other file modified since S8 is the logger's `gpu_samples.csv`.

**Commands** (CPU, env `scdf-carla`, about 10 s in total; run in tmux `scdf-s8-followup`, STATUS `COMPLETED`, rc 0/0/0):

```bash
cd ~/Do_with_collected_data/scdf/results_continuation/section8_followup
bash code/run_followup.sh            # F1 lane_failure_types.py + F2 stop_fp_matched.py; writes STATUS.json, logs/
cd /tmp && ~/miniconda3/envs/scdf-carla/bin/python -I \
  ~/Do_with_collected_data/scdf/results_continuation/section8_followup/code/lane_b3_discriminative.py   # F1b
```

All outputs are deterministic: fixed seed 20261123, exact tests.

**Outputs:**

| Analysis | Files |
|---|---|
| F1 | `lane/T1_failure_types_by_model_band_distance_fog.csv`, `T2_inband_far_failure_types_by_model_fog.csv`, `T3_inband_far_failure_types_by_model_route_fog.csv`, `T4_route_decomposition_inband_far.csv`, `T5_posematched_transitions_fog0_to_fog60_75_90.csv`, `T6_err_perp_present_outputs_by_model_fog.csv`, `lane_failure_summary.json` |
| F1b | `lane/T7_b3_discriminative_by_model_fog.csv`, `T7b_b3_discriminative_by_model_route_fog.csv` |
| F2 | `stop/stop_fp_matched_results.json` (all comparisons, per-encounter values, validation), `stop/stop_fp_matched_table.csv`, `stop/curve_{yolo,rfdetr}.csv` (FP metrics and band miss rates vs threshold) |

**Result → code → output mapping:**

| Result | Code | Output |
|---|---|---|
| §1.1 composition table | `lane_failure_types.py` (T2) | `lane/T2_…csv`, `lane_failure_summary.json` → `inband_far_composition` |
| §1.1 decomposition table | `lane_failure_types.py` (T4 + bootstrap) | `lane/T4_…csv`, `lane_failure_summary.json` → `per_model` |
| §1.1 transitions table | `lane_failure_types.py` (T5) | `lane/T5_…csv`, `lane_failure_summary.json` → `posematched_*` |
| §1.2 table | `lane_b3_discriminative.py` | `lane/T7_…csv`, `T7b_…csv` |
| §2.1 table | `stop_fp_matched.py` (validation block) | `stop/stop_fp_matched_results.json` → `validation_vs_frozen` |
| §2.2 table | `stop_fp_matched.py` (anchors, grid, LOEO, re-calibrated bootstrap) | `stop/stop_fp_matched_results.json` → `comparisons`, `boot_ci95_recalibrated_FPB_allfogs`; `stop/stop_fp_matched_table.csv` |

---

## 6. Remaining checklist (each item needs approval where marked)

1. Apply C1-C19 wording when drafting. Supersede `docs/FINAL_CONSOLIDATION.md` with a v2 document; do not edit the original. Update the stale `related_work_section2.md` rows (C17).
2. Generate manuscript figures from existing outputs:
   - route d forest plot;
   - UFLD failure-type composition by fog;
   - CLRNet availability vs correct-given-present;
   - STOP miss vs FPB curves (`stop/curve_*.csv`) with the frozen operating points marked.
3. **Approval:** stop the leftover logger PID 3417593.
4. **Approval:** refresh the archive (it predates v2) with hash verification; decide on a commit.
5. **Approval (optional):** visual inspection of CLRNet fog-0 wrong outputs on I045/I046 and of the j15186 fog-0 A/B frames, to describe (not test) the mechanisms left UNKNOWN.
6. Unchanged open items:
   - Tier B image reproduction;
   - preprint and venue checks;
   - Fourier normalisation text;
   - removing the 13.89× claim;
   - lane-gate wording.
