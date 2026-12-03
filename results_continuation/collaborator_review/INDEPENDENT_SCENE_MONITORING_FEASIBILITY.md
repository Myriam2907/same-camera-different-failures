# Independent-scene monitoring: feasibility and proposed frozen protocol (item P1-8)

Status: **UNRESOLVED, proposal only.** Nothing here was launched. No monitor score or monitoring outcome was computed on any independent scene.
Counts below come from frozen label and output files that earlier stages already analysed (failure counts), or from file metadata.
The protocol in §5 is a **draft**: it is not frozen, has no hash, and must be reviewed and approved before any score is generated.

## 1. What exists

| Asset | Content | Source |
|---|---|---|
| Lane renders | 12,600 RGB frames; 21 retained routes × 50 poses × 7 fogs (session A) = 7,350, session B repeats (fogs 0, 60) = 2,100; 7 further routes not retained or descriptive/calibration (3,150) | `m1v2_1a_lane/renders/` |
| STOP renders | 4,320 RGB frames; 14 retained encounters × 30 poses × 7 fogs = 2,940 (session A); session B 960 | `m1v2_1_stop_acq/renders/` |
| Lane saved outputs | per model (UFLD-v2, CLRNet, LaneATT), per cell: `left_x`, `right_x`, `n_lanes` at rows for 9, 15, 21, 25, 30, 35 m | `m1v2_1a_lane_eval/inference/lane_*_pass1.csv` (identical to pass 2) |
| STOP saved outputs | all raw boxes with confidence down to 0.0010 (YOLO) and 0.0056 (RF-DETR): `x1,y1,x2,y2,confidence`; HSV and template outputs | `m1v2_1_stop_acq/inference/stop_*_pass1.csv` |
| Labels | lane: `analysis/lane_labels_v21a.csv.gz` (221,887 rows; `available`, `fail`, `inband`, `err_perp_m`); STOP: `analysis/stop_labels_v21a.csv.gz` (miss/spur per op), `frozen/acq_frames.csv` (GT, distance) | frozen |
| Oracles | fog level, true distance (`distance_m`, `camera_range_m`) | frozen |
| Calibration material | clear (fog 0) session-A frames of every unit; 2 lane calibration routes (I032 Town04, I126 Town06; 100 clear frames) | renders |

## 2. Scores: available now vs missing dependency

| Monitor (M0 name) | Needs | Available from saved outputs? |
|---|---|---|
| RMS contrast, dark channel, pooled spectral distance, brightness |z| | the PNG only (CPU) | **yes** (10,290 images; the M0 run computed 3,045 images in ≈ 10 s on this server by file times, so < 1 min expected) |
| NIQE, BRISQUE | PNG + pyiqa (CPU) | yes, but post hoc and poor on the development route; not proposed |
| Missing-output indicator (lane), no-accepted-box indicator (STOP) | saved boxes / `left_x`,`right_x` | **yes** |
| STOP max. confidence, confidence gap, #candidates, #accepted | saved boxes | **yes** |
| STOP box-level confidence (correct vs spurious accepted boxes) | saved boxes + frozen GT | **yes** |
| STOP track loss, unsupported boxes | previous frames within 2 m of travel | **no, not as defined**: independent STOP poses are on average 1.11–1.79 m apart per encounter (mean 1.74 m; lane poses 1 m), so the 2 m window holds 0–1 frames; the score changes meaning |
| Lane width instability | previous 4 frames at 0.5 m | not as defined (1 m spacing); width at one row exists but the definition would change |
| UFLD existence probability, margin, MSP, energy, lane reach | anchor-level outputs | **no** (not saved). Lane reach ≡ the availability indicator (P0-4), so it is available only in that degenerate form |
| CLRNet / LaneATT confidences | per-lane scores | **no** (not saved) |
| STOP energy, Mahalanobis | logits, backbone features | **no** (need re-inference; the feature-extraction code exists for the development route) |

Re-inference estimates (not measured here): in the frozen lane run each model's pass 1 appeared 11–20 min after the 17:14 freeze (file times, 2026-11-21; the models may have run concurrently) and each STOP detector pass 2–5 min after release at 21:10 on 2026-11-22, with passes byte-identical, so re-extracting anchor-level outputs and logits is plausible in about an hour of GPU time plus CPU feature work. This needs separate approval and was not attempted.

## 3. Independent calibration options

| Option | Description | Verdict |
|---|---|---|
| A. Leave-one-town-out (LOTO) clear-frame calibration | for each held-out town fit every z-score, reference profile, Gaussian and alert threshold on the **fog-0 session-A frames of the other towns' units** | **recommended primary.** Lane has 6 towns (3, 7, 4, 5, 1, 1 routes), STOP 5 towns (2, 2, 5, 4, 1 encounters); each held-out town is a different map, so calibration never sees an evaluation scene. Drawback: Town07/Town10HD (lane) and Town15 (STOP) are single-unit towns, so those folds are one unit |
| B. Frozen transfer from the development route | use thresholds and reference statistics frozen from the Town10HD development recordings, unchanged | secondary: it tests exactly what the paper's monitors would do elsewhere. Town10HD also contains lane route I174, so that route must be excluded from this variant. Note the frozen development STOP z-scores are distance-band conditioned (P0-3) and cannot be reused as is |
| C. The 2 lane calibration routes only | 100 clear frames, mild curves, no in-band far cells | too small and unrepresentative; sanity check only |
| D. Session-B fog-0 frames | repeats of the same poses as session A | **not independent** (same poses and scene), exclude |
| E. Leave-one-variant-out as in M0 | other lateral variants of the same scene | not applicable: independent units have no lateral variants; the M0 scheme is in-scene calibration |

Two rules that differ from M0 and should be fixed in advance: (i) **no distance-band conditioning** of normalisation or thresholds; (ii) calibration populations are reported both **label-free (all clear frames)** and **success-only (clear non-failure frames)**, because 44 % of UFLD in-band far frames already fail at fog 0 on the independent routes (331 of 752 frames), so a "5 % of clear frames" budget is a budget on a population that is mostly failures.

## 4. Eligible scenes and label supply (counts of existing frozen labels)

Lane (21 retained routes, 6 towns, session A, in-band cells at 21–30 m; 1,844 cells and 752 frames per fog):
- UFLD-v2: frames with ≥ 1 failed in-band cell by fog 0…90: 331, 550, 668, 657, 692, 687, 712 of 752 (`data/A3_feas_ufld_inband_frames_by_fog.csv`); 17 of 21 routes have both classes. Failure type: missing 496 → 1,240, wrong 64 → 0.
- CLRNet: failed cells 301/342/307/167/167/178/185 per fog, of which wrong 205/216/196/132/156/175/185 (≥ 30 per fog, testable).
- LaneATT: failed cells 882/907/813/776/853/990/1,113, of which wrong 30/71/52/86/95/107/94 (testable at fog ≥ 15).
- UFLD wrong-output cells: 64 at fog 0, ≤ 15 elsewhere: **not testable** (below the 30-per-stratum support rule).

STOP (14 retained encounters, 5 towns; 11 primary, 3 ROI-only; session A; frozen op fpb 0.034 / 0.292):
- Per fog (420 frames): YOLO misses 89, 78, 83, 93, 97, 103, 115; spurious frames 130, 109, 110, 102, 108, 104, 111. RF-DETR misses 140, 143, 144, 137, 144, 155, 171; spurious frames 52, 44, 45, 47, 48, 45, 46.
- 25–40 m only (118 frames per fog): YOLO misses 2, 0, 0, 1, 2, 5, 18; RF-DETR 22, 24, 24, 17, 21, 30, 46. YOLO's 25–40 m misses (28 in total) cannot support per-fog strata.
- Misses are overwhelmingly no-box (YOLO 28 of 28 at 25–40 m; RF-DETR 182 of 184); misses with a box present: 0–5, **not testable** as a separate target.
- Failures change little with fog (fog 0 vs 90: YOLO 89 → 115 misses), so within-fog strata are dominated by distance and scene; the fog oracle is uninformative here.

## 5. DRAFT frozen protocol M2-IND (not frozen, not approved)

**Purpose.** Test, on scenes not used to design the monitors, whether the development-route monitoring conclusions hold: (a) image-only scores do not beat the distance oracle once fog and distance are held fixed; (b) confidence-type scores add nothing beyond the accept/reject decision for misses; (c) confidence does carry information about the correctness of an accepted output; (d) clear-weather alert budgets transfer.

**Units and strata.** Unit = route (lane, n = 21) or encounter (STOP, n = 14). Poses, fogs, cells are never independent units. Primary strata: fog ∈ {15, …, 90} pooled over fog and also each fog; fog 0 is used for calibration folds and for the budget check.

**Targets (frozen labels only; no new labelling).**
- T-L1: UFLD-v2 and LaneATT missing output at in-band cells 21–30 m (`available = 0`); the missing-output indicator is the baseline and equals the target, so T-L1 is evaluated only for *output-free* scores (image-only, oracles).
- T-L2: wrong output among output-present in-band cells (`available = 1 & fail = 1`) for CLRNet and LaneATT; scores: image-only, oracles, and (stage 2) the model's own per-lane confidence.
- T-S1: STOP miss at all distances 8–60 m, YOLO and RF-DETR at fpb (primary) and original (secondary).
- T-S2: accepted box correct (IoU ≥ 0.5) vs spurious (IoU < 0.1), box level, at fpb, score = box confidence.

**Monitors (7).** (1) missing-output / no-box indicator; (2) STOP max. confidence; (3) RMS contrast (full frame); (4) dark channel (full frame); (5) pooled spectral distance; (6) box-level confidence (T-S2 only); (7, stage 2, needs re-inference) UFLD existence probability for T-L1 and CLRNet/LaneATT confidence for T-L2. Oracles: fog level and true distance, both orientations reported, with the orientation fixed in advance as "higher distance = riskier" for misses and lane failures and the opposite sign reported alongside (so no orientation is chosen from outcomes). A random score. Justification: (3)–(5) were the pre-designated primary image monitors in the M0 protocol; (1), (2), (6) are free of new inference and test the decision-coupling claim directly; NIQE/BRISQUE (post hoc, below chance), energy and Mahalanobis (re-inference), and the track-loss family (pose spacing) are excluded.

**Calibration.** LOTO (option A) primary; frozen transfer (option B) secondary. Every fitted quantity (z-score mean/SD, spectral reference profile, thresholds) is computed from fog-0 session-A frames of other towns only, with no true-distance conditioning. Alert threshold = (1 − α) quantile with "higher" interpolation, alert if strictly greater, α ∈ {0.05, 0.10}; ties and discrete scores are reported (P0-2).

**Pre-specified hypotheses (family of 5, Holm).**
- M-H1: for T-S1, max. confidence exceeds the no-box indicator by at most 0.02 AUROC (per-encounter ΔAUROC; upper bootstrap bound < 0.02). A failure to hold would revise the decision-coupling claim.
- M-H2: for T-S2, per-encounter box-level AUROC > 0.5 (encounters with ≥ 5 spurious boxes; one-sided exact sign-flip test; YOLO and RF-DETR as two tests).
- M-H3: for T-S1 and T-L1, the best pre-designated image monitor does not exceed the better orientation of the distance oracle within fog strata (route-level ΔAUROC; two-sided sign-flip; reported as estimation with CIs because "no better than" is not rejectable by a test).
- M-H4: realised clear-weather alert rate under LOTO at α = 0.05 lies in [0.02, 0.10] for every pre-designated monitor (unit-level; descriptive criterion, no p-value).
- Everything else (T-L2, stage-2 scores, fog-stratified results, success-only calibration, frozen transfer) is exploratory.

**Statistics.** Per-unit AUROC/AUPRC where both classes have ≥ 10 frames (cells for lane); route/encounter bootstrap and town-cluster bootstrap CIs (B = 10,000, seed to be fixed); pooled support rule ≥ 30 per class; leave-one-town-out sign check; AURC and alert recall/false-alert rates per fog.

**Gates.** L-G7 leakage: score tables contain no GT, label, distance or fog column (checked as in `m0.py` provenance test); scores computed twice, byte-identical; calibration folds contain no frame of the evaluated town (asserted); label files not opened during score generation.
Stopping: < 10 units with both classes from ≥ 3 towns → descriptive only.

**Order of operations (what makes it blind).** (1) Review and approve this draft; (2) freeze protocol, code and the hashes of labels, renders and saved outputs; (3) smoke-test on synthetic frames only; (4) generate scores from images and saved outputs **without joining labels** and freeze the score-table hashes; (5) join labels and analyse once; (6) report all results, including nulls.

**Deviations from M0 to disclose.** LOTO instead of leave-one-variant-out; no distance-band conditioning; fixed monitor list; per-unit analysis; Holm across a stated family.

**Approvals needed.** CPU image features (10,290 frames) and analysis: small. Stage 2 (re-inference for anchor-level and per-lane confidences, STOP logits): GPU or long CPU run, needs a separate yes. Anything touching the frozen directories: none planned; outputs would go to a new directory.

## 6. Assessment

- A **useful, small** independent-scene monitor evaluation is feasible **now** with no new rendering and no new inference: image-only monitors, the missing-output/no-box baselines, STOP confidence and box-level confidence on 14 encounters, plus image-only monitors on 21 lane routes.
- It cannot, without re-inference, evaluate UFLD existence probability, energy, Mahalanobis, CLRNet/LaneATT confidence, or lane reach other than as the availability indicator.
- Wrong-output monitoring is testable for CLRNet and LaneATT lanes and for STOP boxes, not for UFLD (too few wrong outputs) and not for STOP misses-with-box.
- Power is limited: 14 STOP encounters, 28 YOLO misses at 25–40 m, towns of one unit; the realistic claim is an estimate with wide intervals, not a confirmation of a ranking.
