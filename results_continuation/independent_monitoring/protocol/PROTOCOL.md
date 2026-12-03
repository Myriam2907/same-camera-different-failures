# Protocol IMON-1: CPU-only independent-scene monitoring evaluation

Frozen by `imon.py freeze` (sha256 of this file, of `code/imon.py`, of every input and of every PNG used are in `protocol/protocol_frozen.json`) **before any score is computed and before any label is joined to a score**.
Basis: `collaborator_review/INDEPENDENT_SCENE_MONITORING_FEASIBILITY.md` §5 (draft), refined here. Evidence class: the monitors were designed on the development route; the independent scenes were never used to design, select or tune a monitor. Confirmatory status applies only to M-H2; everything else is estimation or exploratory and says so.

## 1. Scope and constraints
CPU only. No rendering, no model inference, no retraining. Inputs are existing PNG renders and saved predictions. No frozen file is modified; outputs go to `results_continuation/independent_monitoring/`. No manuscript edit, commit or push.
Not done in this stage (deferred): UFLD existence probability, CLRNet/LaneATT confidences, STOP energy/Mahalanobis (need re-inference); frozen development-route transfer calibration (option B); NIQE/BRISQUE; track-loss, unsupported-box and width-instability scores (pose spacing differs from the development route).

## 2. Units and frames
- Lane: the 21 retained routes (`lane_results.json` L-G6), 6 towns, session A, 7 fogs (0, 15, 30, 45, 60, 75, 90), all 50 poses per route (poses = PNG file names `NNN.png`; the label key `pose` equals the integer of the file name). 7,350 frames.
- STOP: the 14 SG2-retained encounters (`stop_results.json` after_SG2; 11 primary, 3 ROI-only), 5 towns, session A, 7 fogs, 30 poses. 2,940 frames per detector.
- Statistical unit: route or encounter. Poses, fogs, cells and boxes are never independent units. Session B is not used.
- Town = the second token of the unit name.

## 3. Failure definitions (frozen label files; no new labelling)
- **T-L1 (missing output):** lane cell (21, 25, 30 m, in-band, eligible; 1,844 cells per model and fog) with `available = 0`. Models: UFLD-v2, CLRNet, LaneATT, each separately.
- **T-L2 (wrong output given an output):** among cells with `available = 1`, `fail = 1` (perpendicular error > 0.30 m or invalid geometry; the frozen primary lane label).
- **T-S1 (STOP miss):** frame with no accepted box having IoU ≥ 0.5 with the ego-sign GT box (`miss_<op>` in `stop_labels_v21a.csv.gz`), all 8–60 m, YOLO26s and RF-DETR-L, operating points `fpb_0.05` (primary; thresholds 0.034 / 0.292) and `original` (secondary; 0.041 / 0.043). Misses are split into no-accepted-box misses and box-present misses; the latter are only counted (too few to test).
- **T-S2 (box-level correctness):** every accepted box (confidence ≥ operating-point threshold) with IoU ≥ 0.5 to the ego box is *correct*, with IoU < 0.1 *spurious*; boxes with IoU in [0.1, 0.5) are excluded from T-S2 and counted. Failure = spurious. Sensitivity variant: spurious boxes overlapping (IoU ≥ 0.1) a projected other traffic sign are removed.
- **E-S2 (exploratory):** among frames with ≥ 1 accepted box, frame has a spurious box (`spur_<op>`).
Missing outputs and incorrect outputs are always separate targets; they are never pooled into one "failure".

## 4. Monitors and score directions (all fixed here; higher score = more likely failure; never flipped after seeing outcomes)
| Name | Score | Source |
|---|---|---|
| `contrast` | −std of grey image (0–1) | PNG |
| `dark` | mean of the 15×15 min-filtered per-pixel channel minimum (0–1) | PNG |
| `spec` | L1 distance between the frame's normalised radial log-power profile (360 bins; as `m0.radial_profile`, profile / sum) and the mean profile of the calibration frames | PNG |
| `maxconf` (STOP) | 1 − maximum confidence over all saved boxes of the frame (0 confidence if none) | saved boxes |
| `nobox` (STOP) | 1 if no accepted box at the operating point, else 0 (missing-output baseline) | saved boxes |
| `fail_score` (T-S2) | 1 − box confidence | saved boxes |
| `o_dist` | oracle: true distance to target (`camera_range_m` lane cell; `distance_m` STOP) | GT, not deployable |
| `o_dist_rev`, `o_fog_rev` | the opposite orientation of each oracle, reported alongside; the "better orientation" max(AUROC, 1 − AUROC) is the comparison oracle | |
| `o_fog` | oracle: fog level | not deployable |
| `rnd` | uniform random, `numpy default_rng(20261126)` | |
For lane T-L1 the missing-output indicator equals the target (AUROC = 1 by definition) and is reported as the baseline by definition, not as a result. `contrast`, `dark`, `spec` are the pre-designated primary image monitors of the development-route protocol (M0); `maxconf` and `nobox` test the decision-coupling claim; no other monitor is evaluated. Scores are never selected by outcome ("best of k" is not reported).
Lane monitors use the frame score of the cell's frame.

## 5. Calibration: leave-one-town-out (LOTO), label-free
For each held-out town T (lane and STOP separately): every fitted quantity is computed on the **fog-0 session-A frames of the units of all other towns**, all poses, no label used, **no distance-band conditioning**: (i) the reference spectral profile, (ii) mean and SD (ddof 0, floor 1e-12) of each of `contrast`, `dark`, `spec` for z-scoring, (iii) alert thresholds at α ∈ {0.05, 0.10} = `np.quantile(z_cal, 1 − α, method="higher")`; alert iff z > threshold (strict). Frames of T are scored with these parameters. No frame of T enters its own calibration. Ties and discrete values are reported where they occur. `maxconf`/`nobox` are uncalibrated (the detector threshold is the alert rule) and are reported as scores only.
A success-only calibration, the development-route frozen transfer and a distance-band-conditioned calibration are **not** run.

## 6. Metrics, denominators, uncertainty
- AUROC (Mann–Whitney, average ranks) and AUPRC (average precision, ties grouped; random = prevalence), definitions as in `continuation/monitoring/m0.py`.
- **Pooled** (all units' cells/frames together): needs ≥ 30 failures and ≥ 30 non-failures; AUROC CI by unit bootstrap (B = 1,000, seed 20261126). Scopes: fog 0–90 and fog 15–90.
- **Per unit** (route/encounter): AUROC and AUPRC if the unit has ≥ 10 of each class; the headline is the mean over eligible units (unweighted) with percentile unit-bootstrap and town-cluster bootstrap 95 % CIs (B = 10,000, seed 20261126); also the count of eligible units, units with AUROC > 0.5, and per-unit values. Within-fog values use each (unit, fog) stratum with ≥ 10 of each class (fog 15–90), averaged over fogs within unit first.
- **Alert rates:** alert rule §5. Per fog and pooled over units: n, failures, non-failures, alerts, false alerts, true alerts, **false-alert rate = false alerts / non-failure cells (lane) or frames (STOP)**, recall = true alerts / failures. **Clear-weather realised alert rate** = alerts / all fog-0 frames (label-free; the denominator is all clear frames, nominal α), per unit and pooled.
- Support-rule failures are reported as "not supported", never imputed.

## 7. Hypotheses and decision rules (frozen)
- **M-H2 (the only confirmatory family; 2 tests, Holm):** box-level confidence carries information about correctness of accepted boxes at the primary operating point: per encounter, AUROC of `fail_score` for spurious vs correct boxes (encounters with ≥ 5 of each); H0: the encounter AUROCs are symmetric about 0.5; one-sided (AUROC > 0.5) exact sign-flip permutation test of the mean (AUROC − 0.5) over eligible encounters; YOLO and RF-DETR are the two tests, Holm-adjusted. Original operating point and the non-signage variant are descriptive.
- **M-H1 (estimation with a pre-set criterion):** on T-S1, per encounter with ≥ 10 misses and ≥ 10 non-misses, Δ = AUROC(`maxconf`) − AUROC(`nobox`); criterion "confidence adds no information beyond the accept/reject decision": upper 95 % unit-bootstrap bound of the mean Δ < 0.02. AUPRC Δ reported.
- **M-H3 (estimation):** within fog (15–90), per unit, AUROC of each image monitor minus the better orientation of the distance oracle, for T-L1 (each model) and T-S1 (fpb); mean over eligible units with unit and town-cluster CIs. No significance test (a "no better than" claim is not testable by rejection); interpretation: CI entirely below 0 = oracle better; CI containing 0 = indistinguishable; above 0 = image monitor better.
- **M-H4 (descriptive criterion):** pooled clear-weather alert rate of each image monitor at α = 0.05 lies in [0.02, 0.10], for lane and STOP frames.
- Everything else (T-L2, E-S2, per-fog tables, α = 0.10, original operating point, other targets) is exploratory; no multiplicity adjustment; effect sizes are descriptive.

## 8. Procedure and gates
1. `freeze`: this protocol, code sha, input sha, per-PNG sha (this file's hash is in `protocol_frozen.json`).
2. `scores --pilot` (run twice, `--tag` for the second pass) on 2 lane routes (I003_Town03, I035_Town04) and 2 STOP encounters (ALT_Town05_j1930_s533, LM_Town12_j5463), all fogs; `align --pilot`: finite values, image shape 1280×720, every label key present in the score tables, GT range present, profile sums = 1, determinism (two passes byte-identical), runtime. **No performance metric is computed on pilot outputs and the pilot does not change the protocol.** A technical failure is fixed only by a dated amendment that does not touch definitions in §3–§7.
3. Full `scores` (all PNG hashes verified against the manifest) twice; byte-identical required; `align`; `freeze_scores` (sha of score tables).
4. `analyze --smoke` on the full scores with labels **permuted within unit** (checks that the code runs; written to `smoke/`; not reported as results). The code must run without error.
5. `analyze` (real labels, once), `figures`.
6. Gates: leakage (score tables contain no GT/label/distance/fog column other than the keys `unit, town, fog, pose`); LOTO assertion (cal frames exclude the held-out town; asserted in code by construction); determinism (two score passes byte-identical).
7. Deviations and amendments are listed in `protocol/AMENDMENTS.md` with time and reason; none may change a definition after scores are frozen.

## 9. Reporting
All results are reported including nulls, with denominators, support counts and CIs. Limitations to state: 14 encounters / 21 routes, single-unit towns, same simulator and render pipeline, STOP misses at 25–40 m too few for YOLO, labels derived from GT with the frozen rules, development-route monitor design.
