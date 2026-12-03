# Independent-scene monitoring evaluation (IMON-1): scientific summary

2026-11-26 (UTC). CPU only. No rendering, model inference, retraining, manuscript edit, commit or push; no frozen evidence modified.
Protocol: `protocol/PROTOCOL.md`, frozen 16:43:33 UTC (sha `1e471710…`; code `5836ab63…`; 10,290 PNG hashes; all input hashes) **before any score or label join**. Evidence class: monitors designed on the development route, evaluated here on scenes never used to design them. Only M-H2 is confirmatory; everything else is estimation or exploratory.

## 1. What was run
- Units: 21 lane routes (6 towns), 14 STOP encounters (5 towns), session A, 7 fogs: 7,350 lane frames, 2,940 STOP frames per detector.
- Monitors: RMS contrast, dark channel, pooled spectral distance (image-only, leave-one-town-out clear-frame calibration, no distance conditioning); STOP maximum confidence; the missing-output / no-accepted-box baseline; box-level confidence; distance and fog oracles (both orientations); random.
- Targets, kept separate: lane **missing output** (T-L1) vs **wrong output given an output** (T-L2); STOP **miss** (T-S1; 95–100 % of misses at fpb are no-box) vs **spurious accepted box** (T-S2, box level).
- Deferred (need re-inference): UFLD existence probability, CLRNet/LaneATT confidence, STOP energy/Mahalanobis.

## 2. Runtime, checks, deviations
| Step | Result |
|---|---|
| Freeze (incl. hashing 10,290 PNG) | 1.8 s |
| Pilot (2 lane routes + 2 encounters, 1,120 frames) | 2.9 s; 2.5 ms/frame on 48 workers; alignment PASS (0 missing label keys, 0 cells without GT range, shapes 1280×720, profiles finite and normalised, no leakage columns); two passes byte-identical |
| Full scores (10,290 frames, hashes re-verified) | 18.5 s; second pass byte-identical; alignment PASS |
| Smoke (labels permuted within unit) → analysis → figures | all ran; whole tmux run 170 s end to end (`logs/full_run.log`) |
The pilot was used only for technical checks; no performance metric was computed on pilot scores and nothing was tuned. **One amendment (A1)**: the permuted-label smoke test on pilot scores exposed a column collision (`town`) in the STOP label merge; fixed before any real outcome existed (`protocol/AMENDMENTS.md`, code sha `7a1edcd4…`). No definition in §3–§7 changed.

## 3. Results (all numbers from `analysis/*.csv`; unit bootstrap B = 10,000, town-cluster CIs in the CSVs)

**Missing outputs vs incorrect predictions (counts).** Lane in-band cells per model: 12,908. Missing: UFLD 7,501, LaneATT 5,799, CLRNet 382. Wrong given an output: CLRNet 1,265 of 12,526, LaneATT 535 of 7,109, UFLD 86 of 5,407 (too few: 1–3 eligible routes). STOP misses (fpb): YOLO 658 (626 no box, 32 box present), RF-DETR 1,034 (1,032 / 2).

**M-H2 (confirmatory): box confidence carries information about correctness of accepted boxes: SUPPORTED.** Per-encounter AUROC of 1 − confidence for spurious vs correct boxes at fpb: RF-DETR mean 0.852 (11 of 11 eligible encounters > 0.5; sign-flip p = 0.0005, Holm 0.0005), YOLO 0.842 (12 of 12; p = 0.0002, Holm 0.0005). Pooled 0.849 [0.809, 0.889] and 0.828 [0.769, 0.871]. Descriptive: original thresholds 0.859 / 0.840; excluding spurious boxes that overlap another traffic sign: 0.949 (RF-DETR, only 33 such boxes) and 0.917 (YOLO). The distance oracle is below 0.5 here (boxes nearer the sign are more often spurious).

**M-H1 (decision coupling): holds for RF-DETR, only approximately for YOLO.** AUROC(max. confidence) − AUROC(no-box baseline), mean over 14 encounters, 95 % unit-bootstrap CI: RF-DETR fpb +0.001 [0.000, 0.002] (criterion upper < 0.02 met; pooled 1.000 vs 0.999); YOLO fpb +0.027 [0.005, 0.060] (criterion not met; pooled 0.993 vs 0.976, 32 box-present misses); original thresholds YOLO +0.023, RF-DETR +0.122 [0.041, 0.233] (8 encounters; 77 box-present misses). Confidence adds essentially nothing when misses are absences of output, and a small amount when some misses have a box.

**Image-only monitors do not predict failure within a fog level (M-H3): replicated.** Pooled AUROC over fogs 0–90 [unit-bootstrap CI]:
| Target | contrast | dark channel | spectral | distance oracle | fog oracle |
|---|---|---|---|---|---|
| STOP miss YOLO fpb | 0.479 [0.40, 0.57] | 0.494 | 0.487 | 0.941 | 0.540 |
| STOP miss RF-DETR fpb | 0.510 [0.45, 0.56] | 0.537 | 0.523 | 0.933 | 0.525 |
| Lane missing UFLD | 0.629 [0.56, 0.69] | 0.617 | 0.562 | 0.692 | 0.612 |
| Lane missing LaneATT | 0.534 | 0.646 | 0.502 | 0.677 | 0.526 |
Within fog (15–90), per unit, image AUROC minus the better orientation of the distance oracle: −0.26 to −0.64 for every image monitor and target with ≥ 3 eligible units, and every 95 % CI lies below 0 (e.g. STOP RF-DETR contrast −0.435 [−0.58, −0.31], n = 12 encounters; UFLD contrast −0.280 [−0.38, −0.16], n = 16 routes). Pooled over fogs, per-route mean AUROC for UFLD missing output is 0.75 [0.66, 0.83] (contrast): image scores carry signal for UFLD only through fog, because UFLD's missing-output rate rises with fog. For STOP, fog barely changes failures here (misses at fog 0 vs 90: YOLO 89 vs 115 of 420), so image scores cannot predict them.

**Wrong outputs when an output exists (exploratory).** No image monitor is reliable: CLRNet pooled AUROC 0.43–0.59 (dark channel 0.587 [0.47, 0.68]); LaneATT dark channel 0.723 [0.58, 0.83] pooled but 0.528 within fog (3 units); UFLD untestable. Frame-level max. confidence for a spurious frame given a box is below chance (YOLO 0.239, RF-DETR 0.211), as on the development route, even though box-level confidence is informative (M-H2).

**Realised false-alert rates (α = 0.05, LOTO; denominators in `alerts_*.csv`).** False-alert rate among non-failure cells (lane) or frames (STOP):
| Target | Monitor | fog 0 | 15 | 30 | 45 | 60–90 |
|---|---|---|---|---|---|---|
| UFLD missing (non-failure 1,348 at fog 0; 513–860 at fog 15–90) | contrast | 0.07 | 0.61 | 0.80 | 1.00 | 1.00 |
| | spectral | 0.04 | 0.90 | 0.93 | 1.00 | 1.00 |
| | dark channel | 0.18 | 0.78 | 0.91 | 0.42 | 0.72–0.91 |
| STOP miss YOLO fpb (non-failure 305–342 per fog) | contrast | 0.08 | 0.32 | 0.51 | 0.78 | 0.77–0.78 |
| STOP miss RF-DETR fpb | contrast | 0.05 | 0.34 | 0.51 | 0.73 | 0.70–0.72 |
Recall of contrast on STOP misses is 0.08–0.14 at fog 0 and 0.71–0.88 at fog ≥ 45, i.e. alarms follow fog, not failure. **M-H4 (clear-weather alert rate in [0.02, 0.10] at nominal 0.05):** lane contrast 5.9 %, dark 9.5 %, spectral 9.2 % (met); STOP contrast 7.6 % (met), dark 11.4 %, spectral 18.6 % (**not met**). At α = 0.10 the clear rates are 10.2–27.4 %. The budget therefore transfers across towns only approximately for lane frames and poorly for STOP frames.

## 4. Limitations
14 encounters and 21 routes; single-unit towns; same simulator, camera and render pipeline; labels from GT with the frozen rules. Per-unit analyses lose units without both classes (e.g. CLRNet missing: 6 of 21 routes; UFLD wrong: 3). Lane cells within a frame share a score; AUROC pooled over cells treats them as exchangeable (unit bootstrap accounts for route clustering, not for within-route pose correlation). Pooled AUROC over fogs mixes the fog effect into image scores (hence the within-fog analysis). The oracle comparison uses the better of two orientations, which favours the oracle. Calibration frames are fog 0 of other towns only; a success-only or development-route transfer calibration was not run. Models whose scores need re-inference (UFLD existence probability, per-lane confidence, energy, Mahalanobis) are untested here, so the independent-scene evidence covers image-only monitors, output-presence baselines and detector confidence only. 32 of 658 YOLO misses and 77 of 369 RF-DETR (original) misses have a box, so box-present misses cannot be analysed separately. Nothing here concerns driving safety or real fog.

## 5. Implications for the manuscript (proposals; nothing edited)
1. The monitoring section can now state which conclusions replicate on independent scenes: image-only monitors do not beat the distance oracle within fog (M-H3); false alarms follow fog (rates above); for STOP misses confidence equals the no-box decision (RF-DETR Δ = +0.001) or nearly so (YOLO +0.027). Update the abstract sentence "monitors were not re-evaluated" and Limitation 4: they were re-evaluated for these monitor families only.
2. Replace "blind to confident wrong outputs" (collaborator-audit C2) with the confirmed statement: box-level confidence ranks correct above spurious accepted boxes (independent AUROC 0.83–0.85, dev 0.90); frame-level maximum confidence cannot flag a spurious box that coexists with a confident correct detection (AUROC 0.21–0.24).
3. "Only because they re-read the decision" should become "almost entirely": exact for RF-DETR at fpb, +0.03 AUROC for YOLO.
4. Clear-calibrated alert budgets: report the realised clear rates (lane 6–10 %, STOP 8–19 % at α = 0.05) and the 70–100 % false-alert rates at fog ≥ 45; the development-route "near 100 %" is not general for STOP (70–78 % for contrast, 22–58 % for dark channel and spectrum).
5. Fog is not the main driver of STOP misses on the independent encounters, so image-level fog monitors cannot be expected to track them; this should be said alongside H-S2.
6. Evidence class of these results: `expl`/`conf` as labelled above, with the amendment A1 disclosed.

## 6. Files
`protocol/` (PROTOCOL.md, protocol_frozen.json, png_sha256.json, scores_frozen.json, AMENDMENTS.*), `code/imon.py`, `code/run_all.sh`, `scores/` and `scores_pass2/` (score tables, no labels), `pilot/`, `pilot_pass2/` (technical only), `smoke/` (permuted labels; not results), `analysis/` (all result CSVs, `M_H1..M_H4`, `target_counts.json`, LOTO thresholds), `figures/` (4 figures, PDF and PNG), `logs/`, `SHA256SUMS.txt`.
Reproduce: `bash results_continuation/independent_monitoring/code/run_all.sh` (stages skip existing outputs; it refuses to overwrite).
