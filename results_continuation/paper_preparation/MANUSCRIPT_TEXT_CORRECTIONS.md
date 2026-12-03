# Manuscript text corrections: Fourier description, 13.89× claim, lane-gate wording

- **Date:** 2026-11-23.
- **Manuscript:** "Same Camera, Different Failures: Task-Specific Robustness in Autonomous Driving Vision" (local PDF, 10 pages, sha256 `d9c2e912…`). Quotations come from its extracted text.
- **Sources:** `docs/phase1_audit.md` §5.3 (sha `b45e7007…`), `docs/lane_eval_v1.md` §§4-6 (sha `68e0dd39…`), `monitor/spectrum.py` (sha `0949ea39…`), `results_continuation/fourier_ablation/` (`ablation_table.csv` sha `b0d132bf…`).
- No original file is modified.

## 1. Fourier spectral-monitor description

**Manuscript (§2, "Spectral monitor"):**
> "…compute the shifted 2-D Fourier power spectrum, apply np.log1p to the power, keep the largest complete frequency circle, radially average the log-power, and finally normalise the resulting one-dimensional profile to unit sum."

**Manuscript §5.6 also says:** "…so the later unit-sum normalisation of the radial profile does not generally cancel the gain…" and "…recomputing the monitor without the pre-normalisation log transform…".

**What the code does** (VERIFIED, `monitor/spectrum.py` `radial_fourier_profile`, docstring "FROZEN ORDER: normalize BEFORE radial averaging … No second normalization after radial averaging"):
1. BGR → grayscale (float64) → `fft2` → `fftshift` → power |F|² → `log1p`;
2. keep bins with integer radius < min(cx, cy) (largest complete circle; **DC bin kept**);
3. **normalise the 2-D log-power of those bins to unit total**;
4. radial average (mean of the normalised values per integer radius);
5. no second normalisation.

**Effect of the discrepancy** (VERIFIED, `fourier_ablation/ablation_table.csv`):
- The paper-described order (variant A4: radial mean, then unit-sum profile) has Spearman 0.994 with the implemented score O.
- Fog30 > Fog45 holds in 5/5 trials under every variant.
- Removing the DC bin is indistinguishable from O (Spearman 0.9999).
- Conclusions are unchanged. Only the text is wrong.

**Replacement text (§2):**
> For every saved frame we convert the image to grayscale, compute the shifted 2-D Fourier power spectrum and apply log(1 + ·) to the power. We keep the frequency bins inside the largest complete circle (including the DC bin), normalise this 2-D log-power to unit total, and then average it radially to obtain a one-dimensional profile; no further normalisation is applied. Each degraded frame is compared with the clear reference at the same route position using the L1 distance between profiles. (An ablation that instead normalises after radial averaging changes the score ranking only marginally: Spearman 0.994.)

**Replacement text (§5.6, mechanism paragraph):** replace "the later unit-sum normalisation of the radial profile" with "the subsequent unit-total normalisation of the 2-D log-power". Replace "without the pre-normalisation log transform" with "without the log transform applied before normalisation".

The rest of the gain argument (log1p(k²P) ≈ log P + 2 log k for large P, so the gain acts as an additive offset that normalisation does not cancel) is unaffected by the order and remains correct.

**Additional fact to state (Methods or Limitations):** the paired-clear Fourier distance needs a clear image at the same pose, so it is a reference-assisted diagnostic, not a deployable monitor (`docs/phase1_audit.md` §5.3).

## 2. The "13.89×" polynomial claim

**Manuscript (§4.1):**
> "Two sliding-window polynomial variants failed check 1 outright, scoring 13.89 and 14.82 times worse than the trivial predictor."

**Manuscript Table 1** has separate rows "Polynomial v1" and "Polynomial v2".

**Evidence** (VERIFIED, `docs/lane_eval_v1.md` §6):
- Only one polynomial result exists in any git ref: 606.27 px penalised MAE, which is 14.815× the trivial predictor (40.92 px).
- The surviving files were most likely written by `poly_lane_v2.py`, the only script that writes `*_mask.png`.
- A search of 125,716 saved lane numbers for a 13.89 ± 0.005 ratio found no error-type quantity. Reproducing 13.89× would need a penalised MAE of 568.4 px, which exists nowhere.
- **13.89× is unsupported and must be removed.**

**Replacement text (§4.1):**
> A sliding-window polynomial fitter produced an output on only 6-7 % of eligible clear-weather frames, and where it did answer, its centre error (119.8 px on the eligible frames) was far worse than the trivial predictor (10.6 px on the same frames), so it fails both detection and accuracy.

**Table 1:**
- Replace the two polynomial rows with one row: "Polynomial (sliding window) | output on 6.8 % of frames; worse than trivial when present | fail".
- If a penalised ratio is kept for continuity, state it once and with its definition: "14.8× the trivial predictor under the original 640 px missing-output penalty (unmasked frames)".
- Do not report a "v1".

## 3. Lane-gate wording

**Manuscript (§4.1):**
> "Before any fog data was analysed, every candidate had to pass two checks on clear-weather data. Check 1, beat the trivial predictor. A detector that always guesses the image centre (x = 640) scores 40.92 px mean error on our route. Anything worse than that is not detecting lanes. Check 2, correct geometry…"

**Manuscript Table 1** caption: "All five candidates were evaluated; only UFLD-v2 qualified…"

**Problem** (VERIFIED, `docs/lane_eval_v1.md` §4):
1. **Inconsistent criteria across methods.** The polynomials were rejected on a 640 px-penalised MAE over 109 unmasked frames, while UFLD-v2 was accepted on masked, conditional error. Under the same penalised rule, UFLD scores 97.9 px, which is 2.39× the trivial predictor on the unmasked frames.
2. **Wrong trivial baseline.** 40.92 px is the trivial predictor on the 109 unmasked pilot frames. On the 88 eligible (map-masked) frames used for UFLD it is 43.09 px.
3. **Detection not separated from accuracy.** Availability and conditional accuracy are mixed into one number.
4. **No timing evidence.** "Before any fog data was analysed" cannot be shown from file timestamps (ZIP reset). The mask itself is map-only (`docs/lane_eval_v1.md` §1).

**With one consistent rule the outcome is unchanged** (UFLD-v2 is the sole classical-vs-learned pass), but the reasons change.

**Replacement text (§4.1):**
> Every candidate was scored on the same clear-weather pilot frames (the 88 frames whose lane targets are eligible by map metadata) with three checks. **Detection:** both ego boundaries are reported on at least 90 % of frames. **Accuracy:** on the frames where it answers, the mean centre error is below that of a trivial predictor that always guesses the image centre on the same frames (43.1 px). **Geometry:** on answered frames, the signed bias is within 10 % of the lane width, both boundaries correlate positively with ground truth, the predicted corridor straddles the true centre on at least 95 % of frames, and the width error and width variation are small (≤ 15 % and CV ≤ 0.10).
> Only UFLD-v2 passed all three (availability 1.00; centre error 4.6 px; width 250 px vs 259 px). LSD reported both boundaries but placed each about 68 px outward, so its centre error looked acceptable while its width was wrong by 135 px. Hough failed accuracy and geometry, with its right boundary anti-correlated with ground truth. The polynomial fitter answered on only 6.8 % of frames and was worse than the trivial predictor when it did.

**Table 1 replacement:**

| Method | Availability | Centre MAE (trivial, same frames) | Geometry | Gate |
|---|---|---|---|---|
| UFLD-v2 | 1.000 | 4.57 px (43.09) | pass | pass |
| LSD | 1.000 | 16.7 px (43.09) | fail (width error 135 px) | fail |
| Hough + Canny | 1.000 | 45.7 px (43.09) | fail (right boundary r = −0.21) | fail |
| Polynomial (saved) | 0.068 | 119.8 px (10.6) | n = 6 | fail |

Source: `docs/lane_eval_v1.md` §4.

**Also in the new Methods:** the CLRNet R18 and LaneATT R18 baselines (Section 5 continuation) passed the same clear gate (conditional MAE 4.89 / 3.69 px vs trivial 43.0; `lane_baselines/SECTION5_FULL_EVALUATION_REPORT.md`). The independent-scene sanity gate L-G5 uses the PG6r criteria (S8 §2.1), so the paper must name which gate applies where:
- Table 1 gate: development pilot, all candidates.
- L-G5: calibration routes, independent scenes.
