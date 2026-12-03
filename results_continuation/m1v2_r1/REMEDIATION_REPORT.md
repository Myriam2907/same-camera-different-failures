# M1 v2 pilot remediation r1 — report (for review)

Run: tmux `scdf-m1v2-r1`, 15:32–16:10 UTC 2026-11-19, all stages rc=0, STATUS COMPLETED. Protocol r1 frozen 15:32:30 before the first render (15:36:08); sha256 in `frozen_r1/frozen_sha256.json`.
Original pilot `results_continuation/m1v2/` is unchanged (2,692 files manifest-checked, 0 changed) and remains NO-GO.
Diagnostic renders: D1 = 100 offset-pose lane frames (Town06 straight, Town04 curve; ±0.8 m, ±3°). D2 = pixel-only STOP screen of 7 evaluation encounters × 20 poses × fog 0/60 × sessions A/B. No detectors run on D2, no models retrained, no full experiment.

## Old vs revised gates
| Gate | Original | Revised | Change |
|---|---|---|---|
| PG1 freeze | PASS | PASS | + manifest check of original tree |
| PG2 render complete | PASS | PASS | 37/37 batches, cam err 4e-5 m |
| PG3 render repro | PASS | PASS | per unit, Town07 included (no a-priori exclusion) |
| PG4 lane GT | FAIL | PASS | GT recompute (max diff 8e-12, 0 eligibility mismatches); width measured perpendicular on the sloped road plane: 0.961–1.000 (100 % in 0.95–1.05) vs row chord 0.998–1.836 |
| PG5 label stability | PASS | PASS | every unit; 2 flips under frozen and perpendicular labels |
| PG6 model sanity | FAIL (degenerate) | PASS | on independent offset poses (GT x std 41 px); unchanged thresholds; all 3 models pass all 8 criteria (MAE 0.28–1.67 px vs trivial 33.7 px) |
| PG7 positivity | PASS | PASS (informational) | GT-B3 added |
| PG8 STOP GT | PASS | PASS | |
| PG9 inference | PASS | PASS | D1 passes byte-identical |
| STOP SG1–SG3 | absent | new | see below |

## Label audit
Row-scaled vs perpendicular lateral error at tau 0.30 m: 18 / 16,875 cells flip, all within ~0.005 m of tau. Recommendation: perpendicular label primary in v2.1, frozen row label as sensitivity.

## STOP (per-encounter)
| Encounter | SG1 global | SG1 ROI | SG3 | Class |
|---|---|---|---|---|
| S_Town05_j2062 (pilot) | pass | pass | pass | PRIMARY (pilot only, not evaluable) |
| S_Town07_j169 (pilot) | 5.2e-3 / 1.6e-2 | fail | pass | EXCLUDED (SG2 also fails) |
| D2_Town05_j359 | 1.06e-3 | pass | pass | PROVISIONAL ROI_ONLY |
| D2_Town05_j1930 | 2.8e-3 | pass | FAIL (box 7.8 m) | EXCLUDED |
| D2_Town07_j146 | 5.2e-3 | fail | pass | EXCLUDED |
| D2_Town07_j260 | 2.0e-3 | pass | pass | PROVISIONAL ROI_ONLY |
| D2_Town07_j402 | 2.4e-3 | pass | pass | PROVISIONAL ROI_ONLY (actor match 5.97 m, check) |
| D2_Town07_j430 | 1.2e-2 | fail | pass | EXCLUDED |
| D2_Town07_j907 | 6.3e-3 | fail | pass | EXCLUDED |
Evaluation STOP n = 3 provisional ROI-only (1 Town05, 2 Town07), 0 PRIMARY; SG2 deferred (blind, full run). Town07 is not excluded wholesale: 2 of 5 Town07 encounters survive.

## Far range
Loss is E4 (range band) with fixed image rows. Per-pose GT rows restore eligibility at 25/30/35 m: Town04 1.0/1.0/1.0, Town07 1.0/1.0/0.94, Town05 strong curve 1.0/1.0/1.0, Town06 1.0, junction Town03 0.70/0.60/0.50 (junction/markings/no crossing, genuine).
Floor/ceiling calibration (pilot units only, 25 m, fog 0): heading 0–10° → 3/3 models ≥ 50 % correct; 10–20° → 0/3. H_max = 10°. Coarse (2 populated bins).
GT-B3: fails 100 % on Town04 (p50 error 0.323 m, just above tau), 0 % correct on Town05; 60 % on Town07 (per-pose). Curves therefore do test far perception.

## Route policy (GT geometry + pilot calibration only)
R1 offline-reconstructable, R2 per-pose far eligibility, R3 |heading| ≤ H_max at 25 m, R4 ≤ 3 per town. Drawable vs design need: straight 14/4, junction 17/6, mild_curve 14/–, curve 5/8, strong_curve 1/6. 9 inventory routes fail offline reconstruction.

## Remaining blockers
1. STOP arm under-powered: 3 provisional ROI-only encounters, 0 PRIMARY, SG2 unverified.
2. Curve and strong-curve tiers cannot meet design need under H_max = 10°; tiers must be re-scoped (e.g. merge, or accept floor-limited strong curves as a descriptive arm). This is a design decision.
3. Revised full-run protocol (v2.1: per-pose rows, perpendicular label, SG1–SG3, route policy) still has to be written and frozen.
4. j402 actor-match distance 5.97 m to be inspected; 9 unreconstructable routes.

## Verdict
Revised core gates: all PASS. Full M1 v2 as designed: NO-GO. Lane arm: ready for a v2.1 protocol freeze after the tier re-scope. STOP arm: exploratory only unless more encounters pass SG1.
