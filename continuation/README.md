# Continuation work (branch `continuation/phase2`)

Rules followed here: original `data/`, `results/` and scripts are never modified; new code lives in
`continuation/`, new outputs in `results_continuation/`; regenerated sandboxes are git-ignored.

## Setup log (2026-11-17, Windows 11, Python 3.12.10, numpy 2.1.3, pandas 2.2.3)

```bash
git ls-remote https://github.com/Myriam2907/same-camera-different-failures   # branches: main, final-recovered-2026-11-15, luan, myriam
GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout https://github.com/Myriam2907/same-camera-different-failures.git scdf
cd scdf && git config core.longpaths true
GIT_LFS_SKIP_SMUDGE=1 git switch -c continuation/phase2 origin/final-recovered-2026-11-15
git branch --unset-upstream          # prevents an accidental push to the recovered branch
# targeted LFS restore (proves objects are downloadable without a 22 GB pull)
git lfs pull --include="yolo26s.pt,data/recordings/stop3_fog_30_drift_0p75_trial_1/**,data/recordings/stop3_clear_0_drift_0p75_trial_1/**"
```

LFS inventory: 24,106 objects, about 22 GB (`data/recordings` 12.3 GB, `data/recordings_manualexp` 4.5 GB,
`results/final` debug JPGs 2.8 GB). Git keeps a second copy in `.git/lfs/objects`, so a full pull needs
about 44 GB. Pull further paths only when a task needs them.

## Tier A reproduction (CSV only)

```bash
python continuation/repro/tier_a.py            # -> results_continuation/tier_a/
```

* Original-code checks: `recover_final_yolo.py`, `recover_final_rfdetr.py`,
  `analysis/split_lane_range_metrics.py`, `analysis/preregister_stop_25m_match.py`,
  `analysis/analyze_stop_25m_match.py`, `analysis/compare_same_frames_25m_intersection.py` are copied
  byte-identical (SHA-256 checked) into a mirror sandbox with only their input CSVs and run there.
* Independent re-derivations: HSV/Template per-trial and summary; lane-range per-trial; y=504 lane summary.
* Tolerance: `rtol=1e-9, atol=1e-12` (loose check `1e-3` for two different y=504 runners).
* Result: 24/24 pass; the 18 original-code outputs are bit-identical.

## STOP re-evaluation (plan section 3)

```bash
python continuation/tests/test_stop_eval.py                                        # synthetic unit tests
python -m continuation.stop_eval.run_stop_reeval --stage inputs    --run <name>   # load + parity gate
python -m continuation.stop_eval.run_stop_reeval --stage calibrate --run <name>   # freeze thresholds
python -m continuation.stop_eval.run_stop_reeval --stage all       --run <name>   # full evaluation
```

Outputs: `results_continuation/stop_reeval/<run>/` with `input_manifest.csv` (SHA-256 of every input),
`parity_check.csv`, `thresholds_frozen.json`, per-recording and summary tables, sweeps, persistence and
distance-coverage tables, `figures/` (PNG + PDF + the CSV each figure plots), `run_meta.json`.

### Protocol decisions (all in `continuation/stop_eval/config.py`)

| Decision | Choice | Reason |
|---|---|---|
| Calibration data | pilot clear recording `clear_drift` only | the information the original thresholds used; the 35 runs are never used for selection |
| Status of the 35 runs | development-scene evaluation | same route as calibration; not independent or held-out validation |
| Matching | one-to-one, IoU ≥ 0.5; extra overlapping boxes are FPs | standard detection convention; the original lenient count is reported alongside |
| Sweep floor | YOLO 0.001, RF-DETR 0.020 | below this the saved RF-DETR box set appears truncated |
| Operating points | original (0.041/0.043); FP budget 0.01/0.05/0.10/0.50 FP boxes per frame; matched recall 0.5/0.6/0.7 | fair comparison at a common FP budget and, where achievable, matched recall |
| Sustained range | spatial windows of 2 m / 5 m route travel, correct fraction ≥ 0.8 / 1.0; "first window" and "continuous to the end" | frozen poses have no time axis; continuous = no isolated far patches |
| Persistence filter | causal, GT-free; ≥ M earlier frames within W m with a geometrically consistent box; W ∈ {1, 2, 3} m, M ∈ {1, 2} | plan: spatial persistence, no GT in filtering; reports FP removed and TP lost |
| Uncertainty | mean and min–max over 5 trials, no CIs | trials are lateral-phase variants of one route, not independent samples |

### Known limitations of the saved data

* HSV/Template saved one output per frame at their frozen operating point: they appear as single points and
  cannot be swept or PR-curved without rerunning on images.
* No boxes were saved for frames where the sign is not in view, so false alarms on sign-free frames cannot
  be scored for any detector.
* The persistence filter has less history at the start of the evaluable approach (sign enters view at about
  63 m), so it can remove the earliest true detections. This is reported, not corrected.
* With min_fraction < 1 the sustained range can credit up to (1 − q) × window metres before the true
  onset (0.4 m for the 2 m / 0.8 primary).

## Server continuation (Ubuntu, 2026-11-17)

Environment: conda env `scdf` (Python 3.12.16, numpy 2.1.3, pandas 2.2.3, matplotlib, pytest);
existing environments untouched. Tier A (24/24) and the synthetic tests reproduce on the server.

STOP re-evaluation: `server_v1` (frozen v1 protocol) and `server_v2` (accepted, development-scene;
**post-hoc** GT-only frame-eligibility rule that removes border-clipped signs). Details, commands and
results: `docs/stop_reeval_server_v2.md`.

New modules in `continuation/stop_eval/`:

| File | Role |
|---|---|
| `eligibility.py` | GT-geometry-only eligibility rules (primary `gt_touches_border`, sensitivity `gt_border_and_aspect`) |
| `eligibility_v2_frozen.json` | frozen rules + excluded-frame list + code/config hashes (written by `--freeze`, never overwritten) |
| `run_stop_reeval_v2.py` | verifies the frozen file, gates on unfiltered parity, runs the unchanged v1 pipeline on eligible frames |
| `compare_detectors.py` | post-hoc YOLO-vs-RF-DETR tables for one run (no threshold selection) |
| `compare_versions.py` | manuscript vs v1 vs v2 (+ v2 frames at v1 thresholds) tables |
| `sustained_truncation_sensitivity.py` | the v1 post-hoc check that motivated v2 |

## Lane evaluation v1 (CSV-only methodology correction, accepted)

`continuation/lane_eval/`: numpy port of the CARLA projection (validated against every saved
CARLA-derived value), detector-independent eligibility mask rebuilt from route/map metadata and frozen
before any prediction is read, availability vs conditional geometric error kept separate, consistent
clear-weather gate audit. Report: `docs/lane_eval_v1.md`. Frozen mask:
`results_continuation/lane_eval/v1/eligibility_frozen.json` + `eligibility/`; full metric tables stay on
disk in `results_continuation/lane_eval/v1/metrics/` (not committed). Note: `config.py`, `geometry.py`,
`eligibility.py` and `run_lane_v1.py` keep CRLF line endings because their SHA-256 is recorded in the
frozen file.

```bash
python -m continuation.lane_eval.run_lane_v1 --stage eligibility --run v1
python -m continuation.lane_eval.run_lane_v1 --stage metrics --run v1
python -m continuation.lane_eval.report --run v1
```

## Lane L1 (multi-distance UFLD-v2 re-inference)

New environment `scdf-ufld`; strict cross-environment S3 FAILED (preserved), revised post-hoc protocol PASSED; L1 uses the
new environment as reference. Code: `continuation/lane_eval/{grid_feasibility,run_ufld_l1,l1_revalidate,run_l1_full,
l1_analyze}.py`. Summary and commands: `docs/lane_l1.md`. Committed: protocols, S3 failure records, revalidation
summary, small summary tables; inference artifacts stay on disk.

## Monitoring M0

Frame-level monitors vs lane / STOP failures on the development route (no learned model). Negative result: no
independent deployable monitor beats the fog and distance oracles in the finest strata. Summary: `docs/monitoring_m0.md`.
