# collaborator_review: verification audit of manuscript V4.1

Created 2026-11-26 (UTC). Read-only audit of the ten collaborator review items. No rendering, inference, retraining, GPU job, manuscript edit, commit or push; no frozen file or V4.1 file was modified (V4.1 re-hashed against its `SHA256SUMS.txt`: 0 mismatches).

| File | Content |
|---|---|
| `COLLABORATOR_REVIEW_AUDIT.md` | the audit: summary table and one block per item (status, claim, sources and hashes, verified result, proposed correction, numerical impact, remaining action) |
| `CHANGE_LOG.md` | concise proposed manuscript changes C1–C25 (none applied) |
| `INDEPENDENT_SCENE_MONITORING_FEASIBILITY.md` | what exists, what is missing, calibration options, eligible scenes, small monitor subset, draft frozen protocol (not frozen, not launched) |
| `RECOMMENDED_NEXT_STEPS.md` | ordered next steps and which need approval |
| `VERIFICATION_MATRIX.csv` | every table, figure and headline claim checked: VERIFIED / CORRECTION REQUIRED / CARRIED |
| `code/` | `a1_stop_fp_definitions.py`, `a2_alert_budget_reach.py`, `a3_counts_feasibility.py` (CPU, ~10 s in total; env `scdf-ufld`, run with `python -I`) |
| `data/` | outputs of the three scripts (CSV/JSON) |
| `logs/` | console logs of the three runs |
| `FROZEN_INPUTS_SHA256.txt` | sha256 of every frozen input and code file consulted (paths relative to `~/Do_with_collected_data/scdf`) |
| `SHA256SUMS.txt` | sha256 of every file in this folder |

Reproduce (server, repo root): `~/miniconda3/envs/scdf-ufld/bin/python -I results_continuation/collaborator_review/code/a1_stop_fp_definitions.py` (and a2, a3). The scripts import the frozen `continuation/monitoring/m0.py` read-only and write only under this folder; re-running overwrites `data/` and `logs/`.

Evidence labels used throughout: **VERIFIED** = re-derived here; **CARRIED** = relies on an earlier report and was not re-derived here; **UNRESOLVED** = cannot be settled from existing files.
