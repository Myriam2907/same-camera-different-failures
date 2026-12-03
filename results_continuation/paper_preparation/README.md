# SCDF paper-preparation evidence package

- **Created:** 2026-11-23 (UTC).
- **Location:** `results_continuation/paper_preparation/`.
- **Built from:** existing frozen outputs, `section8_validation/` and `section8_followup/` only. No rendering, inference or retraining.
- **Not modified:** no frozen file and no original document. Nothing committed or pushed.

| File | Purpose |
|---|---|
| `FINAL_CONSOLIDATION_V2.md` | Consolidated results matrix (§1-8) with evidence classes; Section 8 confirmatory table; corrected claims C1-C19; mandatory limitations |
| `SECTION7_MONITORING_RECONCILIATION.md` | Resolves the "STOP energy/Mahalanobis not implemented" vs implemented records; corrected Methods/Results wording |
| `RELATED_WORK_CORRECTIONS.md` | Corrected §2 baseline-table rows, "This study" row, venues of the closest work, references to add |
| `MANUSCRIPT_TEXT_CORRECTIONS.md` | Fourier pipeline description, removal of the 13.89× claim, consistent lane-gate wording and Table 1 |
| `REFERENCE_AUDIT.md` | Status of every manuscript and needed reference; unverifiable or conflicting metadata; sources |
| `MANUSCRIPT_READINESS_CHECKLIST.md` | Claim / table / figure → output → code, with class and status; remaining actions |
| `figures/P1…P4.{pdf,png}` + `_data.csv` | Publication figures with plotted values; `P4_frozen_operating_points_exact.csv` |
| `code/make_figures.py` | Figure script (env `scdf`, matplotlib 3.11.2; pins input sha256) |
| `evidence/logger_stop/` | Verification before and after stopping leftover logger PID 3417593 |
| `logs/` | Figure run log |
| `SHA256SUMS.txt` | Hashes of every file in this package |
| `FROZEN_INPUTS_SHA256.txt` | Re-hash of key frozen inputs and original documents at package time |

**Reproduce the figures** (CPU, a few seconds; run in tmux `scdf-paper-prep`):

```bash
cd /tmp && ~/miniconda3/envs/scdf/bin/python -I ~/Do_with_collected_data/scdf/results_continuation/paper_preparation/code/make_figures.py
```

The script asserts the sha256 of `lane_results.json`, `stop_results.json` and `stop_labels_v21a.csv.gz`. It also asserts that the exact frozen operating points reproduce the frozen H-S1 per-encounter means.
