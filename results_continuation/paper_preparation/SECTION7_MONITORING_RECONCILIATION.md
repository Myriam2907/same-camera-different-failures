# Section 7 monitoring: reconciliation of implementation records

- **Date:** 2026-11-23.
- **Status:** read-only reconciliation. No monitor was re-run, and no original document was modified.

## 1. The discrepancy

| Record | Written (file mtime, UTC) | Says about STOP energy / Mahalanobis |
|---|---|---|
| `docs/related_work_section2.md` §2.3, table rows "energy score" and "Mahalanobis" | 2026-11-18 22:44 | "STOP: **not implemented** (needs detector logits/features; re-run required)" |
| `docs/phase2b_completion_report.md` lines 125 and 158 | 2026-11-18 22:39 | STOP energy/Mahalanobis "need detector logits/features, so YOLO/RF-DETR must be re-run"; listed as a next step |
| `docs/FINAL_CONSOLIDATION.md` §7 checklist and §9 blocker 4 | 2026-11-18 22:45 | "STOP energy/Mahalanobis not implemented (needs detector re-run)" |
| `results_continuation/stop_monitoring/SECTION7_COMPLETION_REPORT.md` (sha `bad5a969…`) | 2026-11-18 23:25 | **Implemented**: `stop_maha` (Lee et al. 2018) and `stop_energy_top` (Liu et al. 2020, adapted), in `eval_run_3/4` |

## 2. Resolution (VERIFIED from files)

1. **Chronology.** The Section 7 report was written 40 min after `FINAL_CONSOLIDATION.md`, and its outputs (`eval_run_3` 23:19, `eval_run_4` 23:20, `SUPERSEDED_NOTE.json` 23:11) are also later. The three earlier documents describe the state *before* the detector re-run. They are stale, not contradictory evidence.
2. **Outputs exist and are reproducible.**
   - `results_continuation/stop_monitoring/eval_run_3/` and `eval_run_4/` are byte-identical: `metrics.csv` `0b337906…`, `new_stop_scores.csv` `2c2fb6ac…`, `summary.json` `9ee3573b…`, `alerts.csv` `9e06dc61…`, re-hashed 2026-11-23.
   - `metrics.csv` has 2,445 lines and contains rows for monitors `stop_maha` and `stop_energy_top`.
3. **Superseded runs.** `eval_run_1_SUPERSEDED` and `eval_run_2_SUPERSEDED` used an RF-DETR feature hook that captured the positional encoding, which is constant across frames. `SUPERSEDED_NOTE.json` records that "logits/energy and boxes were valid", but RF-DETR Mahalanobis was NaN. The invalid features are kept as `features_rfdetr_INVALID_posenc_hook`. Only runs 3/4 may be cited.
4. **Detector re-run validity** (S7 §2):
   - YOLO26s reproduces the frozen labels on 3,045/3,045 frames.
   - RF-DETR-L reproduces misses on 3,045/3,045 and spurious boxes on 3,041/3,045. It uses checkpoint `rf-detr-large-2026.pth`, MD5-validated; the original package version is unrecorded. Top boxes match within 0.1 px and confidence within 1.5e-3.
5. **Not implemented (justified in S7 §2):**
   - MC-Dropout: needs stochastic inference the detectors are not validated for.
   - Learned introspection (MetaDetect, Rahman 2019): needs failure-label training; plan §9 decision.

## 3. Corrected wording (manuscript, Methods + Results, development route only)

> We evaluate two published model-dependent baselines on the STOP detectors: an energy score (Liu et al., 2020) computed from all class logits of the top STOP-scoring anchor or query, adapted from its original softmax-classifier definition to sigmoid detection heads, and a Mahalanobis feature distance (Lee et al., 2018; single Gaussian over global-average-pooled backbone features with Ledoit-Wolf shrinkage), both calibrated on clear frames with leave-one-trial-out. Detectors were re-run to expose logits and features; the re-runs reproduce the frozen detections (YOLO26s 3,045/3,045 frames; RF-DETR-L misses 3,045/3,045, spurious 3,041/3,045).
> The energy score is nearly equivalent to the decision variable (missed-STOP AUROC 0.93-1.00), whereas the Mahalanobis score behaves as a fog detector (83-87 % false alarms at α = 0.05). MC-Dropout and learned introspection were not evaluated.
> All monitoring results are from the development route; no monitor was evaluated on the independent scenes.

Per-stratum numbers come from `results_continuation/stop_monitoring/report/auroc_pooled_and_bands.csv` and `fog_x_band_median_auroc.csv`. Cite the S7 report §4 tables, not the superseded runs.

## 4. Records to treat as superseded (do not edit; cite the new documents instead)

| Stale statement | Superseded by |
|---|---|
| `docs/FINAL_CONSOLIDATION.md` §7 "STOP energy/Mahalanobis not implemented"; §9 blocker 4 | this file; `paper_preparation/FINAL_CONSOLIDATION_V2.md` row §7 |
| `docs/related_work_section2.md` §2.3 rows "energy score", "Mahalanobis" (STOP part) | `paper_preparation/RELATED_WORK_CORRECTIONS.md` §1 |
| `docs/phase2b_completion_report.md` lines 125, 158 | this file |
