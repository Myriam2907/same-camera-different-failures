# FINAL_RESEARCH_PACKAGE: "Same Camera, Different Failures" (V4.2)

Created 2026-11-26 (UTC) from manuscript V4.1, all frozen evidence, the collaborator-review audit (C1–C25) and the independent-scene monitoring results (IMON-1). Nothing outside this directory was modified: V4.1 and all frozen evidence are preserved (V4.1 hash-verified, 0 mismatches). No experiment, rendering, inference, retraining, commit or push.

## Status at a glance
| Part | Status |
|---|---|
| V4.2 sources (`manuscript_v4.2/`, Overleaf zip) | **done**; static checks pass |
| V4.2 PDFs compiled and visually inspected | **NOT DONE** — no LaTeX engine; the portable-engine download was refused by the session permission layer. See `FINAL_VERIFICATION_REPORT.md` §4 for the options |
| Point-by-point response | done (10 recorded comments; an 11th is not in any saved file, flagged) |
| Research report, master results report, change log, reproducibility guide | done |
| Final verification | done for everything except compilation: 39 checks, 0 mismatches, 7/7 server hash anchors match |

## Index
| File / folder | What it is |
|---|---|
| `manuscript_v4.2/` | **Final manuscript sources** (`main.tex`, `supp.tex`, `xrefs.tex`, `refs.bib`, CVPR kit, `figures/`), `README.md` (build notes), `SHA256SUMS.txt` |
| `overleaf/SCDF_V4.2_overleaf.zip` | Overleaf-ready upload (pdfLaTeX; compile `supp` and `main` twice each, BibTeX for `main`, then check for `xrefs` MISMATCH and "??") |
| `RESPONSE_TO_COLLABORATOR.md` | point-by-point response: evidence, results, manuscript locations, remaining limitations |
| `COMPREHENSIVE_RESEARCH_REPORT.md` | whole project: pipeline, datasets, models, experiments, failed gates, amendments, results, conclusions |
| `MASTER_RESULTS_REPORT.md` | every major table/figure/statistic with its source file and verification status |
| `FINAL_CHANGE_LOG.md` | corrections C1–C25 (applied / not applied), numerical changes, new evidence, unresolved items |
| `REPRODUCIBILITY_GUIDE.md` | protocols, scripts, configurations, hashes, tmux and run commands |
| `FINAL_VERIFICATION_REPORT.md` | cross-check results; re-derived vs carried; discrepancies resolved; what could not be done |
| `verification/` | `VERIFICATION_RESULTS.csv` (39 checks), `EVIDENCE_COPY_HASHES.txt` |
| `code/` | `verify_final.py`, `static_check.py`, `gen_imon_supp.py`, `patch_scripts/` (the exact edits V4.1 → V4.2; absolute scratch paths inside) |
| `evidence_copies/` | read-only copies of `lane_results.json`, `stop_results.json`, `collaborator_review/data/`, `independent_monitoring/analysis/` used by the verification (hash-identical to the server) |
| `SHA256SUMS.txt` | hashes of every file in this package |

## What V4.2 changes (one paragraph)
All collaborator corrections C1–C20 are applied (C21, C25 by consequence; C22–C24 polish deliberately not applied): "false positive" → defined spurious boxes with the nominal-budget caveat; the alert-budget rules, score orientation and test dependence are specified; lane reach is shown to restate the missing-output label and "blind to confident wrong outputs" is replaced by the frame-level vs box-level distinction; STOP render count 5,568 → 4,320 RGB; Holm 0.084 → 0.086; "untrained" and "pre-registered" replaced. IMON-1 is integrated: box-level confidence is informative (confirmatory, AUROC 0.84–0.85), image-only monitors still do not beat the distance oracle within fog, confidence equals the no-box decision for RF-DETR misses (+0.001) and nearly for YOLO (+0.027), alert budgets transfer poorly. No hypothesis decision or confirmatory number changed.

## Unresolved (all disclosed)
Eleventh comment; compile/layout verification; signage sign types and the spurious-box oracle sign rationale; CARRIED tables/figures not re-derived; Fig. 3 lane-reach diamond; monitors that need re-inference; archive refresh/commit.
