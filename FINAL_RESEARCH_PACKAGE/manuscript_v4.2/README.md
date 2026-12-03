# SCDF manuscript V4.2

- **Created:** 2026-11-26 from `../../manuscript_v4.1/` (preserved, SHA-256 re-verified unchanged before and after).
- **Content:** collaborator-audit corrections C1–C20 (+C21, C25 by consequence), integration of the independent-scene monitoring results (IMON-1), disclosure of unresolved verification items. Full list: `../FINAL_CHANGE_LOG.md`; point-by-point response: `../RESPONSE_TO_COLLABORATOR.md`.
- **Build status: NOT COMPILED in this session** (no LaTeX engine; see `../FINAL_VERIFICATION_REPORT.md` §4). The sources passed `../code/static_check.py` (labels, cross-references, citations, environments, figure files, `xrefs.tex` keys). Page counts, layout, overfull boxes, table widths and the `xrefs` MISMATCH check are therefore **unverified**.

## Files
| Path | Purpose |
|---|---|
| `main.tex`, `supp.tex` | paper and supplement (CVPR 2027 kit, `cvpr.sty`, `ieeenat_fullname.bst`) |
| `xrefs.tex` | cross-document numbers (main ↔ supplement), checked at the end of every run |
| `refs.bib`, `BIB_NOTES.md` | bibliography (unchanged from V4.1) |
| `figures/` | V4.1 figures + `fig2_box_level_per_encounter.pdf`, `fig3_false_alert_by_fog.pdf`, `fig4_clear_alert_rate.pdf` copied unchanged from `scdf/results_continuation/independent_monitoring/figures/` (`fig1_pooled_auroc.pdf` copied too but not used: unreadable at column width) |

## Build (Overleaf or local)
pdfLaTeX (or `tectonic -X compile`), `supp.tex` and `main.tex` independently, each twice (+ BibTeX for `main`). Then: no `Package xrefs Warning: MISMATCH` in either log, no "??" in either PDF, check page counts. If a number is reported as MISMATCH, change the corresponding line in `xrefs.tex` and rebuild.
Expected, unverified: main ≈ 15–16 pages, supp ≈ 12–13 pages (V4.1: 14 and 10).
