# Final verification report

2026-11-26 (UTC). Cross-check of every deliverable in this package against saved evidence. No experiment, rendering, inference, retraining, commit or push. Machine-readable results: `verification/VERIFICATION_RESULTS.csv` (39 checks, produced by `code/verify_final.py`).

## 1. Result in one table

| Check | Method | Result |
|---|---|---|
| V4.1 preserved | `sha256sum -c manuscript_v4.1/SHA256SUMS.txt` before and after the build | 0 mismatches |
| Frozen anchors | live `sha256sum` on the server (read-only) vs. hashes quoted in manuscript, reports and guide: lane code, STOP code, `lane_results.json`, `stop_results.json`, IMON-1 protocol, `imon.py`, `m0.py` | all 7 match (`verification/EVIDENCE_COPY_HASHES.txt`) |
| Local evidence copies | sha256 of `evidence_copies/{lane,stop}_results.json` vs server | identical |
| Confirmatory statistics | exact sign tests, Holm families, counts, mean differences recomputed from per-encounter values (STOP) and Holm from raw p (lane) | 14 checks, 0 mismatch |
| IMON-1 statistics | M-H2 (n, mean, > 0.5, exact sign-flip p over 2ⁿ assignments, Holm), M-H1 means, M-H4 rates recomputed from per-encounter tables and alert counts | match; one discrepancy found in a report (§3) |
| Audit quantities in the text | SPUR/one-to-one counts, ratios 3.38/15.6, 13 %, lane-reach confusion, render arithmetic | match |
| Manuscript text contains every verified number | string search in V4.2 (`text_present`) | all present |
| Stale phrases removed | "pre-registered", "untrained", "5,568 renders", "0.084", "blind to confident", "No monitor was evaluated on the independent", "were not re-evaluated" | 0 remaining in `main.tex`/`supp.tex` |
| Static LaTeX consistency | `code/static_check.py` | 0 undefined cross-references (both directions), 0 missing citations, 0 unbalanced environments, 0 duplicate labels, 0 missing figure files; source-order table/figure numbers equal the numbers stored in `xrefs.tex` |
| **PDF compilation, page counts, visual inspection** | — | **NOT DONE** (§4) |

## 2. Independently re-derived vs carried forward

**Independently re-derived in this package (RE-DERIVED):**
- H-S1/H-S2/H-S3 per-encounter signs, counts, mean differences, raw exact two-sided p, 4-test Holm (0.046875, 1, 1, 0.1171875); H-S1 at the original threshold (6/6/2, +0.0082); the "what-if" Holm 0.0859 that replaces 0.084.
- H-L1/H-L2 Holm adjustments from raw p (0.0030, 0.998, 0.887; 1.4×10⁻⁴, 6.4×10⁻⁴).
- M-H2 (RF-DETR 0.8517, 11/11, Holm 4.88×10⁻⁴; YOLO 0.8415, 12/12, Holm 4.88×10⁻⁴), M-H1 means (+0.0007, +0.0266), M-H4 clear alert rates, within-fog oracle range and CI sign.
- SPUR vs one-to-one counts and the 3.38 / 15.6 ratios, the 13 % gap, render-count arithmetic (12,600; 4,320; 5,568; 2,940; 9,450).

**Read from frozen primary outputs (READ), not recomputed:** lane H-L1/H-L2 effects, route-bootstrap CIs, +/0/− counts, leave-one-town-out means, gates (`lane_results.json`); STOP bootstrap CIs and SG2 (`stop_results.json`); IMON-1 pooled AUROC with CIs, within-fog values with CIs, false-alert tables, counts (`independent_monitoring/analysis`).

**Carried forward (CARRIED), unchanged from V4.1/earlier reports:** `R_sign` block of Table 3, lane-gate Table 2, development Figs. 1–2, Figs. 4–6 data (only the numbers quoted in text were checked in the V4.1 audit), supplement Tables S4–S11 (S4 and S6 spot-checked against `lane_results.json` here: match), S13–S18, Figs. S1–S8, Fig. 3 PDF. Listed in the manuscript (Limitations item 8, S §S7 "Verification status").

## 3. Discrepancies found and how they were resolved (existing evidence only)

| # | Discrepancy | Resolution |
|---|---|---|
| 1 | Review brief says **11** comments; the saved review text has **10** (P0-1…P2-10) | answered all 10; flagged; no 11th invented (`RESPONSE_TO_COLLABORATOR.md` §0) |
| 2 | `independent_monitoring/SUMMARY.md` states the YOLO M-H2 mean as 0.842; per-encounter table and `M_H2_summary.csv` give 0.84146 | recomputed 0.8415 → manuscript uses **0.841**; the summary file was not edited (frozen evidence) |
| 3 | V4.1 "Holm p would be 0.084" | exact 0.0859; V4.2 prints 0.086 |
| 4 | V4.1 Table 1 "5,568 renders" | files, not renders; 4,320 RGB |
| 5 | `FINAL_CONSOLIDATION_V2.md` §0 limitation 3 ("no monitor validated on independent scenes") and V4.1's nine repetitions of it are superseded by IMON-1 | V4.2 states what was and was not re-evaluated; the consolidation file is frozen evidence and is left as is |
| 6 | `FINAL_CONSOLIDATION_V2.md` still uses "pre-registered" | manuscript uses "pre-specified"; file left unchanged |
| 7 | `SUMMARY.md` says CLRNet missing-output units "6 of 21" and UFLD wrong "3": checked in `per_unit_summary_pooled_over_fogs.csv` | confirmed (6/21, 3/20 total) |

## 4. What could not be completed, and why

**Compile and visual inspection of `main.pdf` and `supp.pdf`.** This machine has no LaTeX engine (no `tectonic`, `pdflatex`, `xelatex`, MiKTeX or TeX Live; the server has none either). To build the PDFs I tried to download the portable `tectonic` release from GitHub into the session scratch directory (the same approach used for V3–V4.1). **The session's permission layer denied that download** ("Undermining Oversight"), and I did not look for another route to the same download. Consequently:
- No PDF of V4.2 exists; page counts, float placement, table widths (Table 1's STOP row and the new Table 7 are the likeliest to be tight), overfull boxes, undefined-reference warnings and the `xrefs` MISMATCH check have **not** been observed.
- The static checker (§1) is a substitute for catching undefined references, not for layout. A residual risk is an `xrefs.tex` number that differs from the real number; I derived them from source order, and the checker confirms table and figure order.
- `overleaf/SCDF_V4.2_overleaf.zip` is complete and ready for Overleaf (pdfLaTeX).

**Options to close this:** (a) approve the download of the pinned `tectonic` 0.15.0 Windows release (and its first-run TeX bundle fetch) into a scratch directory and I will compile both PDFs, render pages to PNG with PyMuPDF and inspect them; (b) compile on Overleaf and send me the logs/PDFs; (c) approve a conda/pip install of a TeX engine on the server.

## 5. Unresolved items (also disclosed in the manuscript where they affect claims)
1. 11th comment (above). 2. Sign types of signage boxes; rationale of the negative spurious-box oracle sign. 3. CARRIED rows (§2). 4. Fig. 3 still shows the lane-reach diamond. 5. Monitors needing re-inference; confidence-based wrong-output lane monitoring. 6. Bibliography metadata items in `manuscript_v4.2/BIB_NOTES.md`. 7. Recalibrated CIs for the non-signage matched comparison. 8. Archive refresh and commit. 9. Compilation (§4).
