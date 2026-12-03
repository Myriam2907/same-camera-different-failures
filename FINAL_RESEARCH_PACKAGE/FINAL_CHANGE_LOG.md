# Final change log: V4.1 → V4.2

2026-11-26 (UTC). V4.1 (`../manuscript_v4.1/`, all files hash-verified unchanged at the start of this work) is preserved. V4.2 = `manuscript_v4.2/` in this package. No experiment, rendering, inference, retraining, commit or push was done. Patch scripts used to make the edits are in `code/patch_scripts/` (each edit asserts exactly one match).

## 1. Corrections C1–C20 (collaborator audit) and polish C21–C25

| ID | Item | Applied | Where in V4.2 | What changed |
|---|---|---|---|---|
| C1 | P0-4 | yes | M §6 "Confidence-type monitors…", Fig. 3 caption, S Table S13, S §S5 | lane reach AUPRC 1.00 attributed to label restatement (191/191, 0 FP); missing-output indicator scores identically; caption states diamond ≡ missing-output indicator. **Fig. 3 itself not re-plotted.** |
| C2 | P0-4 | yes | abstract, M §6, §7.3, §8 | "blind to confident wrong outputs" removed; frame-level 0.14–0.22 vs box-level 0.90 (dev) and 0.84–0.85 (independent) stated; "only because" → "for missed detections … nothing beyond" |
| C3 | P1-6 | yes | M Table 1; S §S2 | STOP 5,568 → 4,320 RGB (3,360 A + 960 B); 2,940 evaluated frames per detector; lane 7,350 session-A frames in 21 retained routes |
| C4 | P1-7 | yes | M §4.5 | lane plan frozen after 2 of 3 models' pass-1 existed, before any output was opened |
| C5 | P1-5 | yes | M §7.2 | Holm 0.084 → 0.086 (0.0859) |
| C6 | P2-10 | yes | M §1 (ii), §2 ×2, §4.4 | "untrained" → "not trained on failure labels"; pretrained components and fitted references named |
| C7 | P0-1 | yes | M §4.3, Table 6 caption | SPUR defined; calibration used one-to-one FP; agreement within 1 % (13 % RF-DETR original) |
| C8 | P0-1 | yes | M §4.3 | "signage" = any projected CARLA traffic-sign box, type unrecorded |
| C9 | P0-1 | yes | M §4.3 | budget "nominal 0.05" = 119-frame pilot (5 boxes); realised 0.083 dev (one-to-one), 0.43/0.13 independent (SPUR) |
| C10 | P0-2 | yes | M §4.4; S §S5 | full alert-budget specification (population, quantile, strict >, ties, denominators, failures not removed) |
| C11 | P0-2 | yes | M §6 | "at every fog level from 15 to 90 (5–7 % at fog 0)"; clear-weather alert rate 0–10 % |
| C12 | P0-3 | yes | M §4.4, §6; S §S5; Limitations | orientation fixed before outputs; below-chance scores genuine; true-distance bands; same-scene calibration; oracle sign |
| C13 | P1-5 | yes | M §6 | "0.26–0.28" → "0.26–0.40" (the four primary image monitors) |
| C14 | P1-5 | yes | M Table 4 | False-alarm column per row over the two named targets: contrast 85–86, Fourier 83–84, Mahalanobis 85–86, NIQE 56–58 % |
| C15 | P1-7 | yes | S Table S2 | "Blind" → "Unread"; A-D explained |
| C16 | P1-7 | yes | M, S | "pre-registered" → "pre-specified (frozen and hashed … not registered externally)" (0 occurrences of the old term remain) |
| C17 | P1-7 | yes | M Table 5 footnote | "Holm-adjusted within the four secondary tests (all 1.0)" |
| C18 | P1-9 | yes (text) | M §7.2; S §S3 | non-signage matched numbers and crossovers; **Table S12 not extended with non-signage rows** (numbers are in the S3 paragraph) |
| C19 | P2-10 | yes | M §8 headings/text, claims table, conclusion | scoped to "these CARLA scenes" |
| C20 | P0-4 | yes | M §4.4, §6, §7.3 | no dev-route lane failure is a wrong output (0 of 191/43/43/2); independent routes contain wrong outputs, counted in §7.3 |
| C21 | polish | yes (by consequence) | everywhere | the nine "not evaluated on independent scenes" statements were removed because they became false; one accurately scoped limitation remains |
| C22 | polish | **no** | — | operating-point caveat still appears ~8 times (kept to avoid losing qualifiers) |
| C23 | polish | **no** | — | "~35 scores × 8 targets" still appears 3–4 times |
| C24 | polish | **no** | — | paragraph restating Table 5 not shortened |
| C25 | polish | yes | M Table 1; S §S2 | render-count chain added |

## 2. Numerical changes

| Quantity | V4.1 | V4.2 | Basis |
|---|---|---|---|
| STOP renders (Table 1) | 5,568 | 4,320 RGB (5,568 = files) | RE-DERIVED (arithmetic, file counts in audit) |
| Holm p if one YOLO-favouring encounter were a tie | 0.084 | 0.086 | RE-DERIVED (`verify_final.py` S1e) |
| Image-monitor AURC, lane 25 m, fog 90 | 0.26–0.28 | 0.26–0.40 | READ (audit) |
| Table 4 false alarms | 83–87 % (3 rows), NIQE 56–59 % | 85–86 / 83–84 / 85–86 / 56–58 % | READ (audit, `A2_*`) |
| "at every fog level" (lane alarms) | all fogs | fog 15–90 (5–7 % at fog 0) | READ |
| Budget description | "0.05 false-positive boxes per frame" | nominal 0.05 one-to-one FP on 119 frames; realised 0.083 / 0.43 / 0.13 | READ |
| Crossover with non-signage boxes | "same pattern" | between 0.02 and 0.05; +0.055…+0.071 at ≥0.05 | READ |

**No hypothesis decision, effect size, CI, Holm p (other than the 0.084 "what-if"), count or figure value of Tables 5, 6 (values), 4 (AUROCs), 3 changed.**

## 3. New evidence integrated (IMON-1, 2026-11-26)

New M §4.7 (protocol), §7.3 and Table 7; supplement §S8 (Tables S20–S23, Figs. S9–S11, `figures/fig{2,3,4}_*.pdf` copied unchanged from `independent_monitoring/figures/`); new abstract sentences; discussion paragraph "What this means for monitoring" and two claims-table rows rewritten/added; Limitations item 4 rewritten; conclusion rewritten; S §S1 L-G7 row, Table S19 claim map, §S7 hashes. Fig. 1 of IMON-1 (8-panel pooled AUROC) was **not** included because at column width it is unreadable; Table S21 holds the same numbers.

Other additions: S §S5 paragraphs "Alert budgets, orientation and calibration" and "Monitoring conditional on an output"; M Limitations items 7 (unresolved signage type / oracle sign) and 8 (verification status); S §S7 "Verification status".

## 4. Structure and cross-reference changes
- Main sections unchanged in number; new subsections 4.7 and 7.3. Main tables: Table 7 = IMON-1 (`tab:imon`), claims table is now Table 8. Supplement: new final section S8 and Tables S20–S23, Figs. S9–S11 (appended last so no existing number moved).
- `xrefs.tex`: added keys `sec:indepmon` 7.3, `sec:imonmethods` 4.7, `tab:imon` 7, `sec:stopmethods` 4.3, `sec:monmethods` 4.4 (main), `sec:imonsupp` S8, `tab:imonh12` S20, `tab:imonpooled` S21, `fig:imonfog` S10 (supplement). `\xrcheckall` will print `MISMATCH` warnings after the second compile if any number is wrong; **this check has not been run because no compile was possible** (see `FINAL_VERIFICATION_REPORT.md`).

## 5. Unresolved items carried into V4.2 (disclosed in the manuscript)
1. Eleventh collaborator comment: not recorded anywhere (see `RESPONSE_TO_COLLABORATOR.md` §0).
2. Sign types of the "signage" boxes; rationale for the negative spurious-box distance-oracle sign.
3. CARRIED, not re-derived: `R_sign` block of Table 3, lane-gate table, Figs. 1–2, P1/P2/P4 data, most supplement tables.
4. Fig. 3 still shows the lane-reach diamond.
5. Monitors needing re-inference; wrong-output lane monitoring by confidence.
6. Reference-metadata items listed in `manuscript_v4.2/BIB_NOTES.md` (unchanged from V4.1).
7. Layout/compile status of V4.2 PDFs (not compiled in this session).
8. Archive refresh and commit (not approved; not done).
