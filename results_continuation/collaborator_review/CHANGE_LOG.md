# Proposed manuscript change log (V4.1 → V4.2 candidate)

**Nothing below has been applied.** V4.1 is untouched (all files re-hashed against `SHA256SUMS.txt`: 0 mismatches).
Line numbers: `manuscript_v4.1/main.tex` (M) and `supp.tex` (S). Impact: NONE / CHANGED / NOT YET VERIFIED.
Priority order: must-fix (wrong or unsupported) → should-fix (undisclosed or imprecise) → polish.

## Must fix

| # | Item | Where | Current text (short) | Proposed | Impact |
|---|---|---|---|---|---|
| C1 | P0-4 | M553–556, Fig. 3 caption M579–583, S Table S13 | "best decision-coupled lane score (lane reach …) reaches AUPRC 1.00" | Say lane reach is a deterministic function of the availability output that defines the label (reach > 18 ⇔ missing at 25 m: 191/191, 0 FP) and that a plain missing-output indicator scores the same; rename or drop the Fig. 3 diamond | NONE (interpretation) |
| C2 | P0-4 | M559–561, M822–824, abstract M67–68 | "blind to confident wrong outputs"; "a confidently accepted wrong box looks like a success"; "only because they re-read the decision" | "For misses, max. confidence and energy add nothing beyond the accept/reject decision (no-box indicator AUROC 0.998–1.000). Frame-level confidence cannot flag a spurious box coexisting with a confident correct detection (AUROC 0.14–0.22 among frames with a box); box-level confidence separates correct from spurious accepted boxes (AUROC 0.90, development route)" | NONE printed; new numbers added |
| C3 | P1-6 | M194 (Table 1 STOP row) | "5{,}568" renders | "4{,}320 RGB (3{,}360 session A, 960 session B); 14 retained encounters give 2{,}940 evaluated frames per detector" | CHANGED (5,568 → 4,320) |
| C4 | P1-7 | M381 | "frozen before the outputs they govern existed" | Restrict to protocols, STOP plan and acquisition amendments; lane plan: "frozen after two of three models' inference had run but before any output was opened" (CLRNet/LaneATT pass 1: 17:25; plan 17:32:41; UFLD pass 1: 17:34:05) | NONE |
| C5 | P1-5 | M714 | "Holm p would be 0.084" | "0.086" (exact 0.0859) | CHANGED (0.084 → 0.086) |
| C6 | P2-10 | M112, 159, 163, 346 | "untrained" monitors | "not trained on failure labels; use pretrained components (detector heads, NIQE, BRISQUE) or reference statistics fitted on clear development frames (z-normalisation, spectral reference, Mahalanobis Gaussian)" | NONE |

## Should fix

| # | Item | Where | Proposed | Impact |
|---|---|---|---|---|
| C7 | P0-1 | M312, M321, Table `tab:fptransfer` caption | Define "spurious box (SPUR)" once; do not call it "false positive"; state that the 0.05 budget was calibrated on one-to-one FP (accepted − 1[hit], duplicates and IoU 0.1–0.5 boxes count) while the evaluated quantity is SPUR (IoU < 0.1); note agreement within 1 % at fpb (YOLO 1,265 vs 1,261; RF-DETR 376 vs 373 over 2,940 frames) and 13 % at RF-DETR original (8,981 vs 7,929) | NONE |
| C8 | P0-1 | M320–323 | "signage" = any CARLA traffic-sign box (type not recorded), not necessarily a STOP sign | NONE |
| C9 | P0-1 | M312–316 | "budget 0.05" = nominal on a 119-frame pilot (5 boxes); realised 0.083 on all development recordings and 0.43 / 0.13 on independent scenes (SPUR) | NONE |
| C10 | P0-2 | M368–372 | Full alert-budget specification: calibration population (clear frames of the other four variants; lane: GT-eligible frames; STOP: within the true-distance band), failures not removed, "higher" quantile, strict ">", ties, denominator (non-failure frames, all distances, all fogs), realised clear alert rates 0–10 % | NONE |
| C11 | P0-2 | M570–572 | "at every fog level" → "at every fog level from 15 to 90 (5–7 % at fog 0)" | NONE |
| C12 | P0-3 | M368–376, M567 | State: orientation fixed in code before any output ("higher = riskier"), never flipped; below-chance scores are genuine (BRISQUE, spurious max. confidence, `n_accepted`); STOP calibration uses true-distance bands; calibration is same-scene; distance oracle for spurious boxes is oriented towards nearer frames | NONE |
| C13 | P1-5 | M596–597 | "image scores 0.26–0.28" → "0.26–0.40" (0.262, 0.284, 0.399, 0.399) | CHANGED (range) |
| C14 | P1-5 | Table 4 "False alarms" | Per-row ranges over the two targets named in the caption (miss, spurious): contrast 85–86 %, Fourier 83–84 %, Mahalanobis 85–86 %, NIQE 56–58 %. The printed 83–87 % (three rows) and 56–59 % (NIQE) only hold as unions that include the background/signage sub-targets; fix the caption or the ranges | CHANGED (range, minor) |
| C15 | P1-7 | S84–85, Table S2 row A-D | "Blind" → "made before any output was read" (A-D was decided with CLRNet/LaneATT pass 1 already written) | NONE |
| C16 | P1-7 | M73, 116, 121, 174, 755, 868; S45 | "pre-registered" → "pre-specified (frozen and hashed internally before the outputs were read)" | NONE |
| C17 | P1-7 | M645–647 | "Holm-adjusted as if in the family" → "Holm-adjusted within the four secondary tests (all 1.0)" | NONE |
| C18 | P1-9 | M754–755, S Table S12 | "same budget-dependent pattern" → state the non-signage numbers (−0.042, −0.038 at 0.01/0.02; +0.069 … +0.055 at 0.05–0.5; fixed-threshold CIs exclude zero from 0.05) and "crossover between 0.1 and 0.2 with SPUR, between 0.02 and 0.05 with non-signage boxes" | NONE printed; new numbers added |
| C19 | P2-10 | M819–821, 803–811, 863–864 | Scope the generalising sentences ("in these CARLA scenes"; "on this development route") | NONE |
| C20 | P0-4 | M522 / new para | Add: no development-route lane failure is a wrong output (0 of 191/43/43/2), so wrong-output lane monitoring is untestable there; the independent routes contain wrong outputs (CLRNet 132–216 per fog, LaneATT 30–107) but no confidence was saved | NONE |

## Polish

| # | Where | Change |
|---|---|---|
| C21 | M75–76, 166–167, 208, 521–522, 603–604, 797–798, 826, 848–849, 870–871 | "Monitors not evaluated on independent scenes" appears 9 times; keep in the abstract, §6 opening, Limitations; delete elsewhere |
| C22 | M73–75, 308–316, 478–483, 745–756, 789–790, 812–817, 843–845, 868–870 | Operating-point caveat appears 8 times; keep §4, §7.2, Limitations |
| C23 | M521, 602, 798, 849 | "~35 scores × 8 targets" four times; keep two |
| C24 | M654–661 | Paragraph restates Table 3; shorten |
| C25 | S Table S19 / Table S1 | Add count chain for lane and STOP renders (P1-6) |

## Not changed by this audit (verified)

Table 3 (all rows), Table `tab:fptransfer` values, Table 4 AUROC values, Table `tab:stop` coverage and sustained range, abstract and conclusion numbers, Fig. 3 data, lane count 12,600, Holm families and adjusted p-values, SG2 and L-G3 exclusions, V4.1 file hashes.
