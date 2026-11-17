# L1 smoke test: S3 failure investigation (S4 not run: protocol stops at the first failure)

Run: results_continuation/lane_eval/l1_smoke_r2 (l1_smoke = earlier attempt stopped by an over-strict
repo-clean check in S0; fixed to "no tracked changes, only weights/ untracked").
S0, S1, S2 pass. S3 FAIL against the frozen protocol (identical success flags, <= 0.5 px):
786 comparisons over 2 recordings x 5 rows; 2 success-flag mismatches, 3 missing-value mismatches,
3 coordinates > 0.5 px (6.05, 3.19, 2.00 px; 0.54 px at y=504 counted in both saved sources).
Median |diff| 0.0044 px, P90 0.011, P99 0.022 px.

All 7 outlier (frame,row) cells are discrete-decoder knife edges:
* loc_row arg-max near ties at the anchors bracketing the row: top-1 minus top-2 logit 0.0010-0.0045
  (sid 86/410, 135/504, 52/391, 66/410) -> the 3-cell soft-argmax window shifts by one grid cell (6.43 px);
* exist_row probability at the lane end anchor 0.501 / 0.491 (sid 67/396-391, 84/410) -> the row falls
  inside or outside the decoded span.
Diagnostic recomputation of these frames under GPU+TF32 (default), GPU strict FP32 and CPU FP32 gives the
same outputs in all three modes (<= 0.003 px apart), all differing from the saved values identically:
the new environment is self-consistent; the original software stack (versions unrecorded) produced logits
that fall on the other side of these near ties. Not a preprocessing or weights error (S1: 0 missing /
0 unexpected keys; 99 % of coordinates within 0.022 px).
