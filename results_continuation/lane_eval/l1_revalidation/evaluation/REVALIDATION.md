# L1 cross-environment revalidation (POST-HOC revised protocol)

* Original strict S3 (l1_smoke_r2): **FAIL** (identical success flags and max |dx| <= 0.5 px not met). Preserved.
* Revised post-hoc protocol (frozen 2026-11-17T20:54:24Z in ../protocol_frozen.json before evaluation): **PASS**.
* This is **not an exact reproduction** of the saved v1 UFLD outputs.

Unique cells (y=504 counted once; the two saved sources were checked identical): 610.
Success flags 608/610 agree (99.67 %). Missing values: 3 of 1,220 boundaries differ. Coordinates (804 boundaries
present in both): median 0.0047, P90 0.0114, P99 0.0237, max 6.05 px; 4 boundaries > 0.5 px.
Outlier cells (union, no double counting): 7 = 2 flag+missing, 1 missing only, 4 coordinate only; all 7 explained by
a recorded decoder near tie (loc_row top-2 margin 0.0010-0.0045 logits, or p_exist 0.5012 / 0.4907).
S4: 3 independent processes -> per-frame logits SHA-256, decoded cells and all-lane anchor tables bit-identical;
also identical to the l1_smoke_r2 run; near-tie cells identical across runs.
v1 metrics recomputed with new outputs (trial 1, clear and fog30): formal rows unchanged in availability
(504: 88/88 both; 410: 55/55 clear, 45/55 fog30), conditional MAE change <= 0.02 px (0.07 cm); exploratory rows
change by <= 1 frame. Materiality stop rules: none triggered.
