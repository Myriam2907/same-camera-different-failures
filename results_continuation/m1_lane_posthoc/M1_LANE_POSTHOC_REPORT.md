# M1-Lane — Town07 render-instability diagnosis and post-hoc sensitivity analysis

> **STATUS OF THE FROZEN EXPERIMENT: `STOPPED_GATE_FAIL` at VB1 (unchanged).**
> Everything below is **POST-HOC and EXPLORATORY**. It is not the confirmatory M1-Lane result, does not convert
> the VB1 failure into a pass, and must not be reported as confirmatory. No gate threshold, label, frozen file
> or acquired image was changed; no CARLA rendering, no GPU, no re-inference was used.

Generated 2026-11-18 on `supermicro-528g-h27h14`. Inputs: `results_continuation/m1_lane/` (read-only).
Outputs: `results_continuation/m1_lane_posthoc/` only. Code: `continuation/m1lane_posthoc/` (untracked, not committed).

## 1. Frozen result preserved

| Gate | Frozen result |
|---|---|
| VA1 completeness, VA2 geometry, VA3 image stability (pooled) | PASS |
| VB3 inference, label_implementation, VB2 sanity | PASS |
| **VB1 render-stability of labels** | **FAIL** — 33 flips / 564.5 mean failures = **5.85 %** (limit 5 %); 0.41 % of cells (limit 1 %) |
| evaluate, report | never run (stopped by protocol) |

Integrity: SHA-256 of all 14,139 files under `m1_lane/` recorded before this work and re-verified after
(`integrity/`). Frozen code `pipeline.py` / `report.py` hashes unchanged; `load_frozen` integrity checks passed in
every post-hoc run.

## 2. Diagnosis of the E12_Town07 instability (cause not assumed; evidence only)

**Where.** 28 of the 33 VB1 flips are in one repeat batch, E12_Town07 fog 60 (28/400 eligible cells = 7 %).
The other 5 flips are in C2 (1), C4 (2), E03 (2). Town07 also is unstable at fog 0 (no flips there because
nearly no failures at fog 0).

**What was ruled out (existing data):**

| Candidate | Evidence | Verdict |
|---|---|---|
| GPU difference | All 23 repeat pairs were rendered on the opposite GPU (by design); the 21 non-Town07 pairs are near pixel-identical (mean \|Δ\| ≤ 0.0005 grey, several PNGs bit-identical) | not sufficient |
| Simulator frame-counter offset | Other pairs have offsets up to +34 frames and stay stable; E12 fog 0 has offset 0 and is unstable | not the cause |
| Camera pose | Camera poses identical in both sessions (all pairs) | ruled out |
| Global exposure / tone change | An affine fit s2 ≈ a·s1 + b explains only ~6 % of the E12 fog-60 difference (gain 0.986, offset 0.015) | not primarily global |

**What the difference looks like (`audit/figures/diffmaps_mean.png`, `E12_fog60_triplets.png`):**
- Localised to the dense roadside crop vegetation along both sides of the road (difference follows plant
  edges); road surface and lane paint change little. Mean \|Δ\| image thirds (fog 60): top 0.003, middle 0.013,
  bottom 0.009 (grey 0–1); non-Town07 routes ≈ 0.0000.
- At fog 60 session 2 is brighter on average (85 % of poses; +0.0056 grey), and the signed difference varies
  *smoothly and quasi-periodically along the pose sequence* (Spearman pose vs Δ = 0.57; `E12_fog60_per_pose.png`).
- **Interpretation (corrected 2026-11-19):** the instability is a **time-varying render state concentrated on
  roadside vegetation; its cause is unknown**. It is not reproduced between fresh server sessions, and Town07 is the
  only route dominated by near-road crops. *Correction:* an earlier version of this paragraph suggested
  wind-animated foliage. M1 renders used **wind 0** (protocol P1, `docs/m1_lane_pilot_design.md`), so wind-driven
  sway is not a supported explanation. Identifying the cause needs a new diagnostic render (see §7); it cannot be
  determined from saved data. The original wording is preserved in archive `scdf_continuation_20261118`.

**How it reaches the labels.** UFLD far-row p_exist rises in session 2 (0.693 → 0.740); success 0.858 → 0.908.
Flips are asymmetric (24 fail→ok, 4 ok→fail) and occur where far-lane confidence is already marginal
(poses 0–8, 92–96), not where the image change is largest (Spearman \|Δ\| vs flips ≈ −0.08). 18/33 flips are
near-ties. So: a small, systematic image perturbation tips borderline far-range cells.

## 3. Why pooled VA3 missed it

VA3 = P95 over **all 2,300 pooled repeat pairs** of noise/signal for contrast, dark channel, spectrum; **brightness
is recorded but not gated.**

| Score | pooled P95 | pooled P95 w/o E12 | E12 P95 | share of E12 pairs > 0.05 | share of all pairs > 0.05 |
|---|---|---|---|---|---|
| contrast | 0.017 | 0.0003 | **0.091** | 10.5 % | 0.9 % |
| dark channel | 0.013 | 0.003 | **0.084** | 21 % | 1.8 % |
| spectrum | 0.036 | 0.023 | **0.062** | 17.5 % | 2.7 % |
| brightness (not gated) | **0.209** | 0.003 | **1.49** | 87 % | 7.7 % |

E12 is 200/2,300 pairs (8.7 %), and only 10–21 % of *its* pairs exceed 0.05 on the gated scores, so <5 % of the
pooled pairs exceed the limit → pooled P95 passes. Brightness alone would have failed the pooled gate. The
Town07 brightness ratio is also inflated by a small denominator (fog changes Town07 mean brightness by only
0.012), but the raw session difference (0.0018–0.0062) is ~100× that of every other route, so it is real.
**Caveat for any revised gate:** applied per route × fog, the frozen *spectrum* score would also flag C1 fog 60
(0.094) and C3 fog 45 (0.075), whose images are near-identical and produced no flips — the spectral ratio is
fragile when the fog signal is small. A per-stratum gate should use raw pixel statistics, not only ratios.

Per route × fog table: `audit/stability_per_route_fog.csv`; figure `audit/figures/stability_per_route_fog.png`.

## 4. Is a post-hoc sensitivity analysis supported by existing outputs?

Yes. Inference (VB3 PASS, deterministic) and labels exist for all 54,000 cells; the frozen `cmd_evaluate` was run
**unmodified** (imported, outputs redirected) with the frozen monitors, calibration-route-only normalisation,
calibration-clear alert thresholds, scene split, support rule and bootstrap seeds. No threshold used
evaluation labels (VB4 leakage check PASS in both variants).

- `town07_included`: frozen inputs, 12 evaluation routes.
- `town07_excluded`: E12 removed from the evaluation list and from a filtered *copy* of the label table.
- Each variant run twice in separate processes: **all 19 output files byte-identical** (determinism as in the plan).

## 5. Exploratory results (eval routes, session 1)

### 5.1 Lane performance
| | Town07 included | Town07 excluded |
|---|---|---|
| eligible cells / failures | 33,411 / 4,007 | 30,611 / 3,688 |
| availability | 0.880 | 0.880 |
| failure prevalence | 0.120 | 0.120 |
| centre error \| available & valid: median / P90 | 0.013 / 0.072 m | 0.013 / 0.070 m |
| **failures that are missing output (H1)** | **99.7 %** | **100 %** |

By distance (included): 9 m 1.1 % · 15 m 6.0 % · 21 m 17.9 % · 25 m 23.1 %.
By fog: clear 0.1 % · 15 → 8.6 % · **30 → 21.9 % (peak)** · 45–90 → 12–15 %. The fog effect is *non-monotonic*.

**Per route (pooled prevalence):** E03_Town04 42 %, E04_Town04 35 %, E05_Town04 22 %, E01_Town03 13 %,
**E12_Town07 11 %**, E10 9 %, E08 6 %, E09 3 %, E02 1.4 %, E06/E07/E11 ≤ 0.4 %. Town04 = 69 % of all failures.
Route-specific fog patterns are strongly heterogeneous (E05: 66–83 % at fog 15–30, 0 % at fog 45–75; E04: ~0 %
up to fog 30, ~68 % at fog 45–60). E12 is the most monotonic route (0 → 29 % from fog 0 to 90).
Route-bootstrap CIs on fog × distance prevalence are wide (e.g. fog 30 / 25 m: 0.36 [0.15, 0.61]).
Reliable range: 25 m on every route in clear weather; drops to 9 m or `<9` on 5 routes at some fog level.

### 5.2 Monitoring — pooled stratum (AUROC [route-bootstrap 95 % CI]; prevalence 0.12)

| Family | Monitor | Included | Excluded | AUPRC (incl.) |
|---|---|---|---|---|
| image-only | contrast | 0.61 [0.50, 0.73] | 0.62 [0.49, 0.77] | 0.21 |
| image-only | dark channel | 0.60 [0.43, 0.75] | 0.61 [0.43, 0.79] | 0.18 |
| image-only | spectral distance | 0.61 [0.40, 0.73] | 0.62 [0.40, 0.75] | 0.15 |
| image-only | \|brightness z\| | 0.54 [0.38, 0.83] | 0.53 [0.36, 0.85] | 0.16 |
| decision-coupled | far p_exist | **0.96 [0.93, 0.98]** | 0.96 [0.92, 0.98] | 0.70 |
| decision-coupled | far margin | 0.67 [0.58, 0.85] | 0.67 [0.57, 0.89] | 0.25 |
| output-consistency | width instability | 0.90 [0.86, 0.94] | 0.90 [0.85, 0.95] | 0.56 |
| output-derived (secondary) | reach | 0.96 [0.93, 0.98] | 0.96 [0.93, 0.99] | 0.72 |
| oracle | fog | 0.59 | 0.57 | 0.14 |
| oracle | distance | 0.74 [0.70, 0.78] | 0.74 [0.69, 0.79] | 0.22 |
| baseline | random | 0.51 | 0.51 | 0.12 |

Risk–coverage (pooled, included): excess AURC — p_exist 0.005, reach 0.006, width 0.031, distance oracle 0.042,
image-only 0.069–0.105, random 0.110.

### 5.3 Within fog × distance strata (oracles are constant → the honest test of added value)
Supported strata: **18 included / 13 excluded**.

| Monitor | median AUROC (incl.) | strata with CI lower bound > 0.5 |
|---|---|---|
| contrast | 0.56 | 0 / 18 |
| dark channel | 0.48 | 0 / 18 |
| spectral distance | 0.58 | 1 / 18 |
| \|brightness z\| | 0.47 | 0 / 18 |
| far margin | 0.64 | 4 / 18 |
| far p_exist | 0.99 | 18 / 18 |
| width instability | 0.94 | 18 / 18 |

Excluded variant: identical conclusions (image-only 0 / 13 strata with CI > 0.5).

### 5.4 Alerts (thresholds from calibration-route clear frames, α = 0.05)
- **H3 clear-weather alert rate on new routes:** contrast 3.5 % [0, 10.5], dark channel 0 %, brightness 6.4 % [0, 19],
  **spectral distance 35 % [13, 60] (7× budget)**; lane-model monitors 0 %.
- Image-only monitors alert on 70–95 % of *all* foggy cells (recall ≈ alert rate → fog detectors, not failure
  detectors). Lane-model monitors with the frozen clear-frame thresholds alert on ≈ 0 % of cells at every fog
  level (recall ≤ 0.3 %): high AUROC but **unusable under the frozen alert rule** (not re-tuned, by design).

### 5.5 Robustness
- AUROC change excluded − included, strata supported in both (n = 23): median |Δ| ≤ 0.04 for every monitor.
- Render-unstable cells excluded / near-tie cells excluded: pooled AUROC changes ≤ 0.01.
- Leave-one-town-out: image-only pooled AUROC drops to 0.39–0.47 when Town04 is left out (contrast, dark channel,
  spectrum), while brightness rises to 0.76 → image-only discrimination is carried by town composition.
- Per-route image-only AUROC ranges 0.15–0.96 with sign reversals (e.g. dark channel 0.22 on E01, 0.96 on E05).

## 6. Interpretation

**Genuine vs decision-coupled.** Failures are essentially *missing outputs* (H1, 99.7 %). Far p_exist is the
quantity UFLD thresholds to decide whether a lane exists, reach and width-instability are computed from the same
output (width instability is defined as 1 when there is no output at the 21 m row → AUROC 1.000 at 21 m).
Their near-perfect AUROC is therefore **largely definitional/decision-coupled**, not evidence of predictive
monitoring; at run time a missing output is already self-evident. Image-only monitors are the only family
independent of the lane model, and they show **no reliable within-stratum value** (0/18 strata), pooled AUROC
≈ 0.6 with CIs reaching 0.5, below the distance oracle, and route/town-confounded behaviour. Their pooled signal
is mostly a fog-presence proxy under a non-monotonic, route-specific fog response.

**Hypotheses (exploratory evidence only):**
| | Statement | Post-hoc evidence |
|---|---|---|
| H1 | failures predominantly missing outputs | supported (99.7–100 %) |
| H2 | image-only vs fog/distance oracles within supported strata | **not supported** (no within-stratum value; pooled below distance oracle) |
| H3 | clear-weather alert budget preserved on new routes | mixed: contrast, dark channel OK; spectral distance fails (7×); brightness inconclusive |
| H6 | failures concentrate at far rows in fog | distance: supported (1 % → 23 %); fog: present but non-monotonic and route-specific |
| Independent-scene generalisation | | new *routes* in calibration towns: conclusions stable across 11–12 routes but town-dominated (Town04 69 % of failures; 3 routes ~0 failures). **New *town*: only E12_Town07 — n = 1 route, and it is the render-unstable one.** No unseen-town claim is supported. |

**Town07 matters for support, not for values.** Excluding E12 changes metric values negligibly but removes
support from 6 strata (9 m pooled; fog 30/9 m; fog 45/60/75/90 at 15 m), because E12 supplies the second town
or third route with failures.

**Unexpected findings:** (i) non-monotonic fog response peaking at fog 30, route-specific; (ii) Town04 dominance;
(iii) frozen clear-frame alert thresholds make lane-model monitors silent; (iv) spectral-distance alert budget
inflation 7× on new routes; (v) per-stratum spectral stability ratio is fragile on stable routes.

## 7. Is a later independent Town07 re-render scientifically necessary?

- **For the within-town monitoring conclusions: no.** They are insensitive to Town07 (values and conclusions
  identical with/without E12, render-unstable cells excluded or not).
- **For any confirmatory M1-Lane claim, and for any unseen-town generalisation claim: yes — as a new,
  pre-registered acquisition (M1-Lane v2), not as a patch to the frozen run.** The frozen VB1 failure stands.
  Recommended design (not executed):
  1. Diagnostic first (~10 min GPU when GPUs are free): render E12 fog 0 and fog 60 a third and fourth time in
     fresh sessions, same GPU and opposite GPU, to test the time-varying-vegetation hypothesis (check whether a
     simulator setting such as vegetation/wind animation can be fixed — not verified).
  2. Pre-register a per-route × fog stability gate that includes brightness and raw pixel \|Δ\|, ≥ 2 repeats for
     every unseen-town route.
  3. Add ≥ 3 routes from ≥ 2 towns absent from calibration (Town07 + others), so an unseen-town claim is not n = 1.
  4. Freeze the alert-threshold rule issue (clear-frame quantile makes lane-model monitors silent) as a declared
     design change before seeing new data.

## 8. Recommendations for the final paper

1. Report M1-Lane as **stopped at the pre-registered VB1 gate** with the Town07 diagnosis; present §5 only as a
   clearly labelled exploratory sensitivity analysis (both variants side by side).
2. Make the decision-coupling explicit: high AUROC of p_exist / reach / width instability reflects that failures
   are missing outputs; do not present them as independent failure prediction.
3. State the negative image-only result plainly: no within-stratum value; pooled ≈ 0.6 AUROC, town-confounded.
4. Do not claim unseen-town generalisation. Describe the evaluation as new routes in calibration towns plus one
   unstable unseen-town route.
5. Report route heterogeneity and wide route-bootstrap CIs; the effective sample is 11–12 routes, not 30k cells.
6. Methods: document the pooled-VA3 dilution and brightness omission as a lesson; propose per-stratum raw-pixel
   stability gates for future work.

## Files
`audit/` — repeat-batch metadata, pixel pair statistics, per route × fog stability, UFLD repeat stability,
E12 per-pose table, VA3 pooling explanation, figures. `town07_included/`, `town07_excluded/` — `analysis/run_1`,
`run_2` (frozen evaluate outputs). `comparison/` — side-by-side tables. `integrity/` — before/after hashes.
