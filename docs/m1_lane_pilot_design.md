# M1-Lane feasibility: rendering stability, lane-pilot design, AdditionalMaps STOP inventory

No acquisition, monitoring evaluation or training was run. Frozen results unchanged. F0-F3 code and report committed
(42a389dd). Code for this phase: `continuation/m1/{stability,stability_analyze,inventory2}.py` (uncommitted).
Outputs: `results_continuation/m1_stability/`, `results_continuation/m1_inventory/`.

## 1. Rendering variability (F1 follow-up)

Setup: 11 development poses (trial 1, samples 51-101 step 5) at Clear and Fog90; every condition in two fresh server
sessions; each session renders the poses forward (pass 1) and in reverse (pass 2, different exposure history).
Camera defaults found: histogram auto-exposure (speed up 3, down 1), bloom 0.675, lens flare 0.1; `ClearNoon` wind 10.

| Condition | Across sessions: px differ / PSNR median (min) | UFLD flips (396 cells) | Lane-label flips (88 cells) | Image-score noise / fog signal (max): brightness, spectrum |
|---|---|---|---|---|
| C0 original (histogram, 1 settle tick, wind 10) | 46 % / 32.7 (24.5) dB | 6 | 3 (all at 25 m; only 4 failures present) | 0.44, 0.10 |
| C1 settle 20 | 31 % / 37.2 (30.0) | 1 | 0 | 0.04, 0.06 |
| C2 settle 60 | 25 % / 38.9 (32.9) | 0 | 0 | 0.01, 0.05 |
| **C3 settle 60, wind 0** | **4 % / 51.2 (43.6)** | **0** | **0** | **0.02, 0.02** |
| C4 manual exposure, 1 tick | 64 % / 31.2 (18.2) | 2 | 1 | 0.20, 0.11 |
| C5 manual, wind 0, 1 tick | 42 % / 47.9 (27.6) | 0 | 0 | 0.08, 0.10 |
| C6 settle 60, wind 0, post-processing off | 1 % / 53.7 (28.5) | 0 | 0 | 0.06, 0.20 |

Render history (same session, reverse order) matters for every histogram condition: C0 14 UFLD flips and 7 label
flips; C3 still 3 UFLD and 2 label flips (21-23 m), brightness noise up to 0.27 of the fog signal. Contrast and dark
channel are robust (noise <= 0.08 of signal across sessions in all conditions).

Mechanisms (single static pose, captured every tick after a teleport):
* exposure / fog state converges slowly: Fog90 mean intensity 75 -> 85 (20 ticks) -> 87 (60 ticks) with histogram
  exposure AND 130 -> 141 -> 143 with manual exposure, so fog rendering itself carries temporal state (likely
  volumetric-fog / temporal-AA history), not only auto-exposure;
* animated scenery: with wind 10 the static frame keeps changing (mean |diff| to previous tick 2.0 Clear, 0.8 Fog90
  after 110 ticks); wind 0 removes most cross-session differences (C2 -> C3);
* one settle tick (original acquisition) leaves frames mid-transition, so labels near the decision boundary depend
  on the previous pose. Implication for M0/L1 (rendered with that protocol): 25 m lane labels and the brightness /
  spectral monitor scores contain a render-history component; the saved images are fixed, but re-rendering would not
  reproduce them exactly.

## 2. Proposed bounded-variability rendering protocol (P1)

Pixel identity is not achievable. P1 targets bounded, measured variability:
1. histogram auto-exposure kept (part of the experiment, as in M0); motion blur 0 (as before);
2. `wind_intensity = 0` for every weather (deviation from ClearNoon's 10; documented);
3. 60 settle ticks (3 s) after every teleport before the capture tick;
4. fixed, frozen render order per (route, fog): far -> near along the route, one fresh server session per
   (route, fog) batch, 60 warm-up ticks at the first pose;
5. repeat 20 % of (route, fog) batches in an independent session; report render-noise statistics and flag cells whose
   lane label differs between repeats ("render-unstable"; sensitivity analysis excludes them);
6. record per batch: CARLA build, map, weather, every camera attribute, settle ticks, order, session id, image SHA-256.
Acceptance (pilot gate PG1): across-session lane-label flips <= 1 % of eligible cells and <= 5 % of failures; UFLD
success flips <= 1 %; image-score noise <= 0.05 of the Clear-Fog90 signal for contrast, dark channel, spectrum.
Cost: 61 ticks per pose at 8.7 ticks/s, about 7 s per pose per server (C1, 20 ticks, would be 2.6x faster; its
cross-session label flips were 0 but within-session 1 UFLD flip; tested again in the pilot).

## 3. Independent lane routes (all towns except Town11)

Route = continuous non-junction driving-lane stretch of 95 m (50 m of poses + 45 m look-ahead), both markings on
>= 95 % of points, lane width 2.8-4.0 m; independence by greedy selection with 60 m spatial exclusion (covers adjacent
and opposite lanes); development-route area excluded.

| Town | straight (yaw span <= 10 deg) | gentle curve (<= 20 deg) | distinct roads (straight) |
|---|---|---|---|
| Town01 / Town02 | 0 / 0 | 0 / 0 | 0 |
| Town03 | 3 | 3 | 3 |
| Town04 | 7 | 11 | 7 |
| Town05 | 4 | 4 | 2 |
| Town06 | 14 | 16 | 11 |
| Town07 | 1 | 2 | 1 |
| Town10HD | 1 | 1 | 1 |
| Town11 | not inventoried (large tiled map; run stopped after > 25 min) | | |

30 independent straight routes in 6 towns (all lane width 3.5 m except Town07 3.2 m; markings broken/solid).
Town04 and Town06 are multi-lane highways/arterials, Town03/05 urban: scene diversity is limited (all CARLA renderer).

## 4. Scene-level splits, coverage and support (M1-Lane)

* Calibration: 4 routes = the pilot routes (one each from Town03, Town04, Town05, Town06), used for monitor
  normalisation, alert thresholds and any protocol tuning. Pilot data never enters evaluation.
* Evaluation: 12 routes from the remaining 26, drawn by a frozen seeded draw stratified by town (>= 3 towns, <= 5 per
  town, distinct roads); Town10HD excluded from evaluation (development town); secondary leave-one-town-out.
* Matched fog: every route at all 7 fog levels with identical poses. Matched distance: per route, the image rows whose
  camera range is 9, 15, 21 and 25 m (+-0.5 m) are fixed from geometry before rendering (bands 8.5-9.5 ... 24.5-25.5 m),
  so every route contributes to the same distance bands.
* Support rule: a fog x distance stratum is primary only with >= 30 failures and >= 30 non-failures pooled over
  evaluation routes AND failures in >= 3 evaluation routes from >= 2 towns; otherwise reported as unsupported.
  Uncertainty by route-level cluster bootstrap (12 clusters).

## 5. Lane pilot (to decide whether new scenes produce both classes)

* 4 calibration routes x fogs {0, 30, 60, 90} x 60 poses (30 m path) x 2 independent sessions under P1 = 1,920 renders
  (~2.8 GB); ~3.7 h on one server, ~1.9 h on two (GPU 0 and GPU 1); UFLD inference minutes (validated env, read-only).
* Labels: L1 lane rules (availability, geometry validity, |centre error| <= 0.30 m) at the four distance bands.
* Pilot gates:
  - PG1 render protocol: thresholds in section 2.
  - PG2 both classes: at Fog90 x 24.5-25.5 m (dev-route failure rate 42 %), pooled >= 10 failures and >= 10
    non-failures with failures in >= 2 of 4 routes; projected full-experiment support >= 30 / 30 in >= 1 stratum with
    failures in >= 3 evaluation routes. If failures appear only on one route or none, M1-Lane is NO-GO as designed.
  - PG3 sanity: clear availability >= 0.9 at 9 m on every route; GT consistent across fogs; markings recorded.
  - PG4 bridge: the 20 development poses re-rendered under P1, shift vs the saved originals documented.

## 6. Smallest scientifically useful M1-Lane

4 calibration + 12 evaluation routes, 7 fog levels, 100 poses (50 m) per route = 11,200 renders + 20 % repeats
(13,440) under P1, about 16 GB; about 26 h on one server, about 13 h on two GPUs (about 5 h with C1 settle if PG1 shows
it equivalent). Go/no-go before full acquisition: FG1 P1 frozen and PG1 passed; FG2 split frozen by seeded draw;
FG3 pilot projection meets the support rule; FG4 compute <= 24 h wall-clock and disk <= 50 GB; FG5 analysis plan frozen
(labels, monitors, metrics as M0, route-level bootstrap, render-unstable sensitivity). Tests: M0 hypotheses H1 (lane
failures are missing outputs), H2 (image-only monitors vs distance/fog oracles in fog x distance strata), H3 (clear
budget inflation), H6 (far, foggy lane failures) on independent routes.

## 7. AdditionalMaps STOP inventory

Package `AdditionalMaps_0.9.16.tar.gz`: 14,818,817,800 B (= HTTP Content-Length), SHA-256
70420896be66b454ebc97e4c80c3d90d80c9bfcfef78b6e23dd7b7cdf4f5649c; contains Town06, Town07, Town11; extracted into the
CARLA install (30 GB total; 1.7 TB free). Physical STOP sign = visual sign box within 10 m of the trigger and > 200
sign pixels rendered 15 m before it; independence = distinct junction id (signs at one intersection count once).

| Town | STOP actors | physical signs | independent intersections |
|---|---|---|---|
| Town01, Town02 | 0 | 0 | 0 |
| Town03 | 20 | 0 (painted markings) | 0 |
| Town04 | 8 | 0 (painted markings) | 0 |
| Town05 | 33 | 8 | 3 |
| Town06 | 1 | 0 | 0 |
| Town07 | 19 | 19 (rural junctions, verified visually) | 6 |
| Town10HD | 3 | 3 | 1 (development junction) |
| Town11 | 0 | 0 | 0 |

Total 30 physical signs at 10 independent intersections in 3 towns; excluding the development junction, 9 intersections
in 2 towns (Town05, Town07). The STOP part of M1 (>= 16 independent encounters, >= 3 towns) remains infeasible with the
installed assets; Town12, Town13 and Town15 appear in the map list but were not downloaded (separate packages) and are
not inventoried. A STOP pilot would be limited to 9 intersection-level encounters and must be labelled underpowered.

## 8. Limitations

Stability tests used one route, 11 poses and two fog levels; P1 thresholds come from that small sample and are
re-tested in the pilot. Exposure / fog temporal state is a CARLA rendering property, not a camera model. Wind 0 deviates
from the original acquisition, so M1 renders are not directly comparable with M0/L1 images (bridge PG4). All scenes
share one renderer and asset style; independence is at route level within CARLA only.
