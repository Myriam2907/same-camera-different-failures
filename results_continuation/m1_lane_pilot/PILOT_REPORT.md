# M1-Lane pilot under frozen protocol P1: report

Status: all four mandatory gates PASS against the criteria frozen before rendering (`protocol_frozen.json`,
2026-11-18). Development-route bridge renders are reported separately and never pooled with pilot data.
No full acquisition, monitoring evaluation, training or STOP work was done.

## Setup (frozen)
P1: histogram auto-exposure (CARLA defaults), motion blur 0, wind 0, 60 settle ticks per pose + 60 warm-up ticks,
fixed far-to-near order (driving direction, pose 0 -> 59), fresh server per (route, fog, session), two independent
sessions per batch (each pair on different GPUs). Routes (rule: straightest straight10 route per town):
R1 Town03, R2 Town04, R3 Town05, R4 Town06; 60 poses at 0.5 m; fog 0/30/60/90; rows fixed per route for 9/15/21/25 m
(eligible frames at 25 m: R1 6, R2 45, R3 29, R4 60). 1,920 pilot renders + 80 bridge renders.

## Gates
| Gate | Result | Key numbers |
|---|---|---|
| PG1 render protocol | PASS | 3,020 eligible cell pairs; label flips 1 (0.03 % of cells, 0.32 % of 312.5 failures); UFLD success flips 1 (0.03 %); |dx| median 0.0005, P99 0.013, max 2.2 px; image noise/fog signal P95: contrast 0.0001, dark channel 0.0006, spectrum 0.005; PSNR median 74.5 dB (min 53.6), 19/960 image pairs identical |
| PG2 both classes (Fog90 x 25 m) | PASS | pooled session 1: 63 failures / 77 non-failures, failures on 3 of 4 routes (session 2 identical) |
| PG3 sanity | PASS | clear 9 m availability 1.00 on every route and session; camera poses identical across fogs and sessions; markings recorded |
| PG4 bridge | PASS | camera vs saved pose <= 6.4e-6 m; Clear: PSNR median 26.0 dB vs originals, 0 UFLD / label flips (34 cells); Fog30: PSNR 31.3 dB, 3 label flips (original 3 failures at 25 m -> 0 under P1) |

The single render-unstable cell (R3, Fog30, pose 17, 21 m; fail in session 2 only) carries a recorded decoder near tie
in session 1; it is kept in `analysis/render_unstable_cells.csv`.

## PG2 per route (Fog90, 25 m band, session 1 = session 2)
| Route | Eligible | Failures | Non-failures |
|---|---|---|---|
| R1 Town03 | 6 | 0 | 6 |
| R2 Town04 | 45 | 45 | 0 |
| R3 Town05 | 29 | 9 | 20 |
| R4 Town06 | 60 | 9 | 51 |

## Route-level variability (failures, session 1)
| Route / distance | Fog0 | Fog30 | Fog60 | Fog90 |
|---|---|---|---|---|
| R2 Town04, 21 m / 25 m | 0 / 0 | 3 / 44 | 0 / 36 | 22 / 45 |
| R3 Town05, 21 m / 25 m | 0 / 0 | 12 / 21 | 0 / 0 | 0 / 9 |
| R4 Town06, 15 / 21 / 25 m | 0 / 0 / 0 | 7 / 45 / 47 | 0 / 1 / 11 | 0 / 0 / 9 |
| R1 Town03 (all rows) | 0 | 0 | 0 | 0 |
No route fails at 9 m or in clear weather. Near-tie rates reach 0.17-0.31 of cells at 21-25 m in fog (R2, R4).

Observations (descriptive, not tested): (1) failures again occur only at far rows in fog; (2) the Fog30 > Fog90 failure
pattern seen on the development route recurs on R3 and R4 (R4 25 m: 47 at Fog30 vs 9 at Fog90), consistent with the
camera-exposure effect; (3) failure prevalence is strongly route-dependent: R2 fails every eligible 25 m frame from
Fog30 on (no within-route non-failures), R1 has too few eligible far frames (6 at 25 m, 10 at 21 m) to be informative.
Within-route both classes at Fog90 x 25 m exist only on R3 and R4.

## Bridge (PG4) interpretation
P1 (wind 0, 60 settle ticks) does not reproduce the original development images (PSNR 26-31 dB): the original
acquisition used 1 settle tick and wind 10. The three original Fog30 failures at 25 m disappear under P1, i.e. those
original labels were sensitive to rendering history. M1 numbers must not be pooled with M0/L1 numbers.

## Runtime, disk, cost
Rendering 00:46:37-01:46:17 UTC (59.7 min wall, both GPUs, mean utilisation ~70 % each); summed batch wall 7,112 s;
pilot render time 6,081 s for 1,920 poses = 3.17 s per pose per server (61 ticks). Disk: renders 1.6 GB, bridge 107 MB,
analysis 0.7 MB. CARLA install 30 GB (archives deleted after file-by-file verification; 2,683 base files replaced by
AdditionalMaps versions, all accounted for; hashes in `carla_install_record/`). Projected full M1-Lane (4 + 12 routes,
7 fogs, 100 poses, +20 % repeats = 13,440 renders): 11.8 server-hours, ~5.9 h wall on 2 GPUs, ~11.9 GB.

## Limitations
One route per town (town and route effects confounded); 60 poses per route; four fog levels; R1 nearly uninformative
at far rows; all routes 3.5 m lanes in one renderer; PG thresholds were set from a small stability sample; P1 removes
wind animation and therefore differs from the original acquisition.

## For the next stage (proposals, not applied to this pilot)
Pre-register for full M1-Lane: a minimum of 30 eligible frames per route in the 25 m band (would exclude routes like
R1); report per-route prevalence and treat routes with no within-route non-failures (like R2) as a scene-level effect,
not noise; keep the route-level bootstrap as the uncertainty unit.
