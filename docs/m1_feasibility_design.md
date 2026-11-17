# M1: independent-scene validation, feasibility audit and experiment design (no acquisition)

Purpose: test whether the M0 findings (development route only) hold on independent CARLA scenes, with scene-level
calibration/evaluation separation. Nothing has been installed, downloaded or collected.

## 1. Server feasibility audit (read-only)

| Item | Finding | Status |
|---|---|---|
| GPU | 2x NVIDIA H200 NVL (Hopper), driver 595.91.07 (server branch), idle, MIG off, no display | ok |
| Graphics API | ctypes probe of the system Vulkan loader: both H200 expose Vulkan 1.4.329 with a graphics-capable queue family (flags 0xF, 16 queues); EGL lists 5 devices; NVIDIA Vulkan ICD and EGL/GLX libraries (`libnvidia-gl-595-server`) installed | hardware/driver support headless Vulkan; CARLA itself untested |
| CPU fallback risk | Mesa llvmpipe Vulkan ICD also present | must pin CARLA to the NVIDIA ICD (`VK_ICD_FILENAMES`, `-graphicsadapter`) and verify GPU use |
| OS | Ubuntu 24.04.5, glibc 2.39; Ubuntu 24.04 is not an officially listed CARLA 0.9.16 platform (release targets earlier Ubuntu LTS) | risk; gate F0 |
| Privileges | no sudo; not in the docker group (docker socket denied) although `nvidia-ctk` exists | Docker route unavailable; user-level native package only; missing system libraries cannot be apt-installed |
| Libraries | `libvulkan1` 1.3.275, `mesa-vulkan-drivers`, `xserver-xorg-core` present; `libomp`, SDL2 not found | possible blocker if the server/client needs them; gate F0 |
| Package size | `CARLA_0.9.16.tar.gz` 8,346,095,504 B; `AdditionalMaps_0.9.16.tar.gz` 14,818,817,800 B (HEAD requests) | base towns sufficient for MVP |
| Python client | PyPI `carla==0.9.16` wheels cp310/cp311/cp312 manylinux_2_31 | ok (new env) |
| Disk / RAM | 1.7 TB free; 755 GB RAM (705 GB available) | ok |
| Ports | 2000-2002 free | ok |
| Environments | `scdf` (analysis) and `scdf-ufld` (frozen by hash in L1) must not change; detectors need a new env | new `scdf-carla`, `scdf-det` |

## 2. Reuse of existing code

| Component | Reusable | Required change for M1 |
|---|---|---|
| `carla/collect_data.py` (frozen-pose replay) | sync mode, `FIXED_DELTA` 0.05 s, 1280x720 FOV 90 RGB, camera (1.5, 0, 1.7) m, settle tick + capture tick per pose, route build from STOP trigger waypoint, -80..+10 m at 0.5 m, fog via `ClearNoon` + `fog_density` (`fog_distance` 0, `fog_falloff` 0.2), pose validation | hard-wired `TARGET_STOP_HINT`, `stop3_route.csv`, implicit map: parameterise town / sign actor / route; one lateral configuration per encounter; save ALL STOP signs' GT (not only the target) with visibility; save lane boundaries + marking types + lane width at all grid rows (removes the M0/L1 marking blocker); log CARLA build, weather and camera attributes per recording |
| `carla/collect_data_manualexp.py` | manual exposure (ISO 100, shutter 200, gamma 2.2) | optional exposure arm only |
| GT sign box (`get_level_bbs(TrafficSigns)` matched to the STOP actor) | yes | add instance-segmentation camera (0.9.16) for visible-pixel count / occlusion and to define sign-free frames robustly |
| Lane GT (route centreline projection; validated numpy port in `continuation/lane_eval/geometry.py`) | yes | write boundary GT at grid rows during collection |
| UFLD-v2 (`continuation/lane_eval/run_ufld_l1.py`, env `scdf-ufld`) | yes, validated | none (new input paths only) |
| YOLO26s (`sign/yolo_stop.py`, `yolo26s.pt` present, SHA ok) / RF-DETR-L (`sign/rfdetr_stop.py`) | detector logic, floors (0.001), NMS 0.7, imgsz 1280 / 704 | run on EVERY frame (current runners keep only `sign_in_view == 1`, which is why deep false alarms off the approach were unobservable); new env `scdf-det` (ultralytics, rfdetr); cross-environment check on saved dev-route boxes, as for UFLD |
| STOP evaluation (`continuation/stop_eval`), monitoring (`continuation/monitoring/m0.py`) | yes | encounter-level splits, all-sign GT, sign-free frames, cluster bootstrap |

## 3. M1 design

**Scene unit.** An *encounter* = (town, STOP sign actor, approach route). Encounters are the unit of independence,
splitting and uncertainty. Lateral-phase trials are dropped (they were not independent); one centred configuration per
encounter (an optional second phase only as a within-encounter replicate).

**Scenes.** Base-package towns only for the MVP (Town01, Town02, Town03, Town04, Town05, Town10HD); AdditionalMaps
(14.8 GB) only if F3 finds too few eligible signs. Eligibility of an encounter: straight non-junction approach of >= 80 m
ending at the sign, sign visible (instance pixels) from >= 45 m, marked lanes on both sides along the approach, no
second STOP sign of the same approach in view (or labelled if present).

**Splits (scene-level, frozen before rendering).**
* Development: the original Town10HD `stop3` route; never used for calibration or evaluation (bridge / regression only).
* Calibration: 4 encounters (distinct signs; at least 2 towns): STOP operating points (FP budget 0.05 boxes/frame),
  monitor normalisation and alert thresholds (clear frames only).
* Evaluation: >= 16 encounters on signs not used in calibration, >= 3 towns, >= 2 encounters per town; secondary
  leave-one-town-out analysis. No sign, route segment or pose appears in two splits.
* The v2 thresholds calibrated on the dev pilot are evaluated as a second, pre-registered operating point.

**Fog and distance coverage.** Every encounter rendered at all 7 fog levels with identical poses (matched fog); poses
-80..+10 m at 0.5 m give the same distance bands (10-15, 15-25, 25-40, 40-55 m) in every encounter.

**Sign-free frames.** (a) Frames of each encounter with no STOP sign visible (pre-entry / post-pass portions);
(b) 4 sign-free routes (calibration 1, evaluation 3), 181 poses x 7 fogs, no STOP sign in view (verified by instance
segmentation). Deep and classical detectors run on all frames, so false alarms per frame and per km are measurable.

**Labels** (M0 definitions, with fixes): lane_fail_d at the L1 grid rows (boundary + marking GT now recorded);
stop_miss within distance bands; stop_spur = accepted box with IoU < 0.1 to ANY STOP sign GT; stop_fa_signfree on
sign-free frames.

**Monitors** (pre-registered, from M0): independent image-only (pooled-clear spectrum distance, contrast, dark channel,
brightness deviation); output-consistency (unsupported-box score, lane width instability); decision-coupled
(confidence, existence probability) reported separately; oracles (fog, distance) and random baselines; no learned model.

**Metrics and uncertainty.** AUPRC with prevalence, AUROC, risk-coverage (AURC, excess AURC, selective risk at
80/90/95 %), realised alert/false-alert rates per fog under calibration-encounter clear thresholds (alpha 1/5/10 %).
Primary strata fog x distance band; pooled secondary. Uncertainty: encounter-level cluster bootstrap (2,000 resamples
of evaluation encounters) for every metric and for monitor-minus-oracle AUPRC differences; per-encounter and per-town
breakdown; strata with < 30 failures or < 30 non-failures reported as unsupported.

**Pre-registered tests of M0 conclusions** (evaluation encounters only): H1 fog failures are output absences
(silent misses, missing lane boundaries); H2 no independent monitor beats the distance oracle inside fog x distance
strata (difference CI); H3 clear-calibrated alert budgets inflate under fog; H4 confidence flags misses but not
spurious false alarms; H5 spatial consistency flags spurious false alarms (now also on sign-free frames); H6 lane
failures concentrate at far rows and high fog; H7 YOLO vs RF-DETR ranking at a common FP budget (STOP v2).

## 4. Feasibility gates (before any acquisition)

| Gate | Test | Pass |
|---|---|---|
| F0 launch | user-level install; `CarlaUE4.sh -RenderOffScreen` on NVIDIA ICD; client connects; sync 1280x720 RGB + instance seg | renders; GPU (not llvmpipe) in use; no missing system libs |
| F1 determinism | render 20 poses twice in fresh server sessions | pixel-identical, or bounded difference with identical detector decisions (documented) |
| F2 bridge | re-render dev route (Clear, Fog30; trial 1 poses) on H200 | GT identical to saved; image similarity and UFLD / YOLO outputs compared with saved data; shift documented |
| F3 inventory | enumerate STOP signs and eligible approaches per base town via the map API | >= 20 eligible distinct signs across >= 3 towns (else AdditionalMaps, needs approval) |
| F4 support | pilot 1 encounter per town at Clear / Fog30 / Fog90 | projected >= 30 / 30 support in the primary strata with the planned N; adjust N before freezing |
| F5 detectors | `scdf-det` env; rerun saved dev-route frames | revised cross-environment criteria as for UFLD (flags >= 99 %, P99 box IoU / confidence diffs bounded, outliers explained) |
| F6 budget | measured render rate and disk | total <= 100 GB, render <= 8 h |

Stop rule: F0 failure means no-go on this server (needs a machine with a graphics GPU and/or admin rights).

## 5. Volume, compute, dependencies (MVP)

* Frames: 20 encounters x 181 poses x 7 fogs = 25,340, plus sign-free routes 4 x 181 x 7 = 5,068, about 30,400 frames.
* Storage: PNG ~1.45 MB each, about 44 GB; instance-seg / depth optional (+30-60 GB if kept as PNG; keep only derived
  per-frame tables); CARLA 8.3 GB archive + ~20 GB extracted (estimate); total about 75 GB (1.7 TB free).
* Render time: 2 ticks per pose, about 61k ticks; at 5-10 ticks/s about 1.7-3.4 h (measured in F0/F6).
* Inference: UFLD about 21 min (3,045 frames took 129 s); YOLO26s and RF-DETR-L minutes each on one H200.
* Dependencies (need approval): CARLA 0.9.16 Linux package (8.3 GB download); `scdf-carla` env (Python 3.12 + `carla`
  0.9.16 wheel); `scdf-det` env (ultralytics 8.4.x, rfdetr 1.12.x, RF-DETR-L weights); no system packages possible.
* Minimum viable M1: F0-F3 gates, then 4 calibration + 12 evaluation encounters across >= 3 towns at all 7 fogs, plus
  2 sign-free routes (~22,000 frames, ~32 GB). Expand to 16 evaluation encounters if F4 projects insufficient support.

## 6. Which M0 conclusions M1 can and cannot test

* Testable independently: H1-H7 above, with scene-level held-out evaluation and encounter-level uncertainty; deep
  false alarms on sign-free frames (unobservable in M0); whether lane failures and spurious false alarms are
  route-specific.
* Still unsupported after M1: real-world transfer (simulation only, one renderer); rain, low light and other weather;
  temporal dynamics and motion (frozen poses); other cameras, resolutions and exposure pipelines (unless an exposure arm
  is added); causal attribution of the Fog30 brightness effect; any learned monitor (not trained); other lane detectors
  (CLRNet, CondLaneNet).
* Caveat: M1 renders on a different GPU/driver than the original data; F2 quantifies this shift, and comparisons with
  M0 numbers must account for it.
