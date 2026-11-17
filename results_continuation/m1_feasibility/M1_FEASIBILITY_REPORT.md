# M1 feasibility (gates F0-F3): report

Outcome: **F0 PASS, F1 CONDITIONAL, F2 PASS for geometry/GT with a documented rendering shift, F3 FAIL (blocker).**
Per the approved stop rule, nothing beyond F3 was run (no F4-F6, no M1 acquisition, no AdditionalMaps).

## Installation and records

| Item | Value |
|---|---|
| CARLA server | 0.9.16 Linux package, user-level at `~/Do_with_collected_data/third_party/carla_0.9.16/CARLA` (19 GB extracted; 27 GB with archive) |
| Archive | `CARLA_0.9.16.tar.gz` 8,346,095,504 B (= HTTP Content-Length), SHA-256 09e3ebb28df17962f0c997e66f4b914ad5ea6f1d6a6dbbf13c9f87eb38346d57 |
| Missing shared libraries | none (ldd on `CarlaUE4-Linux-Shipping` and the Python client) |
| `scdf-carla` env | Python 3.12, `carla` 0.9.16 (client = server version), numpy 2.1.3, pandas 2.2.3, OpenCV headless |
| `scdf-det` env | Python 3.12, torch 2.11.0+cu128, torchvision 0.26.0, ultralytics 8.4.215, rfdetr 1.12.1, numpy 2.1.3 |
| Untouched | `scdf`, `scdf-ufld` (used read-only for UFLD), base, other users' envs; no frozen result modified |
| Launch | `VK_ICD_FILENAMES=nvidia_icd.json CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port=2000 -graphicsadapter=0` |

## F0 launch: PASS

Server listening after 4 s; Town10HD_Opt loads in 2.0 s; synchronous 0.05 s. Rendering on the NVIDIA GPU, not llvmpipe:
`nvidia-smi pmon` shows `CarlaUE4-Linux-Shipping` as a C+G process on GPU 0 (SM 76 %, peak 100 %, 6.2 GB); GPU 1
only holds an idle graphics context. (The packaged build writes no Unreal log file.) Speed: 4.37 poses/s with RGB +
semantic segmentation (8.7 ticks/s, settle + capture tick per pose); RGB-only 20 poses in 7.6 s (2.6 poses/s incl. PNG
writes). Available maps: Town01-05, Town10HD (+ `_Opt`).

## F1 determinism: CONDITIONAL

20 development poses (clear trial 1, samples 51-127 step 4) rendered in two fresh server sessions:
poses, camera transforms and sign GT bit-identical (0 difference); **images not identical in any frame** (up to 72.5 %
of pixels differ, max |diff| 235, PSNR >= 26.9 dB, SSIM >= 0.84). Decisions unchanged: UFLD success flags 40/40 and
YOLO correct / spurious flags 20/20 identical; continuous outputs vary (lane x up to 1.79 px, YOLO confidence on the
sign up to 0.105, raw-box count up to 3). Rendering is not pixel-reproducible across sessions; cause not yet isolated
(candidates: auto-exposure history with a single settle tick, animated vegetation/clouds, temporal anti-aliasing).
Consequence for M1: render noise must be quantified (repeat renders) and threshold-adjacent decisions treated as noisy.

## F2 bridge to the original development data: PASS (geometry/GT) with a documented rendering shift

Same 20 poses at Clear and Fog30 (trial 1), compared with the saved originals (same STOP actor id 3 as the original log):
vehicle pose error <= 1.9e-6 m, camera position <= 6.4e-6 m, camera yaw <= 5e-10 deg, target-sign GT box <= 1.4e-4 px,
lane-centre GT recomputed from the rendered camera <= 6.8e-4 px. Images differ from the originals more than between
sessions: Clear PSNR median 25.3 dB (min 21.1), SSIM median 0.75 (min 0.62); Fog30 PSNR median 31.7 dB, SSIM 0.88.
Detectors: YOLO decisions unchanged (Clear and Fog30), confidence on the sign shifts up to 0.10 (Clear) / 0.20 (Fog30);
UFLD Clear identical decisions (max 3.4 px), Fog30 2 success flips at 25 m (17 -> 19 of 20 available). Detector
environments are not the cause: YOLO in `scdf-det` on the ORIGINAL images reproduces the saved run within 0.0006
confidence, and UFLD on the originals equals L1 exactly. The shift is a rendering (GPU/driver/session) effect.
Deviations from the original acquisition: different GPU/driver (H200, 595.91.07; original machine unrecorded), quality
level left at default, single centred trial only, server session start state not controlled.

## F3 scene inventory: FAIL (blocker)

| Town | STOP actors | with a physical sign (sign box <= 10 m of trigger and > 200 sign pixels at 15 m) |
|---|---|---|
| Town01, Town02 | 0 | 0 |
| Town03 | 20 | 0 (painted STOP road markings only; verified visually) |
| Town04 | 8 | 0 (painted markings only; verified visually) |
| Town05 | 33 | 8 (7 around one intersection; 1 elsewhere) |
| Town10HD | 3 | 3 (the development intersection, incl. the original stop3 sign) |

Total: **11 physical STOP-sign encounters in 2 towns at 4 distinct intersections** (one is the development intersection);
none has a straight, junction-free last 60 m (8 have 40 m). Required: >= 20 suitable signs across >= 3 towns.
No STOP-sign prop exists in the 214 spawnable blueprints (only generic `streetsign` props), so signs cannot be placed
without importing assets (requires the Unreal editor build). Sign-free route candidates (straight, marked, >= 90 m, no
STOP in view) are plentiful: Town04 174, Town05 52, Town03 12, Town10HD 4.

## Feasible alternatives (each needs approval)

1. **Split M1: run M1-lane now, defer M1-STOP.** Lane encounters are not limited by STOP signs; base towns provide
   many independent straight, marked approaches (Town03/04/05/10HD), so lane monitoring hypotheses (H1 lane part, H2,
   H3, H6) can be tested with scene-level splits.
2. **AdditionalMaps (14.8 GB)**: inventory Town06/Town07 (and any other bundled towns) for physical STOP signs; rerun F3
   only. Availability of signs there is unknown until inspected.
3. **Reduced STOP scope on base towns**: 4 independent intersections (leave-one-intersection-out), explicitly
   underpowered and not a three-town validation; reported as a pilot, not as independent validation.
4. **Custom STOP-sign assets** in a CARLA source/editor build (requires an Unreal Engine build; not feasible without
   admin rights and substantial effort on this server).
5. **External real-image STOP data** for the STOP part (outside CARLA; changes the fog-control design).

## Disk and resources used
CARLA 27 GB (archive 8.3 GB can be deleted after review), M1 feasibility outputs 95 MB, two new conda envs.
GPUs idle again after each session; all servers stopped.

## Files
`results_continuation/m1_feasibility/`: `f0/` (client json, GPU samples, sample image), `f1_session_a_clear/`,
`f1_session_b_clear/`, `f2_session_a_fog30/` (renders + frames_rendered.csv + render_meta.json), `f1/` (pixel
reproducibility), `f2/` (geometry/GT, image vs original, detect_ufld.csv, detect_yolo.csv, abs-diff image), `f3/`
(stop_signs_inventory.csv, signfree_candidates.csv, sign_diagnostics/, physical_stop_sign_encounters.csv,
blueprint_sign_props.json), server logs. Code: `continuation/m1/{render,compare,detect}.py`.
