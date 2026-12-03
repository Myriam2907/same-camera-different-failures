# M1 v2.1 execution notes

Written 2026-11-19, before any v2.1 render. These are implementation choices where the frozen protocols are silent. No frozen file, threshold or rule was changed.

- **Frozen protocols:** `results_continuation/m1v2_r2/protocols/M1V2_1_{LANE,STOP}_PROTOCOL.json`, sha256 in `frozen_sha256.json`.
- **Code:** `continuation/m1v2_1/`. It imports the frozen r2 code unchanged, and each preflight re-checks its sha256.

## Lane (`results_continuation/m1v2_1_lane`, tmux `scdf-m1v2-lane-full`)

- **E-L1, session balance.** The protocol gives session A all 7 fogs and session B fogs 0 and 60, which is 196 vs 56 batches. To balance the two GPUs:
  - Server A1 (GPU 0) renders session A at fogs 0 and 60 for all 28 routes, plus the other fogs for route half 1.
  - Server B (GPU 1) renders session B at fogs 0 and 60.
  - A fresh server A2 (GPU 1) then renders session A's other fogs for route half 2.
  - Every A-vs-B pair at fogs 0 and 60 therefore comes from different servers on different GPUs.
  - Every batch has its own P1 warm-up.
  - `DONE` records which server and GPU rendered each batch.
  - The route halves are fixed in `frozen/route_manifest.csv`.
- **E-L2, scope.** This run is acquisition only: 252 batches = 28 routes × (7 + 2) fogs, × 50 poses = 12,600 renders. After the renders it computes:
  - L-G2 completeness: 50 frames per batch, and camera pose within 1 cm of the frozen pose;
  - the pixel part of L-G3.

  The label-flip part of L-G3, and L-G4 and L-G5, need model inference, which is not part of this approved run.
- **E-L3, analysis roles.** Preserved separately in `frozen/route_manifest.csv`:
  - 22 confirmatory routes (≥ 10 in-band far cells, |heading| ≤ 10°);
  - 4 descriptive routes (I007, I057, I089, I098);
  - 2 calibration routes.
- **E-L4, retries.** A failed batch gets one retry after a server restart. If the second attempt fails, the worker stops (the L-G2 stop rule), and resuming continues from the last DONE.

## STOP screen (`results_continuation/m1v2_1_stop_screen`, tmux `scdf-m1v2-stop-screen`)

- **E-S1, expansion order.** The frozen text says "frozen seeded order of plan_r2.py, continuing after the r2 sample" but does not say how to interleave towns. Town15 is exhausted (3/3 used in r2). I fixed this rule before any expansion render:
  - Town12 and Town13 candidates each keep their own seeded greedy order (≥ 150 m apart);
  - they alternate, starting with Town12;
  - result: `frozen/expansion_order.csv`, 386 candidates.

  The preflight checks that re-running the seeded selection reproduces the r2 large-map sample exactly. It does.
- **E-S2, rounds.**
  - Round 0 is the fog-60 re-check of the 9 r2 large-map encounters: r2 GT, fresh sessions A and B.
  - Each expansion round screens the next min(cap left, ceil(need / 0.6)) candidates; 0.6 is the frozen r2 pass rate.
  - The stopping rule walks the frozen order and stops at 16 counting encounters or 40 expansion attempts.
  - Candidates rendered in the last round beyond the stopping point are marked BEYOND_STOP and never counted.
  - Round size changes only cost, never which encounters count.
- **E-S3, screen poses and gates.**
  - Screening uses the r2 G1 rule (20 evenly spaced eligible poses at 8–60 m), fogs 0 and 60, with segmentation at fog 0 in both sessions.
  - The gate code and thresholds are the frozen r2 ones, imported unchanged.
  - The 30 acquisition poses belong to the detector stage, which is not run.
- **E-S4, re-check rule.** A fog-60 failure on SG1r removes the encounter; failing only SG1g demotes PRIMARY to ROI_ONLY (the protocol's D-4 rule).
- **E-S5, online errors.**
  - Each failed GT or render step is retried once after a server restart.
  - If it still fails, the unit is EXCLUDED_ONLINE_ERROR and counts as an attempt (as in r2).
  - LM_Town13_j5282, which errored in r2, is not retried.
- **E-S6, encounter list.** `frozen/encounter_list.json` and its sha256 are written once, when the stopping rule fires. No detector is run in this stage.

## Both runs

- **E-G1, GPU safety.**
  - Each CARLA server first takes an exclusive project lock for its GPU (`~/Do_with_collected_data/scdf/.gpu_locks/gpu{0,1}.lock`), so our own jobs never share a GPU.
  - It then waits until the GPU is idle for 3 checks 20 s apart (utilization < 10 %, > 20 GB free), rechecking every 120 s.
  - CARLA is not started while waiting.
  - Other users' processes are never touched.
  - Lane and STOP share the two GPUs, and whichever acquires a GPU first uses it.
- **E-G2, ports.** Ports 2270/2280/2290 (Lane) and 2370/2380/2390 (STOP) are distinct from earlier runs.
- **E-G3, resume and overwrites.** Resuming is by re-running the orchestrator script. It is single-instance (flock), DONE markers skip finished work, and leftover `.partial` directories are renamed `.stale<ts>`, never deleted. Nothing outside the two new output directories is written.

- **E-G4 (2026-11-19T23:18:17Z), nvidia-smi robustness.** `v21_common.gpu_state` now retries failed or unparsable `nvidia-smi` queries (5 tries, 10 s apart). A persistent failure counts as "busy", so the worker never crashes on it. The three idle checks are now 60 s apart instead of 20 s: the same "idle for 3 checks" rule, stricter against short dips. Deployed by restarting only the STOP screen, which was waiting (0 batches, no CARLA, no locks held). The Lane workers already held their locks and were rendering, so they were left untouched; they make no further `nvidia-smi` calls. The old file is kept as `m1v2_1_stop_screen/state/v21_common.before_nvsmi_fix.py`.
