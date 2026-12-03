# Excluded files and retrieval instructions

Everything below exists on the server `~/Do_with_collected_data/scdf` (branch `continuation/phase2`, working tree) and is intentionally **not** in this repository. Nothing was deleted or modified on the server. Paths are relative to the repository / server root.

**Retrieval:** `scp -r user1@<server>:~/Do_with_collected_data/scdf/<path> <path>` (server access required; ask the repository owner), then verify with `sha256sum`. All render hashes are anchored in the committed manifests named in the last column of section 1.

## 1. Raw renders (PNG) — never committed

| Directory | PNG files | Bytes | Integrity anchor |
|---|---|---|---|
| `results_continuation/lane_baselines/` | 2 | 5,314,520 (0.01 GB) | per-directory logs / manifests |
| `results_continuation/m1_feasibility/` | 77 | 98,408,699 (0.10 GB) | per-directory logs / manifests |
| `results_continuation/m1_inventory/` | 30 | 35,603,347 (0.04 GB) | per-directory logs / manifests |
| `results_continuation/m1_lane/` | 13,500 | 12,087,504,043 (12.09 GB) | failed-gate run; `m1_lane/STATUS.json`, validation logs |
| `results_continuation/m1_lane_pilot/` | 2,000 | 1,805,908,496 (1.81 GB) | per-directory logs / manifests |
| `results_continuation/m1_lane_smoke/` | 72 | 67,771,359 (0.07 GB) | per-directory logs / manifests |
| `results_continuation/m1_lane_smoke_attempt1/` | 72 | 67,829,475 (0.07 GB) | per-directory logs / manifests |
| `results_continuation/m1_lane_smoke_supporttest/` | 72 | 67,771,359 (0.07 GB) | per-directory logs / manifests |
| `results_continuation/m1_stability/` | 616 | 785,581,196 (0.79 GB) | per-directory logs / manifests |
| `results_continuation/m1v2/` | 2,540 | 2,351,940,455 (2.35 GB) | per-directory logs / manifests |
| `results_continuation/m1v2_1a_lane/` | 12,606 | 11,545,802,364 (11.55 GB) | `m1v2_1a_lane/frozen/`, `independent_monitoring/protocol/png_sha256.json` (10,290 PNG, IMON-1 inputs) |
| `results_continuation/m1v2_1a_lane_audit/` | 6 | 4,677,073 (0.00 GB) | per-directory logs / manifests |
| `results_continuation/m1v2_1a_lane_reload_diag/` | 1,000 | 935,272,803 (0.94 GB) | per-directory logs / manifests |
| `results_continuation/m1v2_1_lane/` | 12,600 | 11,559,844,488 (11.56 GB) | superseded acquisition (L-G3 gate failed); see `m1v2_1_lane/analysis/` |
| `results_continuation/m1v2_1_stop_acq/` | 5,282 | 4,895,904,597 (4.90 GB) | `m1v2_1_stop_acq/frozen/`, `independent_monitoring/protocol/png_sha256.json` |
| `results_continuation/m1v2_1_stop_screen/` | 1,700 | 1,467,108,206 (1.47 GB) | per-directory logs / manifests |
| `results_continuation/m1v2_design/` | 69 | 75,116,310 (0.08 GB) | per-directory logs / manifests |
| `results_continuation/m1v2_r1/` | 800 | 698,346,929 (0.70 GB) | per-directory logs / manifests |
| `results_continuation/m1v2_r2/` | 6,182 | 5,167,767,176 (5.17 GB) | `m1v2_r2/protocols/frozen_sha256.json` |
| `results_continuation/stop_gt_check/` | 3 | 5,002,589 (0.01 GB) | per-directory logs / manifests |
| `results_continuation/stop_monitoring/` | 1 | 246,819 (0.00 GB) | per-directory logs / manifests |
| **Total** | **59,230** | **53,728,722,303 (53.7 GB)** | |

Per-file PNG hashes were not recomputed for this release (about 54 GB); the existing manifests above are the integrity record. Small figure PNGs under `*/figures/` **are** included where they belong to official results.

## 2. Binary arrays (`.npy`/`.npz`) — not committed

| Path | Bytes | SHA-256 |
|---|---|---|
| `results_continuation/lane_baselines/diagnostics/nms_inputs_clrnet.npz` | 1,191,665 | `b1e331a189dba9da1250f1a6feb81d3d67f6e239eed0dec47a9ee666ca5ed835` |
| `results_continuation/lane_baselines/diagnostics/nms_inputs_laneatt.npz` | 1,657,495 | `5217760fae1d458d7cc643f9509d09deeac0d98c191197b25a43b87fa11e365a` |
| `results_continuation/independent_monitoring/pilot_pass2/image_profiles.npy` | 3,225,728 | `355dd99faa26ee9a2450bc0edd5212c91ee84305809fe9b9bceafe035639a90e` |
| `results_continuation/independent_monitoring/scores_pass2/image_profiles.npy` | 29,635,328 | `b6265c7a72a3e38a34805eb13dd9777e8402d8c95f8b5bee0b27455108319446` |
| `results_continuation/independent_monitoring/pilot/image_profiles.npy` | 3,225,728 | `355dd99faa26ee9a2450bc0edd5212c91ee84305809fe9b9bceafe035639a90e` |
| `results_continuation/independent_monitoring/scores/image_profiles.npy` | 29,635,328 | `b6265c7a72a3e38a34805eb13dd9777e8402d8c95f8b5bee0b27455108319446` |
| `results_continuation/m1_lane_smoke_attempt1/validation/image_profiles.npy` | 207,488 | `a0a409c37789cbf321ef03ea0a07642892db2735e24651e3a0e25899db8aa28b` |
| `results_continuation/m1_lane_posthoc/audit/diffmap_C1_Town03_fog60.npy` | 23,040,128 | `8fa3740043d2d0bd22222836ab9802cdede6c135d98af1b89091f73a872253eb` |
| `results_continuation/m1_lane_posthoc/audit/diffmap_E12_Town07_fog00.npy` | 23,040,128 | `5183eaa90dd985b0eca6874e0193a6d9f407b216527730f1c8a4adbe6cc9d288` |
| `results_continuation/m1_lane_posthoc/audit/diffmap_E08_Town06_fog60.npy` | 23,040,128 | `41d4beef3c7c6c329ac08f9cd872a175963814ec2bed469e8c2ef1dd09512a33` |
| `results_continuation/m1_lane_posthoc/audit/diffmap_E12_Town07_fog60.npy` | 23,040,128 | `62abd8d47cbf78e76514fed519dd0e45b2e99c18cc32647ed8688001ea7ba064` |
| `results_continuation/m1_lane/validation/image_profiles.npy` | 38,880,128 | `da1238f2312fc539d9000c9a54ac746731a5cef315a67a7d8dfee2929f18caf9` |
| `results_continuation/stop_monitoring/features_rfdetr/features.npy` | 6,236,288 | `bad102cb2b507ff6220574f0f0447f31f8bd3e05250c500f2028d07c299c89dc` |
| `results_continuation/stop_monitoring/smoke_yolo/features.npy` | 16,512 | `e53a0215a249586f8b5e033815574ff57f227818bf2282b5b97594532e3fc5ce` |
| `results_continuation/stop_monitoring/smoke_rfdetr/features.npy` | 8,320 | `2297e86a26daa876d44870480b6f6bb3d3dd644c0162577842e04489212737ba` |
| `results_continuation/stop_monitoring/features_rfdetr_INVALID_posenc_hook/features.npy` | 6,236,288 | `54ed0d3e4a7e0a93d690277681fff035412e20b256f269746a6a4b02c4b1aee6` |
| `results_continuation/stop_monitoring/features_yolo/features.npy` | 12,472,448 | `e07e2b1b351dcbc4e56d8713681270437582b44e6045f0792564f0227f7ffb8d` |
| `results_continuation/monitoring/m0_ext/ufld_cpu/backbone_gap_features.npy` | 12,472,448 | `5d4e3b6de2bf8069c59a9ec6b73da38824845ab550c0d9e7cdf4b4d1ba6226bc` |
| `results_continuation/m1_lane_smoke/validation/image_profiles.npy` | 207,488 | `7d6b3c66b364a0b02e20f4e5a53d095b6aac037c90730acebb69cdb3aabdc56e` |
| `results_continuation/m1_lane_smoke_supporttest/validation/image_profiles.npy` | 207,488 | `7d6b3c66b364a0b02e20f4e5a53d095b6aac037c90730acebb69cdb3aabdc56e` |

## 3. Large CSV / CSV.GZ files excluded as duplicates, pilots or superseded runs

| Path | MB | SHA-256 | Reason |
|---|---|---|---|
| `results_continuation/lane_eval/l1/inference/pass_2/anchors_all_lanes.csv.gz` | 24.9 | `aee63feacea22bdb9448f822e514f733b59176b9599ed6a9f1cff3dd6d8852d6` | second inference pass; pass_1 kept (pass equality is documented in lane_eval/l1/REPORT.md) |
| `results_continuation/lane_baselines/clrnet/eval_full_pass2/per_frame_cells.csv.gz` | 21.0 | `c55467b30bc059cd793d57b54e22e951bc90d5d02552f2ea7f410e9c5a2bc51c` | byte-identical to eval_full_pass1 |
| `results_continuation/lane_baselines/laneatt/eval_full_pass2/per_frame_cells.csv.gz` | 21.0 | `c2096b9f26bfd56c613d594a65c781e2d65a394f03368f6c4eb6a5f3d1c553ae` | byte-identical to eval_full_pass1 |
| `results_continuation/lane_baselines/clrnet/eval_pilot/per_frame_cells.csv.gz` | 6.6 | `7453be6c5ddb955cf5ae67a18c481cef7ff68ba1c250fd9c4d202c98ff82609b` | pilot-stage evaluation, superseded by eval_full |
| `results_continuation/lane_baselines/laneatt/eval_pilot/per_frame_cells.csv.gz` | 6.6 | `80b622f441fdfc9f2bc227c4d5eb717d6c8f5f33cbc5e5b7fa355fa78d772c8b` | pilot-stage evaluation, superseded by eval_full |
| `results_continuation/m1v2_1_stop_acq/inference/stop_rfdetr_pass2.csv` | 11.9 | `b32b8a9aa522c402c17773708033aa9993e831a5f64307a48ccc3d4d6b76f4b7` | byte-identical to stop_rfdetr_pass1.csv |
| `results_continuation/m1v2_1a_lane_eval/inference/lane_clrnet_pass2.csv` | 5.7 | `a3c8828645a879df221b67e8b89126938476a86c91ff85417f95b8a6982e7cc7` | byte-identical to lane_clrnet_pass1.csv |
| `results_continuation/m1v2_1a_lane_eval/inference/lane_laneatt_pass2.csv` | 5.0 | `3b72a68d0a9091210daf3ac66e012a25b992c5198e5f973a8de6f09e1217489e` | byte-identical to lane_laneatt_pass1.csv |
| `results_continuation/stop_monitoring/eval_run_4/alerts.csv` | 7.2 | `9e06dc616d5676324f4c2c240a9db9abc396ea73107e740963a44d1c4af70517` | byte-identical to eval_run_3/alerts.csv |
| `results_continuation/stop_monitoring/eval_run_1_SUPERSEDED/alerts.csv` | 7.1 | `3ec6e3ceca6f7ab82730fd0f078a039f27c4c044c47a9829c20cb4693fc2f5c5` | superseded run (identical to run_2_SUPERSEDED) |
| `results_continuation/stop_monitoring/eval_run_2_SUPERSEDED/alerts.csv` | 7.1 | `3ec6e3ceca6f7ab82730fd0f078a039f27c4c044c47a9829c20cb4693fc2f5c5` | superseded run |

Large files that **are** included because they are inputs to official analyses: `lane_eval/l1/inference/pass_1/anchors_all_lanes.csv.gz`, `lane_eval/l1_feasibility/eligibility_dense_rows.csv`, `lane_baselines/{clrnet,laneatt}/eval_full_pass1/per_frame_cells.csv.gz`, `m1v2_1_stop_acq/inference/stop_rfdetr_pass1.csv`, `m1v2_1a_lane_eval/{analysis/lane_labels_v21a.csv.gz,inference/lane_*_pass1.csv}`, `lane_eval/l1/analysis/per_frame_cells.csv.gz`, `lane_eval/v1/metrics/per_frame_primary.csv`, `stop_monitoring/eval_run_3/alerts.csv`. Their hashes are in `docs/VERIFICATION.md`.

## 4. Smoke tests, invalid runs and intermediates (not committed)

| Path | Bytes | Why excluded |
|---|---|---|
| `results_continuation/m1_lane_smoke/` | 68,973,143 | smoke test |
| `results_continuation/m1_lane_smoke_attempt1/` | 69,031,429 | smoke test (attempt 1) |
| `results_continuation/m1_lane_smoke_supporttest/` | 69,708,225 | smoke test (support test) |
| `results_continuation/m1_inventory_logs/` | 888 | inventory logs only |
| `results_continuation/stop_monitoring/smoke_rfdetr/` | 10,715 | smoke test |
| `results_continuation/stop_monitoring/smoke_yolo/` | 17,983 | smoke test |
| `results_continuation/stop_monitoring/features_rfdetr_INVALID_posenc_hook/` | 9,528,528 | INVALID run (positional-encoding hook), superseded by features_rfdetr |
| `results_continuation/lane_eval/l1_smoke_r2/` (3 of 5 files; the 2 already committed in the preserved server history remain) | 1,618,961 | smoke test of L1 revalidation |

Also excluded everywhere: `*/renders/`, `*/state/` (orchestrator state), `*/sandbox/`, `__pycache__/`, `.gpu_locks/`, `*.pyc`, model checkpoints (`*.pt`, `*.pth`, `*.ckpt`), environments, and the server's uncommitted working-tree modifications (3,768 files, line-ending and LFS-frame changes only).

## 5. Server storage reconciliation

| Quantity | Value | Explanation |
|---|---|---|
| Server working tree | about 61 GB | dominated by 59,308 render PNGs (53.7 GB) |
| Server `.git` | 4.8 GB | 4.7 GB is `.git/lfs` (cached LFS objects of dataset frames); Git objects are 79 MB |
| Local `.git` before sync | 665 MB | 585 MB LFS cache + 78 MB Git objects (pack 77 MB) — Git-object size matches the server (76.6 vs 77.4 MiB pack) |
| Release added by this branch | see `docs/VERIFICATION.md` | CSV/JSON/MD/PDF/code only; LFS only for figure images and the Overleaf zip |

## 6. Withheld for privacy (frozen evidence, unmodified on the server)

| Path | Bytes | SHA-256 | Reason |
|---|---|---|---|
| `results_continuation/m1v2_r2/R2_REPORT.md` | 9183 | `2f83f31ad8cfbc1541b74455e43911cf6fa7a409955f98f0899d3cd4f30e6c9d` | contains the server SSH address and username; frozen design report, not modified |
| `results_continuation/m1v2_1_stop_screen/logs/tmux_pane.log` | 862 | `9bfa50e6787766d388321b177c6dddd7989ad5088ffa6567227cb2c68defd4bc` | terminal capture with the server user@hostname prompt; frozen log, not modified |
| `results_continuation/m1v2_1a_lane_reload_diag/logs/tmux_pane.log` | 882 | `2461180c5ea1d377b1c08060e12cfe25cab39587e6c75495f615b2d2baa4a81d` | terminal capture with the server user@hostname prompt; frozen log, not modified |

Retrieve from the server copy (same paths) and verify the hash. Other frozen files still contain the internal hostname `supermicro-528g-h27h14` (`m1_lane/STATUS.json`, `m1_lane_posthoc/M1_LANE_POSTHOC_REPORT.md`); it is not an address or credential and was kept so failed-gate evidence stays byte-exact.
