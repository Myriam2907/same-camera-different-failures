# L1 UFLD multi-distance re-inference: feasibility (no downloads, no installs, no inference)

Inputs: frozen lane_eval v1 eligibility rules (E1-E4) applied to every image row 400-512
(`python -m continuation.lane_eval.grid_feasibility --out l1_feasibility`, geometry only).

* UFLD-v2 repo: github.com/cfzd/Ultra-Fast-Lane-Detection-v2 @ c903880678454dfd9b55a63022368db05c00bc6d
* Weights: CULane ResNet18 `culane_res18.pth`, Google Drive id 1oEjJraFr-3lxhX_OXduAGFWalWa6Xh3W,
  825,264,756 bytes (1-byte range request); original checkpoint hash was never recorded.
* Import chain: utils.common -> data.dali_data (nvidia-dali + my_interp CUDA extension, training only)
  and utils.dist_utils -> tensorboard. Plan: stub data.dali_data in the L1 runner (no DALI/my_interp).
* torchvision resnet(pretrained=True) downloads ImageNet weights (~45 MB) that the checkpoint overwrites;
  original loads with strict=False -> L1 must assert zero missing/unexpected keys.
* PyTorch for H200 (sm_90, driver 595 / CUDA 13.2): torch 2.11.0+cu128 + torchvision 0.26.0+cu128 (cp312).
* Images: grid frames sample 51-137 x 35 recordings = 3,045 PNGs; 174 already real; 2,871 to pull = 4.26 GB
  (x2 with .git/lfs objects). Smoke test needs none (clear_trial_1 and fog30_trial_1 are real).
* UFLD row anchors: 72 rows, y = 302.4 + 5.882 k. Range step between anchors: 0.35 m at 9 m, 0.8 m at 15 m,
  1.9 m at 21 m, 2.9 m at 25 m -> beyond ~16 m a 1 m grid is interpolated between anchors.

Proposed grid (fixed rows, median camera range; eligible frames per trial, min over trials):
see proposed_grid.csv (9-25 m, 1 m steps, 55-87 frames/trial, all >= 50); frames eligible at every grid
row = 55 per trial (sample 51-105) -> primary paired set. Native anchor rows: ufld_anchor_rows.csv.
