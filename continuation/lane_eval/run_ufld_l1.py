#!/usr/bin/env python3
"""L1 UFLD-v2 re-inference runner. This version implements the SMOKE stage only (S0-S4).

Never imports or runs the original lane scripts (final_ufld_range_trials.py deletes its
output directory). Re-implements their exact inference path:
  PIL open -> convert("RGB") -> Resize((int(320/0.6), 1600)) -> ToTensor -> Normalize(ImageNet)
  -> keep bottom cfg.train_height rows -> net (cuda, eval, no_grad)
  -> decode lane slots with local_width = 1 (official demo style) -> np.interp at the row,
     None outside the decoded point span; success = left and right exist and left < right.
Deviations (import-level only, model unchanged):
  * data.dali_data (NVIDIA DALI + my_interp, training-only) is replaced by a stub module.
  * torchvision.models.resnet* is called with weights=None (no ImageNet download); every
    parameter is then loaded from the CULane checkpoint and S1 REQUIRES zero missing and
    zero unexpected keys.
Writes only results_continuation/lane_eval/<out>/ (refuses to overwrite).

Usage (repo root, scdf-ufld env):
  python -m continuation.lane_eval.run_ufld_l1 --stage smoke \
      --ufld-root ~/Do_with_collected_data/third_party/Ultra-Fast-Lane-Detection-v2 --out l1_smoke
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
import subprocess
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CKPT_SIZE = 825264756
CKPT_SHA256 = "956616371ee758551c455d28c1c8a9732b39d7fbd85bc70b9869424a5121f967"
UFLD_COMMIT = "c903880678454dfd9b55a63022368db05c00bc6d"
SMOKE_RECORDINGS = [(0, 1, "stop3_clear_0_drift_0p75_trial_1", "clear"),
                    (30, 1, "stop3_fog_30_drift_0p75_trial_1", "fog30")]
ROWS = [504, 410, 402, 396, 391]
TOL_PX = 0.5                      # fixed by the approved protocol; never relaxed
EGO_SLOTS = (1, 2)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ S0
def s0_environment(ufld_root: Path) -> dict:
    import PIL
    import torch
    import torchvision
    info = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "torch_cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
        "cudnn_benchmark": torch.backends.cudnn.benchmark, "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "numpy": np.__version__, "pandas": pd.__version__, "pillow": PIL.__version__,
        "ufld_commit": subprocess.check_output(["git", "-C", str(ufld_root), "rev-parse", "HEAD"], text=True).strip(),
    }
    st = subprocess.check_output(["git", "-C", str(ufld_root), "status", "--porcelain", "--untracked-files=all"],
                                 text=True).splitlines()
    tracked_changes = [l for l in st if not l.startswith("??")]
    untracked = sorted(l[3:] for l in st if l.startswith("??"))
    info["ufld_tracked_changes"] = tracked_changes
    info["ufld_untracked"] = untracked
    # clean = no tracked modification; only the approved checkpoint (+ its checksum) is untracked
    info["ufld_tree_clean"] = (not tracked_changes) and set(untracked) <= {
        "weights/culane_res18.pth", "weights/culane_res18.pth.sha256"}
    try:
        info["nvidia_driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).split()[0]
    except Exception:
        info["nvidia_driver"] = None
    info["S0_pass"] = bool(info["cuda_available"] and info["ufld_commit"] == UFLD_COMMIT and info["ufld_tree_clean"])
    return info


# ------------------------------------------------------------------ S1
def s1_model(ufld_root: Path):
    import torch
    import torchvision
    ckpt = ufld_root / "weights" / "culane_res18.pth"
    size, digest = ckpt.stat().st_size, sha256(ckpt)
    sys.path.insert(0, str(ufld_root))
    stub = types.ModuleType("data.dali_data")
    stub.TrainCollect = None
    sys.modules["data.dali_data"] = stub
    for name in ("resnet18", "resnet34", "resnet50"):
        orig = getattr(torchvision.models, name)

        def no_download(*args, _orig=orig, pretrained=False, **kw):
            kw.pop("weights", None)
            return _orig(weights=None)
        setattr(torchvision.models, name, no_download)
    Config = importlib.import_module("utils.config").Config
    get_model = importlib.import_module("utils.common").get_model
    cfg = Config.fromfile(str(ufld_root / "configs" / "culane_res18.py"))
    cfg.row_anchor = np.linspace(0.42, 1.0, cfg.num_row)
    cfg.col_anchor = np.linspace(0.0, 1.0, cfg.num_col)
    net = get_model(cfg)
    load_mode = "weights_only=True"
    try:
        checkpoint = torch.load(str(ckpt), map_location="cpu", weights_only=True)
    except Exception as e:  # legacy pickle with non-tensor objects
        load_mode = f"weights_only=False (weights_only=True failed: {type(e).__name__})"
        checkpoint = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    sd = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    compatible = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    missing, unexpected = net.load_state_dict(compatible, strict=False)
    shape_mismatch = [k for k, v in net.state_dict().items() if k in compatible and tuple(compatible[k].shape) != tuple(v.shape)]
    net.eval().cuda()
    info = {"checkpoint": str(ckpt), "size": size, "sha256": digest,
            "size_ok": size == CKPT_SIZE, "sha256_ok": digest == CKPT_SHA256, "load_mode": load_mode,
            "checkpoint_keys": len(compatible), "model_state_keys": len(net.state_dict()),
            "missing_keys": list(missing), "unexpected_keys": list(unexpected), "shape_mismatch": shape_mismatch,
            "n_parameters": int(sum(p.numel() for p in net.parameters())),
            "cfg": {k: getattr(cfg, k, None) for k in ("num_row", "num_col", "num_cell_row", "num_cell_col", "num_lanes",
                                         "train_height", "train_width", "crop_ratio", "backbone", "fc_norm", "use_aux")},
            "checkpoint_other_fields": sorted(k for k in checkpoint.keys() if k != "model") if isinstance(checkpoint, dict) else []}
    info["S1_pass"] = bool(info["size_ok"] and info["sha256_ok"] and not missing and not unexpected and not shape_mismatch)
    return net, cfg, info


# ------------------------------------------------------------------ S2
def s2_shapes(net, cfg) -> dict:
    import torch
    with torch.no_grad():
        pred = net(torch.zeros(1, 3, cfg.train_height, cfg.train_width).cuda())
    shapes = {k: list(v.shape) for k, v in pred.items()}
    expect = {"loc_row": [1, cfg.num_cell_row, cfg.num_row, cfg.num_lanes],
              "exist_row": [1, 2, cfg.num_row, cfg.num_lanes],
              "loc_col": [1, cfg.num_cell_col, cfg.num_col, cfg.num_lanes],
              "exist_col": [1, 2, cfg.num_col, cfg.num_lanes]}
    return {"shapes": shapes, "expected": expect, "S2_pass": all(shapes.get(k) == v for k, v in expect.items())}


# ------------------------------------------------------------------ inference + decode
def make_transform(cfg):
    import torchvision.transforms as T
    return T.Compose([T.Resize((int(cfg.train_height / cfg.crop_ratio), cfg.train_width)), T.ToTensor(),
                      T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


def infer(net, cfg, transform, image_path: Path):
    import torch
    from PIL import Image
    with Image.open(image_path) as pil:
        pil = pil.convert("RGB")
        w, h = pil.size
        t = transform(pil)
    t = t[:, -cfg.train_height:, :].unsqueeze(0).cuda()
    with torch.no_grad():
        pred = net(t)
    return {k: v.detach().cpu() for k, v in pred.items()}, w, h


def decode_lane(pred, lane_id, row_anchor, w, h, local_width=1):
    """Identical to decode_row_lane of the original scripts."""
    import torch
    _, num_grid_row, num_cls_row, _ = pred["loc_row"].shape
    max_idx = pred["loc_row"].argmax(1)
    valid = pred["exist_row"].argmax(1)
    loc = pred["loc_row"]
    pts = []
    if valid[0, :, lane_id].sum() <= num_cls_row / 2:
        return pts
    for k in range(valid.shape[1]):
        if not valid[0, k, lane_id]:
            continue
        c = int(max_idx[0, k, lane_id])
        inds = torch.tensor(list(range(max(0, c - local_width), min(num_grid_row - 1, c + local_width) + 1)))
        out = (loc[0, inds, k, lane_id].softmax(0) * inds.float()).sum() + 0.5
        pts.append((float(out) / (num_grid_row - 1) * w, float(row_anchor[k]) * h))
    return pts


def x_at_y(points, y):
    """Identical to interpolate_x_at_y of the original scripts."""
    if len(points) < 2:
        return None
    points = sorted(points, key=lambda p: p[1])
    ys = np.asarray([p[1] for p in points], float)
    xs = np.asarray([p[0] for p in points], float)
    if y < ys.min() or y > ys.max():
        return None
    uy, idx = np.unique(ys, return_index=True)
    if len(uy) < 2:
        return None
    return float(np.interp(y, uy, xs[idx]))


def anchors_table(pred, cfg, w, h) -> pd.DataFrame:
    """All 4 lanes x 72 row anchors: existence probability, valid flag, decoded x."""
    import torch
    p_exist = pred["exist_row"].softmax(1)[0, 1]                 # (72, 4)
    valid = pred["exist_row"].argmax(1)[0]                        # (72, 4)
    num_grid = pred["loc_row"].shape[1]
    rows = []
    for lane in range(cfg.num_lanes):
        for k in range(cfg.num_row):
            c = int(pred["loc_row"][0, :, k, lane].argmax())
            inds = torch.arange(max(0, c - 1), min(num_grid - 1, c + 1) + 1)
            x = float((pred["loc_row"][0, inds, k, lane].softmax(0) * inds.float()).sum() + 0.5) / (num_grid - 1) * w
            rows.append((lane, k, float(cfg.row_anchor[k]) * h, float(p_exist[k, lane]), int(valid[k, lane]), x))
    return pd.DataFrame(rows, columns=["lane", "anchor_k", "anchor_y", "p_exist", "valid", "x"])


def saved_reference(sev: int, trial: int, cond: str) -> pd.DataFrame:
    a = pd.read_csv(REPO / f"results/final/lane_ufld/{cond}_trial_{trial}_per_frame.csv")
    ref = [pd.DataFrame({"source": "lane_ufld", "sample_id": a.sample_id, "row_y": 504,
                         "left_x": a.left_x_y504, "right_x": a.right_x_y504, "success": a.success})]
    r = pd.read_csv(REPO / "results/final/lane_ufld_range/final_per_frame.csv")
    r = r[(r.severity == sev) & (r.trial == trial)]
    ref.append(pd.DataFrame({"source": "lane_ufld_range", "sample_id": r.sample_id, "row_y": r.row_y,
                             "left_x": r.left_x, "right_x": r.right_x, "success": r.success}))
    return pd.concat(ref, ignore_index=True)


def run_recordings(net, cfg, transform, out_dir: Path | None, tag: str):
    import torch
    frames, anchors, logits = [], [], {}
    for sev, trial, rec, cond in SMOKE_RECORDINGS:
        ref = saved_reference(sev, trial, cond)
        sids = sorted(ref.sample_id.unique())
        for sid in sids:
            img = REPO / "data/recordings" / rec / "frames" / f"{sid:04d}.png"
            with open(img, "rb") as f:
                if f.read(40).startswith(b"version https://git-lfs"):
                    raise SystemExit(f"LFS pointer, not an image: {img}")
            pred, w, h = infer(net, cfg, transform, img)
            logits[(rec, sid)] = (pred["loc_row"].clone(), pred["exist_row"].clone())
            L = decode_lane(pred, EGO_SLOTS[0], cfg.row_anchor, w, h)
            R = decode_lane(pred, EGO_SLOTS[1], cfg.row_anchor, w, h)
            for y in ROWS:
                lx, rx = x_at_y(L, float(y)), x_at_y(R, float(y))
                frames.append({"recording": rec, "severity": sev, "trial": trial, "sample_id": sid, "row_y": y,
                               "left_x": np.nan if lx is None else lx, "right_x": np.nan if rx is None else rx,
                               "success": int(lx is not None and rx is not None and lx < rx),
                               "n_left_pts": len(L), "n_right_pts": len(R)})
            if out_dir is not None:
                anchors.append(anchors_table(pred, cfg, w, h).assign(recording=rec, sample_id=sid))
    fr = pd.DataFrame(frames)
    if out_dir is not None:
        fr.to_csv(out_dir / f"per_frame_rows_{tag}.csv", index=False)
        pd.concat(anchors, ignore_index=True).to_csv(out_dir / f"anchors_all_lanes_{tag}.csv.gz", index=False)
    return fr, logits


def s3_compare(new: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    rows = []
    for sev, trial, rec, cond in SMOKE_RECORDINGS:
        ref = saved_reference(sev, trial, cond)
        n = new[new.recording == rec]
        j = ref.merge(n, on=["sample_id", "row_y"], how="left", suffixes=("_saved", "_new"), indicator=True)
        j["recording"] = rec
        rows.append(j)
    j = pd.concat(rows, ignore_index=True)
    j["missing_new"] = j._merge != "both"
    for s in ("left", "right"):
        a, b = j[f"{s}_x_saved"], j[f"{s}_x_new"]
        j[f"{s}_nan_mismatch"] = a.isna() != b.isna()
        j[f"{s}_abs_diff"] = (a - b).abs()
    j["success_mismatch"] = j.success_saved.astype(int) != j.success_new.fillna(-1).astype(int)
    by = j.groupby(["recording", "source", "row_y"]).agg(
        n=("sample_id", "size"), success_saved=("success_saved", "sum"), success_new=("success_new", "sum"),
        success_mismatch=("success_mismatch", "sum"), left_nan_mismatch=("left_nan_mismatch", "sum"),
        right_nan_mismatch=("right_nan_mismatch", "sum"), left_max_abs=("left_abs_diff", "max"),
        right_max_abs=("right_abs_diff", "max"), missing_new=("missing_new", "sum")).reset_index()
    maxdiff = float(np.nanmax(j[["left_abs_diff", "right_abs_diff"]].to_numpy()))
    res = {"n_compared": int(len(j)), "rows": ROWS, "tolerance_px": TOL_PX,
           "success_mismatches": int(j.success_mismatch.sum()),
           "nan_pattern_mismatches": int(j.left_nan_mismatch.sum() + j.right_nan_mismatch.sum()),
           "missing_new": int(j.missing_new.sum()), "max_abs_diff_px": maxdiff,
           "max_abs_diff_by_row": {int(k): float(v) for k, v in
                                   j.groupby("row_y")[["left_abs_diff", "right_abs_diff"]].max().max(axis=1).items()}}
    res["S3_pass"] = bool(res["success_mismatches"] == 0 and res["nan_pattern_mismatches"] == 0
                          and res["missing_new"] == 0 and maxdiff <= TOL_PX)
    return res, by, j


def s4_determinism(net, cfg, transform, first: pd.DataFrame, first_logits: dict) -> dict:
    second, logits2 = run_recordings(net, cfg, transform, None, "run2")
    a = first.sort_values(["recording", "sample_id", "row_y"]).reset_index(drop=True)
    b = second.sort_values(["recording", "sample_id", "row_y"]).reset_index(drop=True)
    same_decoded = bool(a[["left_x", "right_x", "success"]].equals(b[["left_x", "right_x", "success"]]))
    md_loc = max(float((first_logits[k][0] - logits2[k][0]).abs().max()) for k in first_logits)
    md_ex = max(float((first_logits[k][1] - logits2[k][1]).abs().max()) for k in first_logits)
    return {"frames": len(first_logits), "decoded_identical": same_decoded,
            "max_abs_diff_loc_row_logits": md_loc, "max_abs_diff_exist_row_logits": md_ex,
            "S4_pass": bool(same_decoded and md_loc == 0.0 and md_ex == 0.0)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smoke"])
    ap.add_argument("--ufld-root", required=True)
    ap.add_argument("--out", default="l1_smoke")
    a = ap.parse_args()
    ufld = Path(a.ufld_root).expanduser().resolve()
    out = REPO / "results_continuation" / "lane_eval" / a.out
    if (REPO / "results") in out.resolve().parents:
        raise SystemExit("refusing to write inside results/")
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    out.mkdir(parents=True)
    report = {"started_utc": datetime.now(timezone.utc).isoformat(), "stage": "smoke"}

    def save():
        (out / "smoke_report.json").write_text(json.dumps(report, indent=1, default=str))

    report["S0"] = s0_environment(ufld); save()
    print("S0", json.dumps(report["S0"], default=str))
    if not report["S0"]["S0_pass"]:
        raise SystemExit("S0 FAILED")
    net, cfg, s1 = s1_model(ufld)
    report["S1"] = s1; save()
    print("S1", json.dumps({k: v for k, v in s1.items() if k != "cfg"}, default=str))
    if not s1["S1_pass"]:
        raise SystemExit("S1 FAILED")
    report["S2"] = s2_shapes(net, cfg); save()
    print("S2", json.dumps(report["S2"]))
    if not report["S2"]["S2_pass"]:
        raise SystemExit("S2 FAILED")
    transform = make_transform(cfg)
    t0 = time.time()
    first, logits = run_recordings(net, cfg, transform, out, "run1")
    report["inference_seconds_run1"] = round(time.time() - t0, 2)
    s3, by, j = s3_compare(first)
    by.to_csv(out / "s3_comparison_by_row.csv", index=False)
    j.to_csv(out / "s3_comparison_per_frame.csv", index=False)
    report["S3"] = s3; save()
    print("S3", json.dumps(s3))
    print(by.to_string(index=False))
    if not s3["S3_pass"]:
        raise SystemExit("S3 FAILED: stop and investigate (tolerance is not relaxed)")
    report["S4"] = s4_determinism(net, cfg, transform, first, logits)
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    report["ALL_PASS"] = all(report[s][f"{s}_pass"] for s in ("S0", "S1", "S2", "S3", "S4"))
    save()
    print("S4", json.dumps(report["S4"]))
    print("ALL_PASS", report["ALL_PASS"], "->", out)


if __name__ == "__main__":
    main()
