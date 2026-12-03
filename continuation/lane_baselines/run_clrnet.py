"""CLRNet (official Turoad/CLRNet, CULane ResNet-18) as an additional lane baseline (plan section 5).

Isolated env scdf-clrnet (torch 2.1.2+cu121, mmcv 1.7.2 lite, NMS op built for sm_90 with nvcc 12.4 / gcc-12).
CLRNet source is used unmodified; runtime deviations (import level only, model unchanged):
  * np.bool = bool          (removed in numpy >= 1.24; used in clr_head.predictions_to_pred)
  * backbone pretrained=False (ImageNet weights are overwritten by the checkpoint anyway; avoids a download)
  * ori_img_w/h = 1280/720 and cut_height = 330 for CARLA frames (CULane: 1640/590, 270)
Preprocessing = CLRNet's own val_process (crop top cut_height, imgaug Resize 800x320, /255; img_norm unused).
Stages:
  freeze   write protocol (ego rule, rows, cut_height, checkpoint SHA, code hashes) BEFORE any inference
  infer    --frames {sanity,pilot,full} ; outputs per_frame_grid_predictions.csv (L1 schema) + all lanes
Outputs: results_continuation/lane_baselines/clrnet/. Never writes elsewhere.
"""
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

np.bool = bool  # noqa: E305  (shim, see docstring)
import torch  # noqa: E402  (must precede the CLRNet NMS extension: it links libc10)

REPO = Path.home() / "Do_with_collected_data/scdf"
CLR = REPO.parent / "third_party/CLRNet"
CKPT = REPO.parent / "third_party/lane_weights/clrnet_r18/culane_r18.pth"
CKPT_SHA = "042f0a1e8d5f1cdfcf97b21b93c6f40d3d67cdeb682a5fcf80e49e65af887322"
OUT = REPO / "results_continuation/lane_baselines/clrnet"
L1P = REPO / "results_continuation/lane_eval/l1/protocol_frozen.json"
SEVS = [0, 15, 30, 45, 60, 75, 90]
CUT = 330
DEVICE = "cuda"


def nms_cpu(boxes, scores, overlap, top_k):
    """Line-by-line CPU port of clrnet/ops/csrc/nms_kernel.cu (devIoU + nms_collect); float32 like the kernel."""
    B = boxes.detach().cpu().numpy().astype(np.float32)
    idx = torch.sort(scores.detach().cpu(), descending=True).indices.numpy()
    n_off = 72
    n_strips = n_off - 1
    thr = np.float32(overlap)

    def iou(a, b):
        sa = int(a[2] * n_strips + 0.5)
        sb = int(b[2] * n_strips + 0.5)
        st = max(sa, sb)
        ea = int(sa + a[4] - 1 + 0.5 - (1 if (a[4] - 1) < 0 else 0))
        eb = int(sb + b[4] - 1 + 0.5 - (1 if (b[4] - 1) < 0 else 0))
        en = min(min(ea, eb), n_off - 1)
        if en < st:
            return False
        dist = np.float32(0)
        for i in range(5 + st, 5 + en + 1):
            dist = np.float32(dist + abs(a[i] - b[i]))
        return bool(dist < thr * np.float32(en - st + 1))
    keep, removed = [], np.zeros(len(idx), bool)
    for i in range(len(idx)):
        if removed[i]:
            continue
        keep.append(int(idx[i]))
        for j in range(i + 1, len(idx)):
            if not removed[j] and iou(B[idx[i]], B[idx[j]]):
                removed[j] = True
        if len(keep) == top_k:
            break
    k = torch.zeros(len(idx), dtype=torch.long)
    k[:len(keep)] = torch.tensor(keep, dtype=torch.long)
    return k, torch.tensor(min(top_k, len(keep))), None
EGO_REF_ROW = 503
FRAMESETS = {
    "sanity": [(0, 3, s) for s in range(51, 138, 4)] + [(90, 3, s) for s in range(51, 138, 4)],
    "pilot": [(0, t, s) for t in range(1, 6) for s in range(51, 138)] +
             [(sv, 1, s) for sv in SEVS[1:] for s in range(51, 138)],
    "full": [(sv, t, s) for sv in SEVS for t in range(1, 6) for s in range(51, 138)],
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def frame_path(sev, t, sid):
    d = f"stop3_clear_0_drift_0p75_trial_{t}" if sev == 0 else f"stop3_fog_{sev}_drift_0p75_trial_{t}"
    return REPO / f"data/recordings/{d}/frames/{sid:04d}.png"


def x_at_y(points, y):
    """Identical to continuation/lane_eval/run_ufld_l1.x_at_y (no extrapolation)."""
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


def select_ego(lanes_px, w=1280):
    """Frozen GT-free rule: among lanes covering EGO_REF_ROW, left = largest x < w/2, right = smallest x > w/2."""
    xs = [(i, x_at_y(p, EGO_REF_ROW)) for i, p in enumerate(lanes_px)]
    xs = [(i, x) for i, x in xs if x is not None]
    left = [(i, x) for i, x in xs if x < w / 2]
    right = [(i, x) for i, x in xs if x > w / 2]
    li = max(left, key=lambda a: a[1])[0] if left else None
    ri = min(right, key=lambda a: a[1])[0] if right else None
    return li, ri


def build():
    sys.path.insert(0, str(CLR))
    from clrnet.utils.config import Config
    from clrnet.models.registry import build_net
    from clrnet.datasets.process import Process
    cfg = Config.fromfile(str(CLR / "configs/clrnet/clr_resnet18_culane.py"))
    cfg.ori_img_w, cfg.ori_img_h, cfg.cut_height = 1280, 720, CUT
    cfg.backbone.pretrained = False
    net = build_net(cfg)
    ck = torch.load(str(CKPT), map_location="cpu")
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in ck["net"].items()}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    info = {"ckpt": str(CKPT), "sha256": sha(CKPT), "sha_ok": sha(CKPT) == CKPT_SHA, "n_ckpt_keys": len(sd),
            "missing": list(missing), "unexpected": list(unexpected), "ckpt_other_fields": sorted(k for k in ck if k != "net")}
    # buffers created deterministically in CLRHead.__init__ (register_buffer / loss weight), not learned weights
    allowed = {"heads.sample_x_indexs", "heads.prior_feat_ys", "heads.prior_ys", "heads.criterion.weight"}
    info["missing_allowed_init_buffers"] = sorted(set(missing) & allowed)
    info["S1_pass"] = bool(info["sha_ok"] and set(missing) <= allowed and not unexpected)
    if DEVICE == "cpu":
        import clrnet.models.heads.clr_head as H
        H.nms = nms_cpu          # CUDA-only op replaced by a line-by-line CPU port (equivalence check pending)
    net.eval().to(DEVICE)
    proc = Process(cfg.val_process, cfg)
    return net, cfg, proc, info


def stage_freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "protocol_frozen.json"
    if f.exists():
        raise SystemExit("protocol already frozen")
    l1 = json.loads(L1P.read_text())
    p = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "status": "POST-HOC additional baseline; development scene",
         "model": "CLRNet official Turoad/CLRNet @7269e9d1c1c6, configs/clrnet/clr_resnet18_culane.py",
         "checkpoint": {"url": "https://github.com/Turoad/CLRNet/releases/download/models/culane_r18.pth.zip",
                        "zip_sha256": "4e2cfc77ac8d033d224b8059b5ed7df6c486a8ab792afc1978e7b484f1f1a03a", "pth_sha256": CKPT_SHA},
         "input": {"ori_img_wh": [1280, 720], "cut_height": CUT,
                   "cut_height_rule": "a priori: CULane crop fraction 270/590 x 720 = 329.5 -> 330; not tuned on evaluation data",
                   "fallback_if_clear_gate_fails": "one clear-only sweep cut_height in {270, 300, 360, 390}, selected by clear availability "
                                                   "at y=504 on clear trials; fog recordings never used for selection; reported as post-hoc"},
         "test_parameters": "config defaults: conf_threshold 0.4, nms_thres 50, nms_topk = max_lanes 4",
         "ego_rule": f"GT-free: among predicted lanes whose polyline covers y={EGO_REF_ROW}, left boundary = lane with largest x < 640, "
                     "right = lane with smallest x > 640; at each evaluation row x is interpolated on that lane's polyline only "
                     "(no extrapolation; identical x_at_y to L1)",
         "rows": l1["grid"]["all_rows"], "grid": l1["grid"], "common_frame_set": l1["common_frame_set"],
         "metrics": "identical to L1: continuation.lane_eval.methods.attach + metrics.frame_metrics + l1_analyze.aggregate/reliable "
                    "on the frozen L1 eligibility (l1_feasibility/eligibility_dense_rows.csv)",
         "clear_gate": "frozen lane_eval GATE via run_lane_v1.gate_table, frame set = clear trials 1-5, samples 51-137, y=504 "
                       "(the v1 pilot recording's PNGs are LFS pointers on this server)",
         "frames": "samples 51-137 only (real PNGs verified by header before inference; LFS pointers never read)",
         "code_sha256": {"run_clrnet.py": sha(Path(__file__))}}
    f.write_text(json.dumps(p, indent=1))
    print("frozen", f)


def stage_infer(frames, tag):
    fz = json.loads((OUT / "protocol_frozen.json").read_text())
    if fz["code_sha256"]["run_clrnet.py"] != sha(Path(__file__)):
        raise SystemExit("run_clrnet.py changed after freezing")
    d = OUT / f"infer_{tag}"
    if d.exists():
        raise SystemExit(f"{d} exists")
    d.mkdir(parents=True)
    todo = FRAMESETS[frames]
    bad = [str(frame_path(*f)) for f in todo if open(frame_path(*f), "rb").read(8) != b"\x89PNG\r\n\x1a\n"]
    if bad:
        raise SystemExit(f"{len(bad)} inputs are not real PNGs (LFS pointers?): {bad[:3]}")
    import cv2
    import pandas as pd
    net, cfg, proc, s1 = build()
    if not s1["S1_pass"]:
        raise SystemExit(f"S1 failed {s1}")
    rows_all = fz["rows"]
    grid, lanes_out, timing = [], [], []
    torch.backends.cudnn.benchmark = False
    for i in range(0, len(todo), 16):
        chunk = todo[i:i + 16]
        imgs = []
        for f in chunk:
            img = cv2.imread(str(frame_path(*f)))
            sample = proc({"img": img[CUT:, :, :], "lanes": []})
            imgs.append(sample["img"])
        x = torch.stack(imgs).to(DEVICE)
        t0 = time.time()
        with torch.no_grad():
            out = net(x)
            lanes = net.heads.get_lanes(out)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        timing.append((time.time() - t0) / len(chunk))
        for (sev, t, sid), L in zip(chunk, lanes):
            px = [[(float(p[0]) * 1280, float(p[1]) * 720) for p in lane.points] for lane in L]
            confs = [float(lane.metadata["conf"]) for lane in L]
            for j, p in enumerate(px):
                lanes_out.append({"severity": sev, "trial": t, "sample_id": sid, "lane": j, "conf": confs[j],
                                  "n_pts": len(p), "y_min": min(q[1] for q in p), "y_max": max(q[1] for q in p),
                                  "points": json.dumps([[round(a, 3), round(b, 3)] for a, b in p])})
            li, ri = select_ego(px)
            Lp = px[li] if li is not None else []
            Rp = px[ri] if ri is not None else []
            for y in rows_all:
                lx, rx = x_at_y(Lp, float(y)), x_at_y(Rp, float(y))
                grid.append({"severity": sev, "trial": t, "sample_id": sid, "row_y": y,
                             "left_x": np.nan if lx is None else lx, "right_x": np.nan if rx is None else rx,
                             "success": int(lx is not None and rx is not None and lx < rx), "n_lanes": len(px),
                             "left_conf": confs[li] if li is not None else np.nan, "right_conf": confs[ri] if ri is not None else np.nan})
        print(f"{i + len(chunk)}/{len(todo)}", flush=True)
    pd.DataFrame(grid).to_csv(d / "per_frame_grid_predictions.csv", index=False)
    pd.DataFrame(lanes_out).to_csv(d / "lanes_all.csv.gz", index=False)
    meta = {"frames": len(todo), "frameset": frames, "S1": s1, "torch": torch.__version__, "cuda": torch.version.cuda,
            "device": DEVICE if DEVICE == "cpu" else torch.cuda.get_device_name(0),
            "nms": "cpu_port" if DEVICE == "cpu" else "cuda_op",
            "sec_per_frame_median": float(np.median(timing)), "utc": datetime.now(timezone.utc).isoformat()}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "S1"}, indent=1), json.dumps(s1)[:400])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["freeze", "infer"], required=True)
    ap.add_argument("--frames", choices=list(FRAMESETS), default="sanity")
    ap.add_argument("--tag")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    a = ap.parse_args()
    DEVICE = a.device
    torch.set_num_threads(16)
    stage_freeze() if a.stage == "freeze" else stage_infer(a.frames, a.tag or a.frames)
