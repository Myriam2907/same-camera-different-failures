"""DIAGNOSTIC (post-hoc, not the frozen evaluation): far-masking test and NMS-dependency logging.

  --model {clrnet,laneatt}  env scdf-laneatt (CLRNet + LaneATT importable);  --model ufld  env scdf-ufld
  --task mask : clear trials 1-5, samples 51-105 (common frame set); every pixel row y < Y (farther than the row's
                distance) is replaced by the mean colour of rows [Y, Y+8) of the same image (flat, edge-free).
                Y in {476 (~11 m), 444 (~15 m)}; also Y=0 (unmasked, same code path) as control.
  --task nms  : (clrnet/laneatt) all 3,045 frames; wraps the CPU NMS to log per frame: candidates in, kept, and the
                smallest relative margin |dist - thr*len| / (thr*len) over all pairwise decisions; saves NMS inputs
                of every 10th frame for a later CPU-vs-CUDA equivalence check.
Outputs: results_continuation/lane_baselines/diagnostics/. Reuses the frozen wrappers' loaders unchanged.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

if not hasattr(np, "bool"):      # numpy 1.24-1.26 removed np.bool; numpy >= 2 has it again (do not override)
    np.bool = bool
import torch  # noqa: E402

REPO = Path.home() / "Do_with_collected_data/scdf"
OUT = REPO / "results_continuation/lane_baselines/diagnostics"
sys.path.insert(0, str(REPO / "continuation/lane_baselines"))
sys.path.insert(0, str(REPO))
ROWS = json.loads((REPO / "results_continuation/lane_eval/l1/protocol_frozen.json").read_text())["grid"]["all_rows"]
MASK_FRAMES = [(0, t, s) for t in range(1, 6) for s in range(51, 106)]


def mask_img(img, Y):
    if Y <= 0:
        return img
    out = img.copy()
    out[:Y] = img[Y:Y + 8].reshape(-1, img.shape[2]).mean(axis=0).astype(img.dtype)
    return out


def frame_path(sev, t, sid):
    d = f"stop3_clear_0_drift_0p75_trial_{t}" if sev == 0 else f"stop3_fog_{sev}_drift_0p75_trial_{t}"
    return REPO / f"data/recordings/{d}/frames/{sid:04d}.png"


def predictor(model):
    """Returns f(list of BGR uint8 images) -> list of lane polylines in 1280x720 px."""
    import cv2  # noqa: F401
    if model == "clrnet":
        import run_clrnet as RC
        RC.DEVICE = "cpu"
        net, cfg, proc, _ = RC.build()

        def f(imgs):
            x = torch.stack([proc({"img": im[RC.CUT:], "lanes": []})["img"] for im in imgs])
            with torch.no_grad():
                L = net.heads.get_lanes(net(x))
            return [[[(p[0] * 1280, p[1] * 720) for p in ln.points] for ln in fr] for fr in L]
        return f, RC
    if model == "laneatt":
        import run_laneatt as RL
        import run_clrnet as RC
        import imgaug.augmenters as iaa
        m, _ = RL.build(RL.WDIR / RL.CKPT_REL)
        rs = iaa.Sequential([iaa.Resize({"height": 360, "width": 640})])

        def f(imgs):
            x = torch.stack([torch.from_numpy((rs(image=im) / 255.).astype(np.float32)).permute(2, 0, 1) for im in imgs])
            with torch.no_grad():
                L = m.decode(m(x, conf_threshold=0.5, nms_thres=50., nms_topk=4), as_lanes=True)
            return [[[(p[0] * 1280, p[1] * 720) for p in ln.points] for ln in fr] for fr in L]
        return f, RC
    # ufld: frozen L1 loader on CPU, slots 1/2 as in L1 (no ego re-selection)
    torch.nn.Module.cuda = lambda self, *a, **k: self
    from continuation.lane_eval import run_ufld_l1 as U
    from PIL import Image
    net, cfg, _ = U.s1_model(REPO.parent / "third_party/Ultra-Fast-Lane-Detection-v2")
    tf = U.make_transform(cfg)

    def f(imgs):
        out = []
        for im in imgs:
            t = tf(Image.fromarray(im[:, :, ::-1].copy()))[:, -cfg.train_height:, :].unsqueeze(0)
            with torch.no_grad():
                pred = {k: v.cpu() for k, v in net(t).items()}
            out.append(("ufld", U.decode_lane(pred, U.EGO_SLOTS[0], cfg.row_anchor, 1280, 720),
                        U.decode_lane(pred, U.EGO_SLOTS[1], cfg.row_anchor, 1280, 720)))
        return out
    return f, U


def task_mask(model):
    import cv2
    import pandas as pd
    torch.set_num_threads(16)
    f, H = predictor(model)
    rows = []
    for Y in (0, 476, 444):
        for i in range(0, len(MASK_FRAMES), 16):
            ch = MASK_FRAMES[i:i + 16]
            imgs = [mask_img(cv2.imread(str(frame_path(*k))), Y) for k in ch]
            res = f(imgs)
            for (sev, t, sid), r in zip(ch, res):
                if model == "ufld":
                    Lp, Rp = r[1], r[2]
                    xat = H.x_at_y
                else:
                    li, ri = H.select_ego(r)
                    Lp = r[li] if li is not None else []
                    Rp = r[ri] if ri is not None else []
                    xat = H.x_at_y
                for y in ROWS:
                    lx, rx = xat(Lp, float(y)), xat(Rp, float(y))
                    rows.append({"model": model, "mask_row": Y, "severity": sev, "trial": t, "sample_id": sid, "row_y": y,
                                 "left_x": np.nan if lx is None else lx, "right_x": np.nan if rx is None else rx,
                                 "success": int(lx is not None and rx is not None and lx < rx)})
        print(model, "mask", Y, "done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"mask_{model}.csv", index=False)


def task_nms(model):
    import cv2
    import pandas as pd
    torch.set_num_threads(16)
    import run_clrnet as RC
    log, saved = [], {}
    cur = {}
    base = RC.nms_cpu

    def logged(boxes, scores, overlap, top_k):
        B = boxes.detach().cpu().numpy().astype(np.float32)
        n = len(B); thr = np.float32(overlap); margins = []
        for i in range(n):
            for j in range(i + 1, n):
                a, b = B[i], B[j]
                sa, sb = int(a[2] * 71 + 0.5), int(b[2] * 71 + 0.5)
                st = max(sa, sb)
                ea = int(sa + a[4] - 1 + 0.5 - (1 if a[4] - 1 < 0 else 0)); eb = int(sb + b[4] - 1 + 0.5 - (1 if b[4] - 1 < 0 else 0))
                en = min(min(ea, eb), 71)
                if en < st:
                    continue
                dist = np.float32(np.abs(a[5 + st:6 + en] - b[5 + st:6 + en]).astype(np.float32).sum())
                lim = thr * np.float32(en - st + 1)
                margins.append(abs(float(dist - lim)) / float(lim))
        s = scores.detach().cpu().numpy()
        k, nk, _ = base(boxes, scores, overlap, top_k)
        log.append({**cur, "n_in": n, "n_keep": int(nk), "min_rel_margin": min(margins) if margins else np.nan,
                    "n_pairs": len(margins), "tied_scores": int(len(s) - len(np.unique(s)))})
        if cur.get("save"):
            saved[f"{cur['severity']}_{cur['trial']}_{cur['sample_id']}"] = (B, s, float(overlap), int(top_k), k[:int(nk)].numpy())
        return k, nk, None
    RC.nms_cpu = logged
    f, _ = predictor(model)
    if model == "clrnet":
        import clrnet.models.heads.clr_head as Hd
        Hd.nms = logged
    else:
        sys.modules["nms"].nms = logged
        import lib.models.laneatt as LM
        LM.nms = logged
    frames = [(sv, t, s) for sv in [0, 15, 30, 45, 60, 75, 90] for t in range(1, 6) for s in range(51, 138)]
    for idx, k in enumerate(frames):
        cur.clear(); cur.update({"severity": k[0], "trial": k[1], "sample_id": k[2], "save": idx % 10 == 0})
        f([cv2.imread(str(frame_path(*k)))])
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).drop(columns="save").to_csv(OUT / f"nms_log_{model}.csv", index=False)
    np.savez_compressed(OUT / f"nms_inputs_{model}.npz", **{kk: np.array(v, dtype=object) for kk, v in saved.items()})
    print(model, "nms frames", len(log), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True, choices=["mask", "nms"])
    a = ap.parse_args()
    task_mask(a.model) if a.task == "mask" else task_nms(a.model)
