"""LaneATT (official lucastabelini/LaneATT @2f8583ba14ec, CULane ResNet-18) as an independent lane baseline (plan §5).
Env scdf-laneatt (clone of scdf-clrnet). LaneATT source unmodified; runtime deviations (import level only):
  * np.bool = bool; torchvision resnet18 without ImageNet download (weights come from the checkpoint)
  * the CUDA-only `nms` extension is replaced by the CPU port in run_clrnet.nms_cpu (LaneATT's nms_kernel.cu is
    byte-identical to CLRNet's after removing comments; CUDA-equivalence check pending)
Preprocessing = LaneATT's own LaneDataset: BGR, imgaug Resize to 360x640 of the FULL frame, /255, no normalisation
(CULane config). Primary input = full 1280x720 frame (LaneATT has no crop parameter).
Same frozen ego rule, rows, x_at_y and output schema as run_clrnet.py. Outputs: results_continuation/lane_baselines/laneatt/.
"""
import argparse
import json
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

np.bool = bool
import torch  # noqa: E402

REPO = Path.home() / "Do_with_collected_data/scdf"
sys.path.insert(0, str(REPO / "continuation/lane_baselines"))
import run_clrnet as RC  # noqa: E402  (shared: nms_cpu, x_at_y, select_ego, frame_path, FRAMESETS, sha)

LA_ROOT = REPO.parent / "third_party/LaneATT"
OUT = REPO / "results_continuation/lane_baselines/laneatt"
WDIR = REPO.parent / "third_party/lane_weights/laneatt"
CKPT_REL = "experiments/laneatt_r18_culane/models/model_0015.pt"


def build(ckpt):
    sys.modules["nms"] = types.SimpleNamespace(nms=RC.nms_cpu)
    sys.path.insert(0, str(LA_ROOT))
    import torchvision.models as tvm
    orig = tvm.resnet18
    tvm.resnet18 = lambda pretrained=False, **kw: orig(weights=None)
    import lib.models.laneatt as LM
    LM.resnet18 = tvm.resnet18
    model = LM.LaneATT(backbone="resnet18", S=72, topk_anchors=1000, anchors_freq_path=str(LA_ROOT / "data/culane_anchors_freq.pt"),
                       img_h=360, img_w=640, pretrained_backbone=False)
    ck = torch.load(str(ckpt), map_location="cpu")
    sd = ck["model"] if "model" in ck else ck
    missing, unexpected = model.load_state_dict(sd, strict=False)
    info = {"ckpt": str(ckpt), "sha256": RC.sha(ckpt), "n_keys": len(sd), "missing": list(missing), "unexpected": list(unexpected),
            "ckpt_fields": sorted(ck.keys()) if isinstance(ck, dict) else None}
    info["S1_pass"] = bool(not missing and not unexpected)
    model.eval()
    return model, info


def stage_freeze(ckpt):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "protocol_frozen.json"
    if f.exists():
        raise SystemExit("frozen already")
    p = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "status": "POST-HOC additional baseline; development scene",
         "model": "LaneATT official @2f8583ba14ec, cfgs/laneatt_culane_resnet18.yml (S=72, topk_anchors=1000 CULane anchor frequencies)",
         "checkpoint": {"archive": "laneatt_experiments.zip (Google Drive id 1R638ou1AMncTCRvrkQY6I-11CPwZy23T)", "file": CKPT_REL,
                        "sha256": RC.sha(ckpt)},
         "input": "full 1280x720 frame, LaneATT LaneDataset preprocessing (imgaug Resize 360x640, /255, no normalisation)",
         "fallback_if_clear_gate_fails": "one clear-only alternative: bottom crop to the CULane aspect ratio 1640:590 (rows 260-719), "
                                         "chosen only by clear-gate pass; fog recordings never used for selection; reported as post-hoc",
         "test_parameters": "conf_threshold 0.5, nms_thres 50, nms_topk 4 (config)",
         "ego_rule": "identical to run_clrnet.select_ego (lanes covering y=503; nearest left/right of x=640); x_at_y identical to L1",
         "code_sha256": {"run_laneatt.py": RC.sha(Path(__file__)), "run_clrnet.py": RC.sha(REPO / "continuation/lane_baselines/run_clrnet.py")}}
    f.write_text(json.dumps(p, indent=1))
    print("frozen", f)


def stage_infer(ckpt, frames, tag, crop):
    fz = json.loads((OUT / "protocol_frozen.json").read_text())
    if fz["code_sha256"]["run_laneatt.py"] != RC.sha(Path(__file__)):
        raise SystemExit("code changed after freezing")
    d = OUT / f"infer_{tag}"
    if d.exists():
        raise SystemExit(f"{d} exists")
    todo = RC.FRAMESETS[frames]
    bad = [f for f in todo if open(RC.frame_path(*f), "rb").read(8) != b"\x89PNG\r\n\x1a\n"]
    if bad:
        raise SystemExit(f"{len(bad)} non-PNG inputs")
    d.mkdir(parents=True)
    import cv2
    import imgaug.augmenters as iaa
    import pandas as pd
    model, s1 = build(ckpt)
    if not s1["S1_pass"]:
        raise SystemExit(f"S1 failed {s1}")
    resize = iaa.Sequential([iaa.Resize({"height": 360, "width": 640})])
    y0 = 260 if crop else 0
    rows_all = json.loads((REPO / "results_continuation/lane_eval/l1/protocol_frozen.json").read_text())["grid"]["all_rows"]
    grid, lanes_out, timing = [], [], []
    for i in range(0, len(todo), 16):
        chunk = todo[i:i + 16]
        xs = []
        for f in chunk:
            img = cv2.imread(str(RC.frame_path(*f)))[y0:]
            xs.append(torch.from_numpy((resize(image=img) / 255.).astype(np.float32)).permute(2, 0, 1))
        t0 = time.time()
        with torch.no_grad():
            props = model(torch.stack(xs), conf_threshold=0.5, nms_thres=50., nms_topk=4)
            lanes = model.decode(props, as_lanes=True)
        timing.append((time.time() - t0) / len(chunk))
        for (sev, t, sid), L in zip(chunk, lanes):
            h = 720 - y0
            px = [[(float(p[0]) * 1280, float(p[1]) * h + y0) for p in lane.points] for lane in L]
            confs = [float(lane.metadata["conf"]) for lane in L]
            for j, p in enumerate(px):
                lanes_out.append({"severity": sev, "trial": t, "sample_id": sid, "lane": j, "conf": confs[j], "n_pts": len(p),
                                  "y_min": min(q[1] for q in p), "y_max": max(q[1] for q in p),
                                  "points": json.dumps([[round(a, 3), round(b, 3)] for a, b in p])})
            li, ri = RC.select_ego(px)
            Lp = px[li] if li is not None else []
            Rp = px[ri] if ri is not None else []
            for y in rows_all:
                lx, rx = RC.x_at_y(Lp, float(y)), RC.x_at_y(Rp, float(y))
                grid.append({"severity": sev, "trial": t, "sample_id": sid, "row_y": y,
                             "left_x": np.nan if lx is None else lx, "right_x": np.nan if rx is None else rx,
                             "success": int(lx is not None and rx is not None and lx < rx), "n_lanes": len(px)})
        print(f"{i + len(chunk)}/{len(todo)}", flush=True)
    pd.DataFrame(grid).to_csv(d / "per_frame_grid_predictions.csv", index=False)
    pd.DataFrame(lanes_out).to_csv(d / "lanes_all.csv.gz", index=False)
    meta = {"frames": len(todo), "frameset": frames, "crop_rows_from": y0, "S1": s1, "device": "cpu", "nms": "cpu_port",
            "sec_per_frame_median": float(np.median(timing)), "utc": datetime.now(timezone.utc).isoformat()}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1)[:900])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["freeze", "infer"], required=True)
    ap.add_argument("--frames", default="sanity")
    ap.add_argument("--tag")
    ap.add_argument("--crop", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(16)
    ck = WDIR / CKPT_REL
    stage_freeze(ck) if a.stage == "freeze" else stage_infer(ck, a.frames, a.tag or a.frames, a.crop)
