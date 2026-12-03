"""M1 v2 pilot lane inference (CPU). Frozen wrappers via continuation/lane_baselines/diag_lane.predictor:
UFLD-v2 (L1 decode, slots 1/2), CLRNet R18 / LaneATT R18 (frozen GT-free ego rule). x read at each unit's frozen rows.
Usage: python infer_lane.py {ufld,clrnet,laneatt} <pass>   (env scdf-ufld / scdf-clrnet / scdf-laneatt)"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.home() / "Do_with_collected_data/scdf"
sys.path.insert(0, str(REPO / "continuation/lane_baselines"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_lane as DL  # noqa: E402
import m1v2_common as CM  # noqa: E402


def main(model, k):
    out = CM.OUT / "inference" / f"lane_{model}_pass{k}.csv"
    if out.exists():
        CM.log("exists", out); return
    import cv2
    proto = CM.read_json(CM.FROZEN / "protocol_pilot.json")
    f, H = DL.predictor(model)
    rows, t0, n = [], time.time(), 0
    for u in proto["lane_units"]:
        ys = sorted(set(u["rows"].values()))
        for d in sorted((CM.RENDERS / "lane" / u["unit"]).glob("fog*/session_*")):
            if not CM.done(d):
                continue
            fog, ses = int(d.parent.name[3:]), d.name[-1]
            pngs = sorted(d.glob("*.png"))
            for i in range(0, len(pngs), 16):
                ch = pngs[i:i + 16]
                res = f([cv2.imread(str(p)) for p in ch])
                for p, r in zip(ch, res):
                    if model == "ufld":
                        Lp, Rp = r[1], r[2]
                    else:
                        li, ri = H.select_ego(r)
                        Lp = r[li] if li is not None else []
                        Rp = r[ri] if ri is not None else []
                    for y in ys:
                        lx, rx = H.x_at_y(Lp, float(y)), H.x_at_y(Rp, float(y))
                        rows.append({"model": model, "unit": u["unit"], "fog": fog, "session": ses, "pose": int(p.stem), "row_y": y,
                                     "left_x": np.nan if lx is None else lx, "right_x": np.nan if rx is None else rx,
                                     "success": int(lx is not None and rx is not None and lx < rx),
                                     "n_lanes": (2 if model == "ufld" else len(r))})
                n += len(ch)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp"); pd.DataFrame(rows).to_csv(tmp, index=False); tmp.rename(out)
    CM.log(f"{model} pass {k}: {n} frames, {(time.time() - t0) / max(n, 1):.3f} s/frame")


if __name__ == "__main__":
    import torch
    torch.set_num_threads(16)
    main(sys.argv[1], sys.argv[2])
