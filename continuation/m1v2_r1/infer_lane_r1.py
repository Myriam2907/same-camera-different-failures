"""r1 D1 lane inference (CPU), identical to the pilot infer_lane.py (frozen wrappers via diag_lane.predictor) but reading
the D1 offset-pose renders. Usage: python infer_lane_r1.py {ufld,clrnet,laneatt} <pass>"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.home() / "Do_with_collected_data/scdf"
sys.path.insert(0, str(REPO / "continuation/lane_baselines"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_lane as DL  # noqa: E402
import r1_common as C  # noqa: E402


def main(model, k):
    out = C.OUT / "inference" / f"d1_lane_{model}_pass{k}.csv"
    if out.exists():
        C.log("exists", out); return
    import cv2
    proto = C.read_json(C.ORIG_FROZEN / "protocol_pilot.json")
    f, H = DL.predictor(model)
    rows, t0, n = [], time.time(), 0
    for u in [x for x in proto["lane_units"] if x["unit"] in C.D1_UNITS]:
        ys = sorted(set(u["rows"].values()))
        for d in sorted((C.RENDERS / "lane_offset" / u["unit"]).glob("fog*/session_*")):
            if not C.done(d):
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
    if n == 0:
        raise SystemExit("no D1 renders")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp"); pd.DataFrame(rows).to_csv(tmp, index=False); tmp.rename(out)
    C.log(f"{model} pass {k}: {n} frames, {(time.time() - t0) / max(n, 1):.3f} s/frame")


if __name__ == "__main__":
    import torch
    torch.set_num_threads(16)
    main(sys.argv[1], sys.argv[2])
