"""Analyse the Town07 diagnostic pilot (scdf env). Grey-level differences (0-1 scale) between image pairs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPO = Path.home() / "Do_with_collected_data/scdf"
D = REPO / "results_continuation/m1v2_design/town07_diag"


def g(p):
    a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
    return a @ np.array([0.299, 0.587, 0.114])


def diff(a, b):
    d = g(b) - g(a); ad = np.abs(d)
    return {"mean_absdiff": ad.mean(), "signed": d.mean(), "frac_gt_10": float((ad > 10 / 255).mean()), "identical": bool(ad.max() == 0)}


rows = []
for rd in sorted((D / "T3" / "sessA").glob("*/fog*")):
    route, fog = rd.parent.name, rd.name
    for p in sorted(rd.glob("*.png")):
        q = D / "T3" / "sessB" / route / fog / p.name
        if q.exists():
            rows.append({"test": "T3_cross_session", "route": route, "fog": fog, "pose": p.stem, **diff(p, q)})
t12 = D / "T12" / "sessA"
for pose in sorted({p.name.split("_")[0] for p in t12.glob("*.png")}):
    f = lambda s: t12 / f"{pose}_{s}.png"
    for s in (120, 240, 480):
        rows.append({"test": f"T1_settle60_vs_{s}", "route": "E12_Town07", "fog": "fog00", "pose": pose, **diff(f("T1_settle60"), f(f"T1_settle{s}"))})
    rows.append({"test": "T2_one_tick_no_pause(control->ref)", "route": "E12_Town07", "fog": "fog00", "pose": pose, **diff(f("T2_control"), f("T2_ref"))})
    rows.append({"test": "T2_one_tick_after_3s_pause(ref->after)", "route": "E12_Town07", "fog": "fog00", "pose": pose, **diff(f("T2_ref"), f("T2_after_pause"))})
R = pd.DataFrame(rows)
R.to_csv(D / "diagnostic_pairs.csv", index=False)
S = R.groupby(["test", "route", "fog"]).agg(pairs=("pose", "size"), mean_absdiff=("mean_absdiff", "mean"), max_absdiff=("mean_absdiff", "max"),
                                             frac_gt_10=("frac_gt_10", "mean"), identical=("identical", "sum")).reset_index()
S.to_csv(D / "diagnostic_summary.csv", index=False)
v1 = pd.read_csv(REPO / "results_continuation/m1_lane_posthoc/audit/repeat_batch_pixel_summary.csv")
ref = v1[v1.route.isin(["E12_Town07", "E08_Town06"])][["route", "fog", "mean_absdiff", "frac_px_gt_10"]]
pd.set_option("display.width", 200)
print(S.round(5).to_string(index=False)); print("M1 v1 reference (cross-session, all 100 poses):"); print(ref.round(5).to_string(index=False))
