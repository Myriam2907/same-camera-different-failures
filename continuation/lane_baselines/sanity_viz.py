"""Sanity check for a lane baseline: geometry vs GT on eligible cells and annotated examples (scdf env).
Usage: python sanity_viz.py <infer_dir> <out_prefix>"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

REPO = Path.home() / "Do_with_collected_data/scdf"
d = Path(sys.argv[1]); outp = Path(sys.argv[2]); outp.parent.mkdir(parents=True, exist_ok=True)
g = pd.read_csv(d / "per_frame_grid_predictions.csv")
L = pd.read_csv(d / "lanes_all.csv.gz")
el = pd.read_csv(REPO / "results_continuation/lane_eval/l1_feasibility/eligibility_dense_rows.csv")
el = el[el.pose_set.str.startswith("trial")].assign(trial=lambda x: x.pose_set.str[-1].astype(int))
x = g.merge(el[["trial", "sample_id", "row_y", "gt_x", "gt_left_x", "gt_right_x", "m_per_px", "eligible"]], on=["trial", "sample_id", "row_y"])
x = x[x.eligible == 1]
x["centre_err_m"] = ((x.left_x + x.right_x) / 2 - x.gt_x).abs() * x.m_per_px
x["left_err_px"] = (x.left_x - x.gt_left_x).abs(); x["right_err_px"] = (x.right_x - x.gt_right_x).abs()
x["width_ratio"] = (x.right_x - x.left_x) / (x.gt_right_x - x.gt_left_x)
summ = x.groupby(["severity", "row_y"]).agg(n=("success", "size"), avail=("success", "mean"), centre_err_m_med=("centre_err_m", "median"),
                                           centre_err_m_p90=("centre_err_m", lambda s: s.quantile(.9)), left_err_px_med=("left_err_px", "median"),
                                           right_err_px_med=("right_err_px", "median"), width_ratio_med=("width_ratio", "median")).reset_index()
summ.to_csv(str(outp) + "_geometry.csv", index=False)
print(summ[summ.row_y.isin([504, 466, 444, 430, 410])].round(3).to_string(index=False))
# input-dependence check: do lanes differ between fog levels at the same pose?
w = g[g.row_y == 444].pivot_table(index="sample_id", columns="severity", values=["left_x", "right_x"])
if w.shape[1] >= 4:
    sev = sorted(g.severity.unique())
    print("median |x(fog) - x(clear)| at row 444 (px):",
          {s: float(np.nanmedian(np.abs(w[("left_x", s)] - w[("left_x", sev[0])]))) for s in sev[1:]})
# annotated examples
sel = [(s, t, sid) for (s, t, sid) in g[["severity", "trial", "sample_id"]].drop_duplicates().itertuples(index=False)][::6][:8]
fig, axs = plt.subplots(len(sel) // 2, 2, figsize=(16, 2.4 * len(sel)))
for ax, (s, t, sid) in zip(axs.ravel(), sel):
    rec = f"stop3_clear_0_drift_0p75_trial_{t}" if s == 0 else f"stop3_fog_{s}_drift_0p75_trial_{t}"
    im = Image.open(REPO / f"data/recordings/{rec}/frames/{sid:04d}.png").convert("RGB"); dr = ImageDraw.Draw(im)
    for _, r in L[(L.severity == s) & (L.trial == t) & (L.sample_id == sid)].iterrows():
        pts = [tuple(p) for p in json.loads(r.points)]
        dr.line(pts, fill=(255, 140, 0), width=3)
    gg = x[(x.severity == s) & (x.trial == t) & (x.sample_id == sid)]
    for _, r in gg.iterrows():
        dr.ellipse([r.gt_left_x - 4, r.row_y - 4, r.gt_left_x + 4, r.row_y + 4], outline=(0, 255, 0), width=2)
        dr.ellipse([r.gt_right_x - 4, r.row_y - 4, r.gt_right_x + 4, r.row_y + 4], outline=(0, 255, 0), width=2)
        if np.isfinite(r.left_x):
            dr.line([(r.left_x, r.row_y - 6), (r.left_x, r.row_y + 6)], fill=(255, 0, 255), width=3)
        if np.isfinite(r.right_x):
            dr.line([(r.right_x, r.row_y - 6), (r.right_x, r.row_y + 6)], fill=(255, 0, 255), width=3)
    ax.imshow(im); ax.axis("off"); ax.set_title(f"fog{s} trial{t} sample{sid}: orange = all predicted lanes, magenta = ego pick, green = GT", fontsize=8)
fig.tight_layout(); fig.savefig(str(outp) + "_examples.png", dpi=75)
print("saved", str(outp) + "_examples.png")
