"""Evaluate a lane baseline with the FROZEN L1 rules (scdf env). Imports, unmodified:
continuation.lane_eval.methods.attach, metrics.frame_metrics, l1_analyze.aggregate / reliable, run_lane_v1.gate_table.
UFLD-v2 L1 predictions on exactly the same frames are evaluated alongside as the reference.
Usage: python eval_lane_baseline.py <infer_dir> <method_name> <out_dir>
"""
import json
import sys
from pathlib import Path

REPO = Path.home() / "Do_with_collected_data/scdf"
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from continuation.lane_eval import methods as MT, metrics as M  # noqa: E402
from continuation.lane_eval import l1_analyze as LA  # noqa: E402
from continuation.lane_eval import run_lane_v1 as RV  # noqa: E402

L1 = REPO / "results_continuation/lane_eval/l1"
infer, method, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
if out.exists():
    raise SystemExit(f"{out} exists")
out.mkdir(parents=True)
fz = json.loads((L1 / "protocol_frozen.json").read_text())
gp = {int(k): v for k, v in fz["grid"]["primary_target_m_to_row"].items()}
gfull = {**gp, **{int(k): v for k, v in fz["grid"]["extra_target_m_to_row"].items()}}
rows_all = fz["grid"]["all_rows"]
row2m = {v: k for k, v in gfull.items()}
common = fz["common_frame_set"]["per_trial"]

p = pd.read_csv(infer / "per_frame_grid_predictions.csv")
frames = p[["severity", "trial", "sample_id"]].drop_duplicates()
u = pd.read_csv(L1 / "inference/pass_1/per_frame_grid_predictions.csv").merge(frames, on=["severity", "trial", "sample_id"])
pred = pd.concat([pd.DataFrame({"dataset": "final", "method": m, "severity": d.severity, "trial": d.trial, "sample_id": d.sample_id,
                                "row_y": d.row_y, "left_x": d.left_x, "right_x": d.right_x, "native_success": d.success})
                  for m, d in ((method, p), ("ufld_l1", u))], ignore_index=True)
el = pd.read_csv(LA.FEAS / "eligibility_dense_rows.csv")
el = el[el.row_y.isin(rows_all)].copy()
if "eligible_ego_only" not in el:
    el["eligible_ego_only"] = 0
el = el[el.sample_id.between(51, 137) | (el.eligible == 0)]
fm = M.frame_metrics(MT.attach(pred, el, "eligible"))
fm = fm[fm.method.isin([method, "ufld_l1", "trivial640"]) & fm.sample_id.between(51, 137)]
fm = fm.merge(frames.drop(columns="sample_id").drop_duplicates(), on=["severity", "trial"])     # only (severity, trial) combos run
chk = {"eligible_cells_not_run": {m: int((g.run != 1).sum()) for m, g in fm[fm.method != "trivial640"].groupby("method")},
       "frames": int(len(frames)), "severity_trial_combos": frames[["severity", "trial"]].drop_duplicates().values.tolist()}
fm["near_tie"] = False      # not defined for CLRNet; UFLD near-tie analysis is in L1
fm["target_m"] = fm.row_y.map(row2m)
fm["in_common"] = [s in range(common[f"trial_{t}"][0], common[f"trial_{t}"][1] + 1) for t, s in zip(fm.trial, fm.sample_id)]
fm.to_csv(out / "per_frame_cells.csv.gz", index=False)
grid_rows = sorted(set(gfull.values()))
d = fm[fm.in_common & fm.row_y.isin(grid_rows) & (fm.method != "trivial640")]
pt = d.groupby(["method", "row_y", "severity", "trial"]).apply(LA.aggregate, include_groups=False).reset_index()
pt["target_m"] = pt.row_y.map(row2m)
pt.to_csv(out / "per_trial_common55.csv", index=False)
num = [c for c in pt.columns if c not in ("method", "row_y", "severity", "trial", "target_m")]
s = pt.groupby(["method", "row_y", "severity"])[num].mean().reset_index()
s["target_m"] = s.row_y.map(row2m)
s.to_csv(out / "summary_common55.csv", index=False)
rr = []
for m in (method, "ufld_l1"):
    for gname, grid in (("primary13", gp), ("full17", gfull)):
        for tau in LA.TAUS:
            col = f"correct_tau{tau:g}"
            for q in LA.QS:
                for sev in sorted(s.severity.unique()):
                    ss = s[(s.method == m) & (s.severity == sev)].set_index("row_y")[col]
                    trials = sorted(pt[(pt.method == m) & (pt.severity == sev)].trial.unique())
                    per = [LA.reliable(pt[(pt.method == m) & (pt.severity == sev) & (pt.trial == t)].set_index("row_y")[col], grid, col, q)
                           for t in trials]
                    rr.append({"method": m, "grid": gname, "tau_m": tau, "q": q, "severity": sev, "n_trials": len(trials),
                               "D_on_mean_m": LA.reliable(ss, grid, col, q), "D_trial_min_m": min(per), "D_trial_max_m": max(per)})
pd.DataFrame(rr).to_csv(out / "reliable_range.csv", index=False)
# frozen clear-weather gate (v1 GATE via run_lane_v1.gate_table) on clear trials 1-5, y = 504
c = fm[(fm.severity == 0) & (fm.row_y == 504)].copy()
c["dataset"] = "pilot"          # gate_table selects dataset=='pilot'; here the frame set is clear trials 1-5 (pilot PNGs are LFS pointers)
gate = RV.gate_table({"clear_trials1to5_s51_137_y504": c})
gate.to_csv(out / "clear_gate.csv", index=False)
(out / "checks.json").write_text(json.dumps(chk, indent=1, default=str))
pd.set_option("display.width", 250)
print(json.dumps(chk, default=str))
cols = ["method", "n_eligible", "availability", "cond_mae_px", "trivial_mae_px_on_available", "cond_bias_px", "straddle_rate",
        "width_mae_px", "pred_width_cv", "gt_width_px_mean", "detection_pass", "accuracy_pass", "geometry_pass", "gate_pass"]
print(gate[[k for k in cols if k in gate]].round(3).to_string(index=False))
for col in ("availability", "cond_mae_m", "correct_tau0.3"):
    print(f"--- {col} (common55, mean over trials run)")
    print(s.pivot_table(index=["method", "target_m"], columns="severity", values=col).round(3).to_string())
r = pd.DataFrame(rr)
print(r[(r.grid == "primary13") & (r.tau_m == 0.3) & (r.q == 0.9)].pivot(index="method", columns="severity", values="D_on_mean_m"))
