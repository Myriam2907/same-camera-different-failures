"""synthetic smoke test of analyze_lane_v21a.py (GT-derived fake predictions; no model output read)."""
import os, sys, json, shutil, hashlib
from pathlib import Path
import numpy as np, pandas as pd
T = Path("/tmp/scdf_lane_smoke"); shutil.rmtree(T, ignore_errors=True); (T/"frozen").mkdir(parents=True); (T/"inference").mkdir()
RC = Path.home()/"Do_with_collected_data/scdf/results_continuation"
c = pd.read_csv(RC/"m1v2_1a_lane_eval/frozen/lane_gt_cells.csv.gz"); c.to_csv(T/"frozen/lane_gt_cells.csv.gz", index=False)
c = c[c.row_y.notna()]
rng = np.random.default_rng(0); rows=[]
for m, k in (("ufld",3.0),("clrnet",1.0),("laneatt",1.0)):
    for fog in [0,15,30,45,60,75,90]:
        sd = 2 + k*fog/10*(c.target_m/10); nl, nr = rng.normal(0,sd), rng.normal(0,sd)
        for ses in (["A","B"] if fog in (0,60) else ["A"]):
            rows.append(pd.DataFrame({"model":m,"unit":c.unit,"fog":fog,"session":ses,"pose":c.pose,"target_m":c.target_m,"row_y":c.row_y.astype(int),
                "left_x":c.gt_left_x+nl,"right_x":c.gt_right_x+nr,"n_lanes":2}))
X = pd.concat(rows)
for m in ("ufld","clrnet","laneatt"):
    X[X.model==m].to_csv(T/f"inference/lane_{m}_pass1.csv", index=False); shutil.copy(T/f"inference/lane_{m}_pass1.csv", T/f"inference/lane_{m}_pass2.csv")
code = Path.home()/"Do_with_collected_data/scdf/continuation/m1v2_1a_eval/analyze_lane_v21a.py"
json.dump({"code_sha256":{"analyze_lane_v21a.py":hashlib.sha256(code.read_bytes()).hexdigest()}}, open(T/"frozen/analysis_plan.json","w"))
print("smoke inputs ready", len(X))
