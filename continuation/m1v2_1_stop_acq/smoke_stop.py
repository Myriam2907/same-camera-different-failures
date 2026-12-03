"""synthetic smoke test of analyze_stop_v21a.py (GT-derived fake boxes; no detector output read)."""
import json, shutil, hashlib
from pathlib import Path
import numpy as np, pandas as pd
T = Path("/tmp/scdf_stop_smoke"); shutil.rmtree(T, ignore_errors=True); (T/"frozen").mkdir(parents=True); (T/"inference").mkdir()
S = Path.home()/"Do_with_collected_data/scdf/results_continuation/m1v2_1_stop_acq"
for f in ("acq_frames.csv","acq_other_signs.csv"): shutil.copy(S/"frozen"/f, T/"frozen"/f)
F = pd.read_csv(T/"frozen/acq_frames.csv"); O = pd.read_csv(T/"frozen/acq_other_signs.csv")
rng = np.random.default_rng(1); rows=[]
for det, base in (("yolo",0.1),("rfdetr",0.25),("hsv",0.4)):
    for r in F.itertuples():
        for fog in [0,15,30,45,60,75,90]:
            pmiss = min(1, base + fog/150 + max(0, r.distance_m-40)/20); hit = rng.random() > pmiss
            for ses in (["A","B"] if fog in (0,60) else ["A"]):
                if hit: rows.append([det,r.unit,fog,ses,r.pose,r.gt_x1,r.gt_y1,r.gt_x2,r.gt_y2,0.9])
                o = O[(O.unit==r.unit)&(O.pose==r.pose)]
                if len(o) and det!="hsv": x=o.iloc[0]; rows.append([det,r.unit,fog,ses,r.pose,x.x1,x.y1,x.x2,x.y2,0.5])
B = pd.DataFrame(rows, columns=["detector","unit","fog","session","pose","x1","y1","x2","y2","confidence"])
for d in ("yolo","rfdetr","hsv"):
    B[B.detector==d].to_csv(T/f"inference/stop_{d}_pass1.csv", index=False); shutil.copy(T/f"inference/stop_{d}_pass1.csv", T/f"inference/stop_{d}_pass2.csv")
code = Path.home()/"Do_with_collected_data/scdf/continuation/m1v2_1_stop_acq/analyze_stop_v21a.py"
json.dump({"code_sha256":{"analyze_stop_v21a.py":hashlib.sha256(code.read_bytes()).hexdigest()}}, open(T/"frozen/analysis_plan.json","w"))
print("ok", len(B))
