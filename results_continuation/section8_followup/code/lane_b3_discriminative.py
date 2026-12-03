"""Section 8 follow-up F1b (EXPLORATORY, read-only): correctness on discriminative cells.
A cell is discriminative when the frozen GT-only straight-continuation baseline B3 FAILS there (b3_fail_perp == 1 in
frozen/lane_gt_cells.csv.gz): getting it right needs more than extending the near lane straight. Session A,
21 confirmatory routes, in-band, 21-30 m, primary label. Also reports correctness on B3-passing cells for contrast.
Writes results_continuation/section8_followup/lane/T7_b3_discriminative_by_model_fog.csv (+ per route).
"""
import json
from pathlib import Path

import pandas as pd

RC = Path.home() / "Do_with_collected_data/scdf/results_continuation"
SRC = RC / "m1v2_1a_lane_eval"
OUT = RC / "section8_followup/lane"
routes = json.loads((SRC / "analysis/lane_results.json").read_text())["L-G6"]["routes"]
G = pd.read_csv(SRC / "frozen/lane_gt_cells.csv.gz")[["unit", "pose", "target_m", "b3_fail_perp"]]
X = pd.read_csv(SRC / "analysis/lane_labels_v21a.csv.gz")
X = X[(X.session == "A") & X.unit.isin(routes) & (X.inband == 1) & X.target_m.isin([21, 25, 30])]
X = X.merge(G, on=["unit", "pose", "target_m"], how="left", validate="many_to_one")
X["present"] = X.left_x.notna() & X.right_x.notna()
X["ok"] = 1 - X.fail
X["b3"] = X.b3_fail_perp.map({1: "B3_fails(discriminative)", 0: "B3_passes"}).fillna("B3_undefined")
T = X.groupby(["model", "b3", "fog"]).agg(cells=("ok", "size"), correct=("ok", "mean"), availability=("present", "mean"),
                                           cond_correct=("ok", lambda s: s[X.loc[s.index, "present"]].mean())).reset_index()
T.to_csv(OUT / "T7_b3_discriminative_by_model_fog.csv", index=False)
P = X[X.b3_fail_perp == 1].groupby(["model", "unit", "fog"]).agg(cells=("ok", "size"), correct=("ok", "mean"),
                                                                  availability=("present", "mean")).reset_index()
P.to_csv(OUT / "T7b_b3_discriminative_by_model_route_fog.csv", index=False)
pd.set_option("display.width", 200)
print(T.round(3).to_string())
print(P[P.fog.isin([0, 90])].pivot_table(index=["unit"], columns=["model", "fog"], values="correct").round(2).to_string())
print(P.groupby("unit").cells.first().to_string())
