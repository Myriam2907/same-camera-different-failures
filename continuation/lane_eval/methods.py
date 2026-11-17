"""Load every saved lane prediction into one long table (no images, no models).

dataset "final": the 35 recordings; UFLD-v2 at y=504 (results/final/lane_ufld, all 109
                 ego-non-junction frames) and y=410/402/396/391 (results/final/lane_ufld_range,
                 frames the original run evaluated).
dataset "pilot": the 7 pilot recordings stop3_<cond>_drift_0p75 (poses = trial 3) at y=504:
                 Hough, LSD, UFLD-v2 (results/lane_ufld), polynomial (clear only; the saved
                 file is the one surviving variant), all on the same poses.
A synthetic trivial predictor (centre x = 640) is added for every eligible frame.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

COND = {0: "clear", 15: "fog15", 30: "fog30", 45: "fog45", 60: "fog60", 75: "fog75", 90: "fog90"}
COLS = ["dataset", "method", "severity", "trial", "sample_id", "row_y", "left_x", "right_x", "native_success"]


def _final_ufld(repo: Path) -> pd.DataFrame:
    out = []
    for sev in C.SEVERITIES:
        for t in C.TRIALS:
            f = pd.read_csv(repo / f"results/final/lane_ufld/{COND[sev]}_trial_{t}_per_frame.csv")
            out.append(pd.DataFrame({"dataset": "final", "method": "ufld", "severity": sev, "trial": t,
                                     "sample_id": f.sample_id.astype(int), "row_y": 504,
                                     "left_x": f.left_x_y504, "right_x": f.right_x_y504,
                                     "native_success": f.success.astype(int)}))
    r = pd.read_csv(repo / "results/final/lane_ufld_range/final_per_frame.csv")
    r = r[r.row_y != 504]
    out.append(pd.DataFrame({"dataset": "final", "method": "ufld", "severity": r.severity, "trial": r.trial,
                             "sample_id": r.sample_id.astype(int), "row_y": r.row_y.astype(int),
                             "left_x": r.left_x, "right_x": r.right_x, "native_success": r.success.astype(int)}))
    return pd.concat(out, ignore_index=True)


def _pilot(repo: Path) -> pd.DataFrame:
    out = []
    for sev in C.SEVERITIES:
        c = COND[sev]
        for m in ("hough", "lsd"):
            f = pd.read_csv(repo / f"results/lane_{m}/{c}_per_frame.csv")
            f = f[f.status != "junction_excluded"]
            out.append(pd.DataFrame({"dataset": "pilot", "method": m, "severity": sev, "trial": 0,
                                     "sample_id": f.sample_id.astype(int), "row_y": 504,
                                     "left_x": f[f"{m}_left_x"], "right_x": f[f"{m}_right_x"],
                                     "native_success": (f.status == "success").astype(int)}))
        f = pd.read_csv(repo / f"results/lane_ufld/{c}_per_frame.csv")
        out.append(pd.DataFrame({"dataset": "pilot", "method": "ufld", "severity": sev, "trial": 0,
                                 "sample_id": f.sample_id.astype(int), "row_y": 504,
                                 "left_x": f.left_x_y504, "right_x": f.right_x_y504,
                                 "native_success": f.success.astype(int)}))
    f = pd.read_csv(repo / "results/lane_poly/clear_per_frame.csv")
    f = f[f.status != "junction_excluded"]
    out.append(pd.DataFrame({"dataset": "pilot", "method": "poly_saved", "severity": 0, "trial": 0,
                             "sample_id": f.sample_id.astype(int), "row_y": 504,
                             "left_x": f.poly_left_x, "right_x": f.poly_right_x,
                             "native_success": (f.status == "success").astype(int)}))
    return pd.concat(out, ignore_index=True)


def load_all(repo: Path) -> pd.DataFrame:
    p = pd.concat([_final_ufld(repo), _pilot(repo)], ignore_index=True)[COLS]
    if p.duplicated(["dataset", "method", "severity", "trial", "sample_id", "row_y"]).any():
        raise RuntimeError("duplicate predictions")
    return p


def attach(pred: pd.DataFrame, el: pd.DataFrame, mask_col: str) -> pd.DataFrame:
    """Frame set = eligible rows of `mask_col` for each pose set; every eligible frame appears
    once per (method, severity), whether or not the method produced output. Adds trivial."""
    e = el.copy()
    e["dataset"] = np.where(e.pose_set == "pilot", "pilot", "final")
    e = e[e[mask_col] == 1]
    rows = []
    for (ds, m), g in pred.groupby(["dataset", "method"]):
        sevs = sorted(g.severity.unique())
        ee = e[e.dataset == ds]
        if ds == "final":
            ee = ee[ee.row_y.isin(g.row_y.unique())]
        else:
            ee = ee[ee.row_y == 504]
        base = pd.concat([ee.assign(severity=s) for s in sevs], ignore_index=True).assign(method=m)
        base = base.merge(g, on=["dataset", "method", "severity", "trial", "sample_id", "row_y"],
                          how="left", indicator=True)
        base["run"] = (base.pop("_merge") == "both").astype(int)
        rows.append(base)
    for ds in ("final", "pilot"):
        ee = e[e.dataset == ds]
        ee = ee if ds == "final" else ee[ee.row_y == 504]
        rows.append(pd.concat([ee.assign(severity=s) for s in C.SEVERITIES], ignore_index=True).assign(
            method="trivial640", left_x=np.nan, right_x=np.nan, native_success=1, run=1))
    return pd.concat(rows, ignore_index=True)
