#!/usr/bin/env python3
"""L1 feasibility: dense 8.9-25 m row grid from geometry only (no images, no model).

Applies the frozen lane_eval v1 eligibility rules (E1-E4, same code) to every integer
image row in [400, 512] and to the UFLD-v2 CULane row anchors, then proposes a fixed
row per target distance. The row set is overridden at runtime only; no v1 file changes.

Usage (repo root): python -m continuation.lane_eval.grid_feasibility --out l1_feasibility
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import eligibility as EL

REPO = Path(__file__).resolve().parents[2]
ANCHORS = np.linspace(0.42, 1.0, 72) * C.IMAGE_H      # UFLD-v2 culane row anchors (original_h = 720)
TARGETS_M = [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="l1_feasibility")
    a = ap.parse_args()
    out = REPO / "results_continuation" / "lane_eval" / a.out
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    rows = list(range(400, 513))
    C.ROWS = {y: f"row_{y}" for y in rows}            # runtime override only
    el, _ = EL.build(REPO)
    el = el[el.pose_set != "pilot"]
    el.to_csv(out / "eligibility_dense_rows.csv", index=False)

    g = el.groupby(["row_y", "pose_set"]).eligible.sum().unstack()
    e = el[el.eligible == 1]
    per = pd.DataFrame({
        "eligible_per_trial_min": g.min(axis=1), "eligible_per_trial_max": g.max(axis=1),
        "camera_range_median_m": e.groupby("row_y").camera_range_m.median(),
        "camera_range_min_m": e.groupby("row_y").camera_range_m.min(),
        "camera_range_max_m": e.groupby("row_y").camera_range_m.max(),
        "m_per_px_median": e.groupby("row_y").m_per_px.median(),
        "gt_lane_width_px_median": e.groupby("row_y").gt_width_px.median(),
        "sample_id_min": e.groupby("row_y").sample_id.min(), "sample_id_max": e.groupby("row_y").sample_id.max(),
        "n_marking_undetermined": el[el.reason == "MARKING_UNDETERMINED"].groupby("row_y").size(),
        "n_target_junction": el[el.reason == "TARGET_JUNCTION"].groupby("row_y").size(),
    }).fillna({"n_marking_undetermined": 0, "n_target_junction": 0}).reset_index()
    k = (per.row_y - ANCHORS[0]) / (ANCHORS[1] - ANCHORS[0])
    per["anchor_index_float"] = k.round(3)
    per["dist_to_nearest_anchor_px"] = np.abs(k - k.round()) * (ANCHORS[1] - ANCHORS[0])
    per["formal_min_n_ok"] = per.eligible_per_trial_min >= C.MIN_ELIGIBLE_PER_TRIAL
    per.to_csv(out / "dense_rows_summary.csv", index=False)

    # anchor rows (native UFLD output rows) in the band
    anc = pd.DataFrame({"anchor_k": np.arange(72), "anchor_y": ANCHORS})
    anc = anc[(anc.anchor_y >= 400) & (anc.anchor_y <= 512)].copy()
    anc["nearest_int_row"] = anc.anchor_y.round().astype(int)
    anc = anc.merge(per, left_on="nearest_int_row", right_on="row_y", how="left")
    anc["range_step_to_next_anchor_m"] = anc.camera_range_median_m.diff(-1).abs()
    anc.to_csv(out / "ufld_anchor_rows.csv", index=False)

    # proposed fixed row per target distance (median camera range closest to target)
    prop = []
    for d in TARGETS_M:
        c = per.dropna(subset=["camera_range_median_m"])
        r = c.iloc[(c.camera_range_median_m - d).abs().argmin()]
        common = None
        prop.append({"target_m": d, "row_y": int(r.row_y), "camera_range_median_m": r.camera_range_median_m,
                     "range_error_m": r.camera_range_median_m - d,
                     "eligible_per_trial_min": int(r.eligible_per_trial_min),
                     "formal_min_n_ok": bool(r.formal_min_n_ok), "m_per_px": r.m_per_px_median,
                     "gt_lane_width_px": r.gt_lane_width_px_median,
                     "anchor_index_float": r.anchor_index_float,
                     "dist_to_nearest_anchor_px": r.dist_to_nearest_anchor_px,
                     "sample_id_range": f"{int(r.sample_id_min)}-{int(r.sample_id_max)}"})
    prop = pd.DataFrame(prop)
    # frames eligible at every proposed row (paired common set), per trial
    sel = el[el.row_y.isin(prop.row_y) & (el.eligible == 1)]
    cnt = sel.groupby(["pose_set", "sample_id"]).row_y.nunique()
    common = cnt[cnt == prop.row_y.nunique()].groupby(level=0).size()
    prop.attrs["common"] = common.to_dict()
    prop.to_csv(out / "proposed_grid.csv", index=False)
    pd.Series(common, name="frames_eligible_at_all_grid_rows").to_csv(out / "proposed_grid_common_frames.csv")

    pd.set_option("display.width", 220, "display.max_rows", 200)
    print(prop.round(3).to_string(index=False))
    print("frames eligible at ALL grid rows, per trial:", common.to_dict())
    print(anc[["anchor_k", "anchor_y", "camera_range_median_m", "range_step_to_next_anchor_m",
               "eligible_per_trial_min", "m_per_px_median"]].round(3).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
