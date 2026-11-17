#!/usr/bin/env python3
"""Full L1 analysis (CSV only; run in the scdf env, which has matplotlib).

Reads l1/protocol_frozen.json and l1/inference/pass_{1,2}; writes l1/analysis/ (refuses to overwrite).
Usage (repo root): python -m continuation.lane_eval.l1_analyze
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import methods as MT
from . import metrics as M

REPO = Path(__file__).resolve().parents[2]
L1 = REPO / "results_continuation" / "lane_eval" / "l1"
FEAS = REPO / "results_continuation" / "lane_eval" / "l1_feasibility"
V1 = REPO / "results_continuation" / "lane_eval" / "v1"
REVAL = REPO / "results_continuation" / "lane_eval" / "l1_revalidation"
SEVS = [0, 15, 30, 45, 60, 75, 90]
TAUS = (0.15, 0.30, 0.50)
QS = (0.80, 0.90, 0.95)
ANCHOR0, ANCHOR_STEP = 0.42 * 720, (1.0 - 0.42) * 720 / 71
NT_MARGIN, NT_P, NT_VC = 0.01, 0.01, (36, 37)


def cell(df, c, d=3):
    return df[f"{c}_mean"].round(d).astype(str) + " [" + df[f"{c}_min"].round(d).astype(str) + "-" + df[f"{c}_max"].round(d).astype(str) + "]"


def near_tie_flags(pred: pd.DataFrame, anchors: pd.DataFrame) -> pd.DataFrame:
    key = ["severity", "trial", "sample_id"]
    a = anchors.sort_values(key + ["lane", "anchor_k"])
    frames = a[key].drop_duplicates().reset_index(drop=True)
    nf = len(frames)
    shp = (nf, 4, 72)
    margin = a.margin.to_numpy().reshape(shp)
    pex = a.p_exist.to_numpy().reshape(shp)
    vc = a.lane_valid_count.to_numpy().reshape(shp)[:, :, 0]
    fidx = pd.Series(np.arange(nf), index=pd.MultiIndex.from_frame(frames))
    p = pred.copy()
    p["fi"] = fidx.loc[list(zip(p.severity, p.trial, p.sample_id))].to_numpy()
    ka = np.floor((p.row_y.to_numpy() - ANCHOR0) / ANCHOR_STEP).astype(int)
    kb = np.minimum(ka + 1, 71)
    ka = np.clip(ka, 0, 71)
    for side, lane in (("left", 1), ("right", 2)):
        m = np.minimum(margin[p.fi, lane, ka], margin[p.fi, lane, kb]) < NT_MARGIN
        ya, yb = ANCHOR0 + ka * ANCHOR_STEP, ANCHOR0 + kb * ANCHOR_STEP
        e = ((np.abs(pex[p.fi, lane, ka] - 0.5) < NT_P) & (np.abs(ya - p.row_y) <= ANCHOR_STEP + 1e-6)) | \
            ((np.abs(pex[p.fi, lane, kb] - 0.5) < NT_P) & (np.abs(yb - p.row_y) <= ANCHOR_STEP + 1e-6))
        v = np.isin(vc[p.fi, lane], NT_VC)
        p[f"nt_{side}_margin"], p[f"nt_{side}_exist"], p[f"nt_{side}_validcount"] = m, e, v
        p[f"nt_{side}"] = m | e | v
    p["near_tie"] = p.nt_left | p.nt_right
    return p.drop(columns="fi")


def aggregate(g: pd.DataFrame) -> pd.Series:
    s = M.aggregate(g)
    av = g[g.available == 1]
    out = {k: s[k] for k in ("n_eligible", "n_available", "availability", "fail_none", "fail_left_only",
                             "fail_right_only", "fail_out_of_image", "fail_crossed", "fail_not_run",
                             "cond_mae_px", "cond_median_px", "cond_p90_px", "cond_bias_px", "cond_mae_m",
                             "cond_median_m", "cond_p90_m", "width_mae_px", "geom_valid_rate", "camera_range_m_mean")}
    for t in TAUS:
        out[f"correct_tau{t:g}"] = float(((g.available == 1) & (g.geom_valid == 1) & (g.abs_e_m <= t)).mean())
    out["near_tie_rate"] = float(g.near_tie.mean())
    out["near_tie_rate_available"] = float(av.near_tie.mean()) if len(av) else np.nan
    return pd.Series(out)


def reliable(rates: pd.DataFrame, rows_by_dist: dict, col: str, q: float) -> float:
    d_ok = 0.0
    for d in sorted(rows_by_dist):
        r = rates.get(rows_by_dist[d], np.nan)
        if not (r >= q - 1e-12):
            break
        d_ok = float(d)
    return d_ok


def main() -> None:
    fz = json.loads((L1 / "protocol_frozen.json").read_text())
    out = L1 / "analysis"
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir()
    (out / "figures").mkdir()
    gp = {int(k): v for k, v in fz["grid"]["primary_target_m_to_row"].items()}
    gx = {int(k): v for k, v in fz["grid"]["extra_target_m_to_row"].items()}
    gfull = {**gp, **gx}
    rows_all = fz["grid"]["all_rows"]
    row2m = {v: k for k, v in gfull.items()}
    common = {k: v for k, v in fz["common_frame_set"]["per_trial"].items()}
    val = {}

    p1 = pd.read_csv(L1 / "inference/pass_1/per_frame_grid_predictions.csv")
    p2 = pd.read_csv(L1 / "inference/pass_2/per_frame_grid_predictions.csv")
    # ------------------------------------------------ completeness + determinism
    val["completeness"] = {"frames_pass1": int(p1[["severity", "trial", "sample_id"]].drop_duplicates().shape[0]),
                           "cells_pass1": len(p1), "expected_cells": 3045 * len(rows_all),
                           "rows": sorted(int(r) for r in p1.row_y.unique()) == sorted(rows_all)}
    s1 = pd.read_csv(L1 / "inference/pass_1/logits_sha256.csv")
    s2 = pd.read_csv(L1 / "inference/pass_2/logits_sha256.csv")
    k = ["severity", "trial", "sample_id", "row_y"]
    a1, a2 = p1.sort_values(k).reset_index(drop=True), p2.sort_values(k).reset_index(drop=True)
    an1 = pd.read_csv(L1 / "inference/pass_1/anchors_all_lanes.csv.gz")
    an2 = pd.read_csv(L1 / "inference/pass_2/anchors_all_lanes.csv.gz")
    val["determinism"] = {"logits_sha_identical": bool(s1.equals(s2)),
                          "decoded_identical": bool(a1.equals(a2)), "anchor_tables_identical": bool(an1.equals(an2)),
                          "anchor_rows": len(an1)}
    rv = pd.read_csv(REVAL / "runs/run_1/per_frame_rows.csv")
    rv = rv[rv.sample_id.between(51, 137) & rv.row_y.isin([504, 410])]
    ov = rv.merge(p1, on=["severity", "trial", "sample_id", "row_y"], suffixes=("_rv", "_l1"))
    same = lambda a, b: bool(((ov[a] == ov[b]) | (ov[a].isna() & ov[b].isna())).all())
    val["overlap_with_revalidation_run1"] = {"cells": len(ov), "identical": same("left_x_rv", "left_x_l1") and
                                             same("right_x_rv", "right_x_l1") and same("success_rv", "success_l1")}

    # ------------------------------------------------ metrics
    el = pd.read_csv(FEAS / "eligibility_dense_rows.csv")
    el = el[el.row_y.isin(rows_all)].copy()
    if "eligible_ego_only" not in el:
        el["eligible_ego_only"] = 0
    el = el[el.sample_id.between(51, 137) | (el.eligible == 0)]
    pred = pd.DataFrame({"dataset": "final", "method": "ufld_l1", "severity": p1.severity, "trial": p1.trial,
                         "sample_id": p1.sample_id, "row_y": p1.row_y, "left_x": p1.left_x, "right_x": p1.right_x,
                         "native_success": p1.success})
    fm = M.frame_metrics(MT.attach(pred, el, "eligible"))
    fm = fm[fm.method == "ufld_l1"].copy()
    fm = fm[fm.sample_id.between(51, 137)]
    val["completeness"]["eligible_cells_not_run"] = int((fm.run != 1).sum())
    fm = near_tie_flags(fm, an1)
    fm["target_m"] = fm.row_y.map(row2m)
    fm["in_common"] = [s in range(common[f"trial_{t}"][0], common[f"trial_{t}"][1] + 1) for t, s in zip(fm.trial, fm.sample_id)]
    # paired consistency: same eligible frames at every severity
    ne = fm.groupby(["trial", "row_y", "severity"]).size().unstack()
    gtc = fm.groupby(["trial", "row_y", "sample_id"]).gt_x.nunique()
    val["paired_consistency"] = {"eligible_counts_equal_across_severity": bool((ne.nunique(axis=1) == 1).all()),
                                 "gt_identical_across_severity": bool((gtc == 1).all()),
                                 "common_frames_per_trial": {t: v[2] for t, v in common.items()}}
    fm.to_csv(out / "per_frame_cells.csv.gz", index=False)

    grid_rows = sorted(set(gfull.values()))
    frames_sets = {"common55": fm[fm.in_common & fm.row_y.isin(grid_rows)], "all_eligible": fm}
    pts, sums = {}, {}
    for name, d in frames_sets.items():
        pt = d.groupby(["row_y", "severity", "trial"]).apply(aggregate).reset_index()
        pt["target_m"] = pt.row_y.map(row2m)
        pts[name] = pt
        num = [c for c in pt.columns if c not in ("row_y", "severity", "trial", "target_m")]
        g = pt.groupby(["row_y", "severity"])[num]
        s = g.mean().add_suffix("_mean").join(g.min().add_suffix("_min")).join(g.max().add_suffix("_max")).reset_index()
        s["target_m"] = s.row_y.map(row2m)
        sums[name] = s
        pt.to_csv(out / f"per_trial_{name}.csv", index=False)
        s.to_csv(out / f"summary_{name}.csv", index=False)

    # ------------------------------------------------ reliable range
    rr = []
    for fs in ("common55", "all_eligible"):
        pt, s = pts[fs], sums[fs]
        for gname, grid in (("primary13", gp), ("full17", gfull)):
            for tau in TAUS:
                col = f"correct_tau{tau:g}"
                for q in QS:
                    for sev in SEVS:
                        m = s[s.severity == sev].set_index("row_y")[f"{col}_mean"]
                        per = [reliable(pt[(pt.severity == sev) & (pt.trial == t)].set_index("row_y")[col], grid, col, q)
                               for t in range(1, 6)]
                        rr.append({"frame_set": fs, "grid": gname, "tau_m": tau, "q": q, "severity": sev,
                                   "D_on_mean_m": reliable(m, grid, col, q), "D_trial_min_m": min(per),
                                   "D_trial_max_m": max(per), "D_trials": per})
    rr = pd.DataFrame(rr)
    rr.to_csv(out / "reliable_range.csv", index=False)

    # ------------------------------------------------ v1 comparison at 504 and 410 (same frames)
    v1f = pd.read_csv(V1 / "metrics/per_frame_primary.csv")
    v1f = v1f[(v1f.dataset == "final") & (v1f.method == "ufld") & v1f.row_y.isin([504, 410])]
    v1f = v1f[v1f.sample_id.between(51, 137)]
    c = v1f.merge(fm, on=["severity", "trial", "sample_id", "row_y"], suffixes=("_v1", "_l1"))
    c["flag_mismatch"] = c.available_v1 != c.available_l1
    for sd in ("left_x", "right_x"):
        c[f"{sd}_nan_mismatch"] = c[f"{sd}_v1"].isna() != c[f"{sd}_l1"].isna()
        c[f"{sd}_diff"] = (c[f"{sd}_v1"] - c[f"{sd}_l1"]).abs()
    diffs = np.r_[c.left_x_diff.dropna(), c.right_x_diff.dropna()]
    outl = c[c.flag_mismatch | c.left_x_nan_mismatch | c.right_x_nan_mismatch | (c.left_x_diff > 0.5) | (c.right_x_diff > 0.5)]
    cell_cmp = {"cells": len(c), "v1_frames_at_504_outside_51_137": int(((pd.read_csv(V1 / "metrics/per_frame_primary.csv")
                                                                         .query("dataset=='final' and method=='ufld' and row_y==504")).sample_id > 137).sum()),
                "availability_flag_mismatches": int(c.flag_mismatch.sum()),
                "nan_mismatches": int(c.left_x_nan_mismatch.sum() + c.right_x_nan_mismatch.sum()),
                "coord_boundaries": int(len(diffs)), "coord_median_px": float(np.median(diffs)),
                "coord_p99_px": float(np.percentile(diffs, 99)), "coord_max_px": float(diffs.max()),
                "coord_over_0p5": int((diffs > 0.5).sum()), "outlier_cells": int(len(outl)),
                "outlier_cells_with_recorded_near_tie": int(outl.near_tie.sum())}
    outl.to_csv(out / "v1_comparison_outlier_cells.csv", index=False)
    vcmp = []
    for (row, sev, t), g in c.groupby(["row_y", "severity", "trial"]):
        av1, avl = g[g.available_v1 == 1], g[g.available_l1 == 1]
        vcmp.append({"row_y": row, "severity": sev, "trial": t, "n": len(g),
                     "avail_v1": g.available_v1.mean(), "avail_l1": g.available_l1.mean(),
                     "cond_mae_px_v1": av1.abs_e_px_v1.mean(), "cond_mae_px_l1": avl.abs_e_px_l1.mean(),
                     "cond_mae_m_v1": av1.abs_e_m_v1.mean(), "cond_mae_m_l1": avl.abs_e_m_l1.mean()})
    vcmp = pd.DataFrame(vcmp)
    vcmp.to_csv(out / "v1_comparison_per_trial.csv", index=False)
    vsum = vcmp.drop(columns="trial").groupby(["row_y", "severity"]).mean().reset_index()
    vsum["avail_diff"] = vsum.avail_l1 - vsum.avail_v1
    vsum["cond_mae_px_diff"] = vsum.cond_mae_px_l1 - vsum.cond_mae_px_v1
    vsum["cond_mae_cm_diff"] = 100 * (vsum.cond_mae_m_l1 - vsum.cond_mae_m_v1)
    vsum.to_csv(out / "v1_comparison_summary.csv", index=False)
    val["v1_comparison_cells"] = cell_cmp

    # ------------------------------------------------ anomaly scan (reported, not auto-fixed)
    s = sums["common55"]
    anomalies = []
    for sev in SEVS:
        x = s[s.severity == sev].sort_values("target_m")
        inc = x[x.availability_mean.diff() > 0.02]
        for _, r in inc.iterrows():
            anomalies.append({"type": "availability increases with distance", "severity": sev, "target_m": r.target_m,
                              "value": round(r.availability_mean, 3)})
    for d in sorted(gfull):
        x = s[s.target_m == d].set_index("severity").availability_mean
        for a_, b_ in zip(SEVS[:-1], SEVS[1:]):
            if x[b_] - x[a_] > 0.05:
                anomalies.append({"type": "availability increases with fog (> 5 pp)", "severity": f"{a_}->{b_}",
                                  "target_m": d, "value": round(x[b_] - x[a_], 3)})
    big = fm[(fm.available == 1) & (fm.abs_e_m > 0.3)]
    anomalies.append({"type": "available outputs with |centre error| > 0.30 m", "severity": "all", "target_m": "all",
                      "value": int(len(big))})
    anomalies.append({"type": "available but geometrically invalid", "severity": "all", "target_m": "all",
                      "value": int(((fm.available == 1) & (fm.geom_valid == 0)).sum())})
    pd.DataFrame(anomalies).to_csv(out / "anomaly_scan.csv", index=False)
    val["anomaly_count"] = len(anomalies)
    val["ALL_VALIDATION_OK"] = bool(val["completeness"]["cells_pass1"] == val["completeness"]["expected_cells"]
                                    and val["completeness"]["rows"] and val["completeness"]["eligible_cells_not_run"] == 0
                                    and all(val["determinism"][k] for k in ("logits_sha_identical", "decoded_identical", "anchor_tables_identical"))
                                    and val["overlap_with_revalidation_run1"]["identical"]
                                    and val["paired_consistency"]["eligible_counts_equal_across_severity"]
                                    and val["paired_consistency"]["gt_identical_across_severity"])
    (out / "validation.json").write_text(json.dumps(val, indent=1, default=str))
    print(json.dumps(val, indent=1, default=str))
    figures(sums["common55"], rr, gp, out / "figures")


# ------------------------------------------------------------------ figures
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUES = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf",
         "#1c5cab", "#184f95", "#104281", "#0d366b"]
CAT = ["#2a78d6", "#eb6834", "#1baf7a"]


def _lum(hexc):
    r, g, b = (int(hexc[i:i + 2], 16) / 255 for i in (1, 3, 5))
    f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def heatmap(s, col, gp, title, fmt, path, vmin, vmax, unit=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    cmap = LinearSegmentedColormap.from_list("seqblue", BLUES)
    dists = sorted(gp)
    mat = np.array([[float(s[(s.severity == sev) & (s.row_y == gp[d])][col].iloc[0]) for d in dists] for sev in SEVS])
    data = pd.DataFrame(mat, index=[f"Fog{v}" if v else "Clear" for v in SEVS], columns=[f"{d} m" for d in dists])
    data.to_csv(path.with_suffix(".csv"))
    fig, ax = plt.subplots(figsize=(10.5, 4.2), dpi=200)
    fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
    norm = (np.clip(mat, vmin, vmax) - vmin) / (vmax - vmin)
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            colr = to_hex(cmap(norm[i, j]))
            ax.text(j, i, fmt(mat[i, j]), ha="center", va="center", fontsize=7.5,
                    color=INK if _lum(colr) > 0.35 else "#ffffff")
    ax.set_xticks(range(len(dists)), [f"{d}" for d in dists], color=INK2, fontsize=8)
    ax.set_yticks(range(len(SEVS)), data.index, color=INK2, fontsize=8)
    ax.set_xlabel("Look-ahead distance (m, camera range at the grid row)", color=INK2, fontsize=8.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-.5, len(dists)), minor=True); ax.set_yticks(np.arange(-.5, len(SEVS)), minor=True)
    ax.grid(which="minor", color=SURF, linewidth=2); ax.tick_params(which="minor", length=0)
    ax.set_title(title, loc="left", color=INK, fontsize=10, pad=10)
    fig.text(0.01, 0.01, f"UFLD-v2, 35 recordings, common 55 frames per trial; mean of 5 trials{unit}. "
             "Values in cells; table: same-name CSV.", color=MUTED, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path.with_suffix(".png"), facecolor=SURF); fig.savefig(path.with_suffix(".pdf"), facecolor=SURF)
    plt.close(fig)


def figures(s, rr, gp, d: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    heatmap(s, "availability_mean", gp, "Lane output availability by distance and fog", lambda v: f"{100*v:.0f}",
            d / "availability_heatmap", 0, 1, " (%)")
    heatmap(s, "correct_tau0.3_mean", gp, "Correct lane output (available, valid geometry, centre error <= 0.30 m)",
            lambda v: f"{100*v:.0f}", d / "correctness_tau0p3_heatmap", 0, 1, " (%)")
    heatmap(s, "cond_mae_m_mean", gp, "Conditional centre error on available outputs (cm)", lambda v: f"{100*v:.1f}",
            d / "conditional_error_cm_heatmap", 0.0, float(np.nanmax(s.cond_mae_m_mean)), " (cm)")
    heatmap(s, "near_tie_rate_mean", gp, "Decoder near-tie rate (share of eligible cells)", lambda v: f"{100*v:.1f}",
            d / "near_tie_rate_heatmap", 0.0, max(0.05, float(np.nanmax(s.near_tie_rate_mean))), " (%)")
    x = rr[(rr.frame_set == "common55") & (rr.grid == "primary13") & (rr.tau_m == 0.30)]
    x[["q", "severity", "D_on_mean_m", "D_trial_min_m", "D_trial_max_m"]].to_csv(d / "reliable_range_plot.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=200)
    fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
    offs = {0.80: -2.0, 0.90: 0.0, 0.95: 2.0}
    for ci, q in enumerate(QS):
        g = x[x.q == q].sort_values("severity")
        xs = g.severity + offs[q]
        ax.vlines(xs, g.D_trial_min_m, g.D_trial_max_m, color=CAT[ci], linewidth=2, alpha=0.5)
        ax.plot(xs, g.D_on_mean_m, "o", color=CAT[ci], markersize=7, markeredgecolor=SURF, markeredgewidth=2,
                label=f"q = {q:.2f}" + (" (primary)" if q == 0.90 else ""))
    ax.set_xticks(SEVS, ["Clear"] + [f"Fog{v}" for v in SEVS[1:]], color=INK2, fontsize=8)
    ax.set_yticks([0, 5, 9, 13, 17, 21, 25], ["0", "5", "9", "13", "17", "21", "25"], color=INK2)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.set_ylim(0, 26.5)
    ax.set_ylabel("Reliable lane range (m)", color=INK2, fontsize=8.5)
    ax.grid(axis="y", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower left")
    ax.set_title("Reliable lane range: correctness >= q continuously from 9 m (tau = 0.30 m)", loc="left", color=INK, fontsize=10)
    fig.text(0.01, 0.01, "Dot: on trial-mean rates; bar: min-max over the 5 trials. Primary 13-row grid; 0 m = fails at 9 m.",
             color=MUTED, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(d / "reliable_range.png", facecolor=SURF); fig.savefig(d / "reliable_range.pdf", facecolor=SURF)
    plt.close(fig)


def figures_only() -> None:
    fz = json.loads((L1 / "protocol_frozen.json").read_text())
    gp = {int(k): v for k, v in fz["grid"]["primary_target_m_to_row"].items()}
    d = L1 / "analysis" / "figures"
    if d.exists():
        raise SystemExit(f"{d} exists")
    d.mkdir()
    figures(pd.read_csv(L1 / "analysis/summary_common55.csv"), pd.read_csv(L1 / "analysis/reliable_range.csv"), gp, d)


if __name__ == "__main__":
    import sys
    figures_only() if "--figures-only" in sys.argv else main()
