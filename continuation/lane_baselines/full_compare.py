"""Full Section 5 comparison + diagnostics from saved outputs only (scdf env). Frozen L1 metric functions imported
unmodified. Writes results_continuation/lane_baselines/full_eval/ (refuses to overwrite)."""
import hashlib
import gzip
import json
import sys
from pathlib import Path

REPO = Path.home() / "Do_with_collected_data/scdf"
sys.path.insert(0, str(REPO))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from continuation.lane_eval import methods as MT, metrics as M, l1_analyze as LA  # noqa: E402

LB = REPO / "results_continuation/lane_baselines"
OUT = LB / "full_eval"
if OUT.exists():
    raise SystemExit(f"{OUT} exists")
(OUT / "figures").mkdir(parents=True)
fz = json.loads((REPO / "results_continuation/lane_eval/l1/protocol_frozen.json").read_text())
gp = {int(k): v for k, v in fz["grid"]["primary_target_m_to_row"].items()}
gfull = {**gp, **{int(k): v for k, v in fz["grid"]["extra_target_m_to_row"].items()}}
row2m = {v: k for k, v in gfull.items()}
ROWS = fz["grid"]["all_rows"]
common = fz["common_frame_set"]["per_trial"]
SEVS = [0, 15, 30, 45, 60, 75, 90]
MODELS = {"clrnet_r18": "clrnet", "laneatt_r18": "laneatt"}
COL = {"ufld_l1": "#0072B2", "clrnet_r18": "#D55E00", "laneatt_r18": "#009E73", "B1_global_prior": "#777777",
       "B2_map_prior": "#000000"}
res = {}


def content_sha(p):
    data = gzip.open(p).read() if str(p).endswith(".gz") else open(p, "rb").read()
    return hashlib.sha256(data).hexdigest()


# ---------------- 1. determinism (predictions and metrics)
det = {}
for m, d in MODELS.items():
    for f in ("per_frame_grid_predictions.csv", "lanes_all.csv.gz"):
        det[f"{d}:{f}"] = content_sha(LB / d / "infer_full_pass1" / f) == content_sha(LB / d / "infer_full_pass2" / f)
    for f in sorted(p.name for p in (LB / d / "eval_full_pass1").iterdir()):
        det[f"{d}:eval/{f}"] = content_sha(LB / d / "eval_full_pass1" / f) == content_sha(LB / d / "eval_full_pass2" / f)
res["determinism"] = {"all_identical": all(det.values()), "files": det}

# ---------------- 2. main tables (UFLD rows come from the CLRNet evaluation; identical frames)
S = pd.concat([pd.read_csv(LB / "clrnet/eval_full_pass1/summary_common55.csv"),
               pd.read_csv(LB / "laneatt/eval_full_pass1/summary_common55.csv").query("method == 'laneatt_r18'")])
PT = pd.concat([pd.read_csv(LB / "clrnet/eval_full_pass1/per_trial_common55.csv"),
                pd.read_csv(LB / "laneatt/eval_full_pass1/per_trial_common55.csv").query("method == 'laneatt_r18'")])
RR = pd.concat([pd.read_csv(LB / "clrnet/eval_full_pass1/reliable_range.csv"),
                pd.read_csv(LB / "laneatt/eval_full_pass1/reliable_range.csv").query("method == 'laneatt_r18'")])
G = pd.concat([pd.read_csv(LB / "clrnet/eval_full_pass1/clear_gate.csv"),
               pd.read_csv(LB / "laneatt/eval_full_pass1/clear_gate.csv").query("method == 'laneatt_r18'")])
G.to_csv(OUT / "clear_gate_all_models.csv", index=False)
agg = PT.groupby(["method", "target_m", "severity"]).agg(
    availability=("availability", "mean"), availability_min=("availability", "min"), availability_max=("availability", "max"),
    cond_mae_m=("cond_mae_m", "mean"), cond_mae_m_min=("cond_mae_m", "min"), cond_mae_m_max=("cond_mae_m", "max"),
    cond_p90_m=("cond_p90_m", "mean"), correct_tau030=("correct_tau0.3", "mean"), correct_tau030_min=("correct_tau0.3", "min"),
    correct_tau015=("correct_tau0.15", "mean"), geom_valid_rate=("geom_valid_rate", "mean")).reset_index()
agg.to_csv(OUT / "table_fog_distance_all_models.csv", index=False)
RR.to_csv(OUT / "reliable_range_all_models.csv", index=False)
rr_main = RR[(RR.grid == "primary13")].pivot_table(index=["method", "tau_m", "q"], columns="severity",
                                                     values=["D_on_mean_m", "D_trial_min_m", "D_trial_max_m"])
rr_main.to_csv(OUT / "reliable_range_pivot.csv")

# ---------------- 3. per-frame cells for diagnostics
FM = pd.concat([pd.read_csv(LB / "clrnet/eval_full_pass1/per_frame_cells.csv.gz"),
                pd.read_csv(LB / "laneatt/eval_full_pass1/per_frame_cells.csv.gz").query("method == 'laneatt_r18'")])
FM = FM[FM.method != "trivial640"]
el = pd.read_csv(LA.FEAS / "eligibility_dense_rows.csv")
el = el[el.row_y.isin(ROWS) & el.pose_set.str.startswith("trial")].assign(trial=lambda x: x.pose_set.str[-1].astype(int))


def x_at_y(points, y):
    if len(points) < 2:
        return None
    points = sorted(points, key=lambda p: p[1])
    ys = np.asarray([p[1] for p in points], float); xs = np.asarray([p[0] for p in points], float)
    if y < ys.min() or y > ys.max():
        return None
    uy, idx = np.unique(ys, return_index=True)
    return None if len(uy) < 2 else float(np.interp(y, uy, xs[idx]))


def ego(lanes):
    xs = [(i, x_at_y(p, 503)) for i, p in enumerate(lanes)]
    xs = [(i, x) for i, x in xs if x is not None]
    lf = [(i, x) for i, x in xs if x < 640]; rt = [(i, x) for i, x in xs if x > 640]
    return (max(lf, key=lambda a: a[1])[0] if lf else None), (min(rt, key=lambda a: a[1])[0] if rt else None)


# ego confidence and extent (re-derived ego must reproduce the frozen grid predictions exactly)
conf_rows, repro = [], []
for m, d in MODELS.items():
    L = pd.read_csv(LB / d / "infer_full_pass1/lanes_all.csv.gz")
    g = pd.read_csv(LB / d / "infer_full_pass1/per_frame_grid_predictions.csv").query("row_y == 503").set_index(["severity", "trial", "sample_id"])
    for key, fr in L.groupby(["severity", "trial", "sample_id"]):
        lanes = [json.loads(p) for p in fr.points]
        li, ri = ego(lanes)
        lx = x_at_y(lanes[li], 503) if li is not None else None
        ref = g.loc[key, "left_x"]
        repro.append((lx is None and np.isnan(ref)) or (lx is not None and abs(lx - ref) < 1e-9))
        conf_rows.append({"method": m, "severity": key[0], "trial": key[1], "sample_id": key[2], "n_lanes": len(lanes),
                          "left_conf_logit": fr.conf.iloc[li] if li is not None else np.nan,
                          "right_conf_logit": fr.conf.iloc[ri] if ri is not None else np.nan,
                          "left_y_min": min(p[1] for p in lanes[li]) if li is not None else np.nan,
                          "right_y_min": min(p[1] for p in lanes[ri]) if ri is not None else np.nan})
res["ego_rederivation_matches_frozen_grid"] = bool(all(repro))
CF = pd.DataFrame(conf_rows)
u = pd.read_csv(REPO / "results_continuation/monitoring/m0/run_1/scores_lane_model.csv")      # UFLD far p_exist (L1 pass_1)
u = u.assign(method="ufld_l1", ufld_far_pexist=1 - u.lane_pexist_far)
conf_tab = pd.concat([CF.groupby(["method", "severity"]).agg(n_lanes=("n_lanes", "mean"), ego_conf_logit=("left_conf_logit", "median"),
                                                              right_conf_logit=("right_conf_logit", "median"),
                                                              ego_left_y_min=("left_y_min", "median"), ego_right_y_min=("right_y_min", "median")).reset_index(),
                      u.groupby(["method", "severity"]).agg(ufld_far_pexist=("ufld_far_pexist", "median")).reset_index()])
conf_tab.to_csv(OUT / "confidence_extent_by_fog.csv", index=False)

# furthest available grid row per frame (comparable extent for all three models)
av = FM[FM.available == 1].groupby(["method", "severity", "trial", "sample_id"]).row_y.min().rename("furthest_row").reset_index()
av["furthest_m"] = av.furthest_row.map(row2m)
ext = av.groupby(["method", "severity"]).furthest_m.agg(["median", lambda s: (s >= 25).mean()]).rename(columns={"<lambda_0>": "share_reaching_25m"}).reset_index()
ext.to_csv(OUT / "extent_furthest_available_row.csv", index=False)

# ---------------- 4. invariance: shift vs clear at matched poses; GT tracking across poses / lateral variants
inv, trk = [], []
for m, g in FM.groupby("method"):
    g = g.assign(cx=(g.left_x + g.right_x) / 2)
    for y in (410, 444, 503):
        w = g[g.row_y == y].pivot_table(index=["trial", "sample_id"], columns="severity", values=["left_x", "right_x", "cx", "gt_x", "m_per_px"])
        for s in SEVS[1:]:
            dl = (w[("left_x", s)] - w[("left_x", 0)]).abs(); dr = (w[("right_x", s)] - w[("right_x", 0)]).abs()
            inv.append({"method": m, "row_y": y, "target_m": row2m.get(y, 8.9), "severity": s,
                        "median_abs_shift_left_px": dl.median(), "median_abs_shift_right_px": dr.median(),
                        "p90_abs_shift_px": np.nanpercentile(np.r_[dl, dr], 90),
                        "median_abs_shift_m": float(np.nanmedian(np.r_[dl, dr] * np.r_[w[("m_per_px", 0)], w[("m_per_px", 0)]])),
                        "matched_pairs": int(np.isfinite(dl).sum())})
        for s in SEVS:
            h = g[(g.row_y == y) & (g.severity == s) & (g.available == 1)]
            if len(h) > 10:
                b, a = np.polyfit(h.gt_x, h.cx, 1)
                r = np.corrcoef(h.gt_x, h.cx)[0, 1]
                trk.append({"method": m, "row_y": y, "target_m": row2m.get(y, 8.9), "severity": s, "n": len(h),
                            "slope_pred_on_gt": b, "r2": r ** 2, "resid_sd_px": float(np.std(h.cx - (a + b * h.gt_x))),
                            "gt_centre_sd_px": float(h.gt_x.std()),
                            **{f"mean_err_px_trial{t}": float((h[h.trial == t].cx - h[h.trial == t].gt_x).mean()) for t in range(1, 6)}})
INV, TRK = pd.DataFrame(inv), pd.DataFrame(trk)
INV.to_csv(OUT / "invariance_shift_vs_clear.csv", index=False)
TRK.to_csv(OUT / "gt_tracking_regression.csv", index=False)

# ---------------- 5. image-free / near-continuation straight-lane baselines (DIAGNOSTIC)
E = el[(el.eligible == 1) & el.sample_id.between(51, 137)]
base = []
for t in range(1, 6):
    oth = E[E.trial != t]
    glob = oth.groupby("row_y")[["gt_left_x", "gt_right_x"]].mean()
    mp = oth.groupby(["row_y", "sample_id"])[["gt_left_x", "gt_right_x"]].mean()
    tgt = E[E.trial == t]
    for s in SEVS:
        for _, r in tgt.iterrows():
            base.append(("B1_global_prior", s, t, r.sample_id, r.row_y, *glob.loc[r.row_y].values))
            if (r.row_y, r.sample_id) in mp.index:
                base.append(("B2_map_prior", s, t, r.sample_id, r.row_y, *mp.loc[(r.row_y, r.sample_id)].values))
cont = []
for m, g in FM.groupby("method"):
    w = g.pivot_table(index=["severity", "trial", "sample_id"], columns="row_y", values=["left_x", "right_x"])
    for (s, t, sid), r in w.iterrows():
        for y in ROWS:
            xl = xr = np.nan
            if np.isfinite(r.get(("left_x", 503), np.nan)) and np.isfinite(r.get(("left_x", 466), np.nan)):
                xl = r[("left_x", 503)] + (y - 503) * (r[("left_x", 466)] - r[("left_x", 503)]) / (466 - 503)
            if np.isfinite(r.get(("right_x", 503), np.nan)) and np.isfinite(r.get(("right_x", 466), np.nan)):
                xr = r[("right_x", 503)] + (y - 503) * (r[("right_x", 466)] - r[("right_x", 503)]) / (466 - 503)
            cont.append((f"B3_nearcont_{m}", s, t, sid, y, xl, xr))
BP = pd.DataFrame(base + cont, columns=["method", "severity", "trial", "sample_id", "row_y", "left_x", "right_x"])
BP = BP.assign(dataset="final", native_success=1)
elx = pd.read_csv(LA.FEAS / "eligibility_dense_rows.csv")
elx = elx[elx.row_y.isin(ROWS)].copy()
elx["eligible_ego_only"] = elx.get("eligible_ego_only", 0)
elx = elx[elx.sample_id.between(51, 137) | (elx.eligible == 0)]
BF = M.frame_metrics(MT.attach(BP, elx, "eligible"))
BF = BF[(BF.method != "trivial640") & BF.sample_id.between(51, 137)].assign(near_tie=False)
BF["in_common"] = [s in range(common[f"trial_{t}"][0], common[f"trial_{t}"][1] + 1) for t, s in zip(BF.trial, BF.sample_id)]
bpt = BF[BF.in_common & BF.row_y.isin(sorted(set(gfull.values())))].groupby(["method", "row_y", "severity", "trial"]).apply(LA.aggregate, include_groups=False).reset_index()
bpt["target_m"] = bpt.row_y.map(row2m)
bs = bpt.groupby(["method", "target_m", "severity"])[["availability", "cond_mae_m", "correct_tau0.3", "correct_tau0.15", "geom_valid_rate"]].mean().reset_index()
bs.to_csv(OUT / "straight_baselines_table.csv", index=False)

# ---------------- 6. far-masking diagnostic
mk = []
for d in ("clrnet", "laneatt", "ufld"):
    p = LB / f"diagnostics/mask_{d}.csv"
    if not p.exists():
        continue
    x = pd.read_csv(p).assign(dataset="final", native_success=lambda z: z.success)
    x["method"] = d + "_mask" + x.mask_row.astype(str)
    mf = M.frame_metrics(MT.attach(x.drop(columns=["model", "mask_row", "success"]), elx, "eligible"))
    mf = mf[(mf.method != "trivial640") & (mf.severity == 0) & mf.sample_id.between(51, 105)]
    mf = mf.merge(x[["trial"]].drop_duplicates(), on="trial")
    for meth, g in mf.groupby("method"):
        Y = int(meth.split("mask")[-1])
        for y, gg in g.groupby("row_y"):
            if y not in row2m:
                continue
            mk.append({"model": d, "mask_row": Y, "masked_beyond_m": {0: None, 476: 11, 444: 15}[Y], "target_m": row2m[y],
                       "row_hidden": bool(Y and y < Y), "n": len(gg), "availability": gg.available.mean(),
                       "correct_tau030": float(((gg.available == 1) & (gg.geom_valid == 1) & (gg.abs_e_m <= 0.30)).mean()),
                       "cond_mae_m": gg[gg.available == 1].abs_e_m.mean()})
MK = pd.DataFrame(mk)
MK.to_csv(OUT / "far_masking_diagnostic.csv", index=False)

# ---------------- 7. NMS dependency
nm = []
for d in ("clrnet", "laneatt"):
    p = LB / f"diagnostics/nms_log_{d}.csv"
    if p.exists():
        n = pd.read_csv(p)
        nm.append({"model": d, "frames": len(n), "cand_in_median": n.n_in.median(), "cand_in_max": int(n.n_in.max()),
                   "kept_median": n.n_keep.median(), "frames_with_suppression": int((n.n_in > n.n_keep).sum()),
                   "frames_min_rel_margin_lt_1e-3": int((n.min_rel_margin < 1e-3).sum()),
                   "frames_min_rel_margin_lt_1e-5": int((n.min_rel_margin < 1e-5).sum()),
                   "overall_min_rel_margin": float(n.min_rel_margin.min()), "frames_with_tied_scores": int((n.tied_scores > 0).sum())})
pd.DataFrame(nm).to_csv(OUT / "nms_dependency.csv", index=False)
res["nms"] = nm

# ---------------- 8. figures
fig, axs = plt.subplots(2, 7, figsize=(24, 7), sharey="row")
for j, s in enumerate(SEVS):
    for m in ("ufld_l1", "clrnet_r18", "laneatt_r18"):
        g = agg[(agg.method == m) & (agg.severity == s)].sort_values("target_m")
        axs[0, j].plot(g.target_m, g.availability, "o-", color=COL[m], label=m, ms=3)
        axs[0, j].fill_between(g.target_m, g.availability_min, g.availability_max, color=COL[m], alpha=0.15)
        axs[1, j].plot(g.target_m, g.cond_mae_m * 100, "o-", color=COL[m], ms=3)
        axs[1, j].fill_between(g.target_m, g.cond_mae_m_min * 100, g.cond_mae_m_max * 100, color=COL[m], alpha=0.15)
    for m in ("B1_global_prior", "B2_map_prior"):
        g = bs[(bs.method == m) & (bs.severity == s)].sort_values("target_m")
        axs[1, j].plot(g.target_m, g.cond_mae_m * 100, "--", color=COL[m], lw=1, label=m + " (diag.)")
    axs[0, j].set_title(f"fog {s}"); axs[1, j].set_xlabel("distance (m)")
axs[0, 0].set_ylabel("availability (= corridor-correct, tau 0.30)"); axs[1, 0].set_ylabel("conditional centre error (cm)")
axs[0, 0].legend(fontsize=7); axs[1, 0].legend(fontsize=6)
fig.suptitle("Lane baselines on 35 recordings (common 55 frames/trial; band = min-max over 5 lateral trials)")
fig.tight_layout(); fig.savefig(OUT / "figures/availability_error_by_distance.png", dpi=90); fig.savefig(OUT / "figures/availability_error_by_distance.pdf")

fig, axs = plt.subplots(1, 3, figsize=(18, 4.5))
r9 = RR[(RR.grid == "primary13") & (RR.tau_m == 0.3) & (RR.q == 0.9)]
for k, m in enumerate(("ufld_l1", "clrnet_r18", "laneatt_r18")):
    g = r9[r9.method == m].sort_values("severity")
    axs[0].errorbar(np.arange(7) + (k - 1) * 0.25, g.D_on_mean_m, yerr=[g.D_on_mean_m - g.D_trial_min_m, g.D_trial_max_m - g.D_on_mean_m],
                    fmt="o", color=COL[m], label=m, capsize=3)
    gi = INV[(INV.method == m) & (INV.row_y == 410)].sort_values("severity")
    axs[1].plot(gi.severity, gi.median_abs_shift_left_px, "o-", color=COL[m], label=m)
    ge = ext[ext.method == m].sort_values("severity")
    axs[2].plot(ge.severity, ge.share_reaching_25m, "o-", color=COL[m], label=m)
axs[0].set_xticks(range(7)); axs[0].set_xticklabels(SEVS); axs[0].set_ylabel("reliable range (m), q 0.9, tau 0.30"); axs[0].set_xlabel("fog")
axs[0].set_title("Reliable range (25 m = grid ceiling; bars = trial min-max)")
axs[1].set_title("Median |x(fog) - x(clear)| at 25 m row, matched poses"); axs[1].set_ylabel("px"); axs[1].set_xlabel("fog")
axs[2].set_title("Share of frames with output at the 25 m row"); axs[2].set_xlabel("fog")
for a in axs:
    a.grid(alpha=0.3); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "figures/reliable_range_invariance_extent.png", dpi=95); fig.savefig(OUT / "figures/reliable_range_invariance_extent.pdf")

fig, axs = plt.subplots(2, 3, figsize=(16, 9))
for k, m in enumerate(("ufld_l1", "clrnet_r18", "laneatt_r18")):
    for i, s in enumerate((0, 90)):
        h = FM[(FM.method == m) & (FM.row_y == 410) & (FM.severity == s) & (FM.available == 1)]
        axs[i, k].scatter(h.gt_x, (h.left_x + h.right_x) / 2, s=6, c=h.trial, cmap="viridis")
        lo, hi = h.gt_x.min() - 5, h.gt_x.max() + 5
        axs[i, k].plot([lo, hi], [lo, hi], "k--", lw=0.8)
        axs[i, k].set_title(f"{m}, fog {s}, 25 m row (colour = lateral trial)", fontsize=9)
        axs[i, k].set_xlabel("GT centre x (px)"); axs[i, k].set_ylabel("predicted centre x (px)")
fig.tight_layout(); fig.savefig(OUT / "figures/gt_tracking_25m.png", dpi=90)

if len(MK):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    hid = MK[MK.row_hidden | (MK.mask_row == 0)]
    for k, (key, g) in enumerate(hid.groupby(["model", "mask_row"])):
        g = g.sort_values("target_m")
        ax.plot(g.target_m, g.correct_tau030, "o-" if key[1] == 0 else ("s--" if key[1] == 476 else "^:"),
                color={"ufld": COL["ufld_l1"], "clrnet": COL["clrnet_r18"], "laneatt": COL["laneatt_r18"]}[key[0]],
                label=f"{key[0]} mask beyond {'none' if key[1] == 0 else ('11 m' if key[1] == 476 else '15 m')}")
    ax.set_xlabel("distance (m) (only rows hidden by the mask, plus unmasked control)"); ax.set_ylabel("corridor-correct (tau 0.30)")
    ax.set_title("Far-masking diagnostic, clear trials 1-5: is far output supported by far image content?")
    ax.legend(fontsize=7, ncol=3); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "figures/far_masking.png", dpi=95)

(OUT / "summary.json").write_text(json.dumps(res, indent=1, default=str))
print(json.dumps(res, indent=1, default=str)[:3000])
