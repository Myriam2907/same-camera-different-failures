"""POST-HOC, EXPLORATORY. Compare Town07-included vs Town07-excluded evaluate outputs (both from the frozen,
unmodified cmd_evaluate). Reads m1_lane_posthoc/<variant>/analysis/run_1 and the frozen label table; writes
m1_lane_posthoc/comparison/. Prints compact tables for the report."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.home() / "Do_with_collected_data/scdf"
SRC = REPO / "results_continuation/m1_lane"
PH = REPO / "results_continuation/m1_lane_posthoc"
OUT = PH / "comparison"
OUT.mkdir(parents=True, exist_ok=True)
V = ["town07_included", "town07_excluded"]
IMG = ["img_contrast", "img_darkchannel", "img_specdist", "img_brightness_absz"]
DEC = ["lane_pexist_far", "lane_margin_far"]
CONS = ["lane_width_instability"]
REF = ["fog_oracle", "distance_oracle", "random"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)


def A(v, n):
    p = PH / v / "analysis/run_1" / n
    return pd.read_csv(p) if p.stat().st_size > 1 else pd.DataFrame()


def show(title, df, fn=None, d=3):
    print(f"\n### {title}\n" + df.round(d).to_string(index=False))
    if fn:
        df.to_csv(OUT / fn, index=False)


L = pd.read_csv(SRC / "validation/labels_eligible_cells.csv.gz")
L = L[(L.session == 1) & (L.role == "evaluation")]

# ---- 1. lane summary (same definitions as frozen plan)
rows = []
for v in V:
    E = L if v == V[0] else L[L.route != "E12_Town07"]
    for key, g in [("all", E)] + [(f"fog{f}", x) for f, x in E.groupby("fog")] + [(f"{t}m", x) for t, x in E.groupby("target_m")]:
        av = g[(g.available == 1) & (g.geom_valid == 1)]
        f_ = g[g.fail == 1]
        rows.append({"variant": v, "slice": key, "n": len(g), "availability": g.available.mean(), "prevalence": g.fail.mean(),
                     "err_median_m": av.err_m.median(), "err_p90_m": av.err_m.quantile(.9),
                     "H1_missing_share": (f_.available == 0).mean() if len(f_) else np.nan})
show("Lane summary, evaluation routes, session 1", pd.DataFrame(rows), "lane_summary.csv")

# ---- 2. per route prevalence (pooled fog x distance) + per fog
pr = L.groupby(["town", "route"]).agg(n=("fail", "size"), n_fail=("fail", "sum"), availability=("available", "mean")).reset_index()
pr["prevalence"] = pr.n_fail / pr.n
pf = L.pivot_table(index="route", columns="fog", values="fail", aggfunc="mean")
pf.columns = [f"prev_fog{c}" for c in pf.columns]
show("Per-route failure prevalence (eval, pooled) and by fog", pr.merge(pf.reset_index(), on="route"), "prevalence_per_route.csv")

# ---- 3. fog x distance prevalence with route-bootstrap CI, both variants
lp = []
for v in V:
    p = A(v, "lane_performance.csv"); p = p[p.role == "evaluation"]
    p["cell"] = p.apply(lambda r: f"{r.prevalence:.3f} [{r.prev_ci_lo:.3f},{r.prev_ci_hi:.3f}]", axis=1)
    lp.append(p.pivot(index="target_m", columns="fog", values="cell").assign(variant=v))
show("Failure prevalence fog x distance (eval) [route-bootstrap 95% CI]", pd.concat(lp).reset_index(), "prevalence_fog_distance.csv")

# ---- 4. reliable range
rr = []
for v in V:
    r = A(v, "reliable_range.csv"); r = r[r.role == "evaluation"]
    rr.append(r.pivot(index="route", columns="fog", values="reliable_range_m").assign(variant=v))
show("Reliable range (m) per evaluation route x fog", pd.concat(rr).reset_index(), "reliable_range.csv")

# ---- 5. supported strata
sup = []
for v in V:
    M = A(v, "metrics.csv")
    s = M.drop_duplicates(["stratum", "key"])[["stratum", "key", "n", "n_fail", "prevalence", "routes_with_fail", "towns_with_fail", "supported"]]
    sup.append(s.assign(variant=v))
SU = pd.concat(sup)
w = SU.pivot_table(index=["stratum", "key"], columns="variant", values=["supported", "n_fail"], aggfunc="first")
w.columns = [f"{a}_{b}" for a, b in w.columns]
w = w.reset_index()
show("Support status per stratum", w, "support_by_stratum.csv")

# ---- 6. monitor metrics: AUROC/AUPRC with CI in pooled + secondary strata
mm = []
for v in V:
    M, B = A(v, "metrics.csv"), A(v, "bootstrap_ci.csv")
    X = M.merge(B[["stratum", "key", "monitor", "auroc_ci_lo", "auroc_ci_hi", "auprc_ci_lo", "auprc_ci_hi", "prevalence_ci_lo", "prevalence_ci_hi"]],
                on=["stratum", "key", "monitor"], how="left")
    mm.append(X.assign(variant=v))
MM = pd.concat(mm)
MM.to_csv(OUT / "metrics_with_ci_both.csv", index=False)
for key in ["all|all"] + [f"all|{t}" for t in (9, 15, 21, 25)]:
    t = MM[(MM.key == key) & MM.monitor.notna()][["variant", "monitor", "family", "supported", "n_fail", "prevalence", "auroc", "auroc_ci_lo", "auroc_ci_hi", "auprc", "auprc_ci_lo", "auprc_ci_hi"]]
    show(f"Monitor metrics stratum {key}", t)

# ---- 7. within fog x distance strata (oracles ~uninformative there): image-only vs references
pdiff = []
for v in V:
    D = A(v, "paired_differences.csv")
    pdiff.append(D.assign(variant=v))
PD = pd.concat(pdiff)
PD.to_csv(OUT / "paired_differences_both.csv", index=False)
fx = PD[PD.stratum == "fog_x_distance"]
summ = fx.groupby(["variant", "monitor", "reference"]).apply(lambda g: pd.Series({
    "supported_strata": len(g), "median_d_auroc": g.d_auroc.median(),
    "ci_above_0": int((g.d_auroc_ci_lo > 0).sum()), "ci_below_0": int((g.d_auroc_ci_hi < 0).sum())}), include_groups=False).reset_index()
show("fog x distance strata: paired dAUROC vs references (count of strata with CI excluding 0)",
     summ[summ.reference.isin(["random", "distance_oracle"])], "fogxdist_paired_summary.csv")
fxm = MM[(MM.stratum == "fog_x_distance") & MM.supported & MM.monitor.notna()]
fxs = fxm.groupby(["variant", "monitor"]).agg(strata=("key", "size"), auroc_median=("auroc", "median"), auroc_min=("auroc", "min"),
                                             auroc_max=("auroc", "max"), ci_lo_gt_05=("auroc_ci_lo", lambda s: int((s > 0.5).sum())),
                                             auprc_minus_prev_median=("auprc_minus_prevalence", "median")).reset_index()
show("fog x distance supported strata: AUROC distribution per monitor", fxs, "fogxdist_auroc_summary.csv")
pooled_d = PD[(PD.key == "all|all")][["variant", "monitor", "reference", "d_auroc", "d_auroc_ci_lo", "d_auroc_ci_hi", "d_auprc", "d_auprc_ci_lo", "d_auprc_ci_hi"]]
show("Pooled paired differences vs references", pooled_d[pooled_d.monitor.isin(IMG + DEC + CONS)], "pooled_paired_differences.csv")

# ---- 8. risk coverage pooled
rc = pd.concat([A(v, "risk_coverage.csv").assign(variant=v) for v in V])
show("Risk-coverage, pooled", rc[rc.key == "all|all"][["variant", "monitor", "aurc", "aurc_oracle", "excess_aurc", "risk_at_80", "risk_at_90", "risk_at_95", "risk_full"]], "risk_coverage_pooled.csv", 4)

# ---- 9. alerts: H3 clear-weather alert inflation and cell-level recall/FAR at alpha 0.05
h3 = pd.concat([A(v, "h3_clear_alert_inflation.csv").assign(variant=v) for v in V])
show("H3 clear-weather alert rate on evaluation routes (threshold from calibration clear frames)", h3[h3.alpha == 0.05], "h3_alpha005.csv", 4)
ac = pd.concat([A(v, "alerts_cell_level.csv").assign(variant=v) for v in V])
ac = ac[ac.alpha == 0.05]
acf = ac.groupby(["variant", "monitor", "fog"]).agg(n=("n", "sum"), n_fail=("n_fail", "sum"), alerts=("alerts", "sum"), tp=("true_alerts", "sum"), fp=("false_alerts", "sum")).reset_index()
acf["recall"] = acf.tp / acf.n_fail.replace(0, np.nan); acf["false_alert_rate"] = acf.fp / (acf.n - acf.n_fail); acf["alert_rate"] = acf.alerts / acf.n
show("Cell-level alerts alpha=0.05 per fog (distances pooled)", acf[acf.variant == V[0]].pivot(index="monitor", columns="fog", values="alert_rate").reset_index(), "alert_rate_per_fog_included.csv")
show("Cell-level recall alpha=0.05 per fog (included)", acf[acf.variant == V[0]].pivot(index="monitor", columns="fog", values="recall").reset_index())
acf.to_csv(OUT / "alerts_cell_per_fog_both.csv", index=False)

# ---- 10. sensitivity / LOTO / per-route, pooled stratum
se = pd.concat([A(v, "sensitivity.csv").assign(variant=v) for v in V])
show("Sensitivity (pooled): near-tie / render-unstable excluded", se[se.key == "all|all"][["variant", "variant", "monitor", "n_fail_v", "auroc_v"]].iloc[:, 1:], "sensitivity_pooled.csv")
lo = pd.concat([A(v, "leave_one_town_out.csv").assign(variant=v) for v in V])
show("Leave-one-town-out (pooled stratum) AUROC", lo[lo.key == "all|all"].pivot_table(index=["variant", "monitor"], columns="left_out_town", values="auroc_lo").reset_index(), "loto_pooled.csv")
prt = A(V[0], "per_route_auroc.csv")
show("Per-route AUROC, pooled stratum (included)", prt[prt.key == "all|all"].pivot(index="monitor", columns="route", values="auroc_r").reset_index(), "per_route_auroc_pooled.csv")

# ---- 11. AUROC change included -> excluded for strata supported in both
both = MM[MM.monitor.notna()].pivot_table(index=["stratum", "key", "monitor"], columns="variant", values=["auroc", "supported"], aggfunc="first")
both.columns = [f"{a}_{b}" for a, b in both.columns]
both = both.reset_index()
both = both[(both.supported_town07_included == True) & (both.supported_town07_excluded == True)]
both["d_auroc_excl_minus_incl"] = both.auroc_town07_excluded - both.auroc_town07_included
both.to_csv(OUT / "auroc_change_supported_both.csv", index=False)
show("AUROC change (excluded - included), strata supported in both: per monitor",
     both.groupby("monitor").d_auroc_excl_minus_incl.agg(["size", "median", "min", "max"]).reset_index())
print("\ncomparison done")
