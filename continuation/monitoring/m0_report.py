#!/usr/bin/env python3
"""M0 report tables, failure analyses and figures. Reads m0/run_1 only (identical to run_2); writes m0/report/.
Run in the scdf env (matplotlib). Usage: python -m continuation.monitoring.m0_report
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .m0 import MONITORS, SEVS

REPO = Path(__file__).resolve().parents[2]
M0 = REPO / "results_continuation" / "monitoring" / "m0"
R1 = M0 / "run_1"
OUT = M0 / "report"
INDEP = {m for m, v in MONITORS.items() if v[0] == "image_only"}
CONSIST = {m for m, v in MONITORS.items() if v[0] == "task_specific"}
COUPLED = {"lane_pexist_far", "lane_margin_far", "lane_reach", "stop_maxconf_neg", "stop_ncand", "stop_confgap_neg",
           "stop_n_accepted"}
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists")
    (OUT / "figures").mkdir(parents=True)
    m = pd.read_csv(R1 / "metrics.csv")
    lab = pd.read_csv(R1 / "labels.csv")
    img = pd.read_csv(R1 / "scores_image.csv")
    stops = pd.read_csv(R1 / "scores_stop_model.csv")
    sup = m[m.supported & m.monitor.notna()].copy()
    sup["role"] = sup.monitor.map(lambda q: "oracle" if MONITORS[q][0] == "baseline_oracle" else
                                  "random" if q == "random" else "diagnostic" if q == "diag_fourier_samepos" else
                                  "decision_coupled" if q in COUPLED else "output_consistency" if q in CONSIST else "independent")

    # (a) decisive comparison in the finest supported strata
    fin = []
    for t, g in sup.groupby("target"):
        order = ["fog_x_band", "fog", "band", "pooled"]
        for st in order:
            for key, gg in g[g.stratum == st].groupby("key"):
                ind = gg[gg.role == "independent"].sort_values("auprc", ascending=False).iloc[0]
                cp = gg[gg.role == "decision_coupled"].sort_values("auprc", ascending=False)
                oc = gg[gg.role == "output_consistency"].sort_values("auprc", ascending=False)
                fo = gg[gg.monitor == "fog_oracle"].auprc.iloc[0]
                do = gg[gg.monitor == "distance_oracle"].auprc.iloc[0]
                fin.append({"target": t, "stratum": st, "key": key, "n_fail": int(gg.n_fail.iloc[0]), "n": int(gg.n.iloc[0]),
                            "prevalence": gg.prevalence.iloc[0], "best_independent": ind.monitor,
                            "indep_auprc": ind.auprc, "indep_auroc": ind.auroc, "fog_oracle_auprc": fo,
                            "distance_oracle_auprc": do, "beats_both_oracles": bool(ind.auprc > max(fo, do)),
                            "margin_over_best_oracle": ind.auprc - max(fo, do),
                            "best_output_consistency": oc.monitor.iloc[0] if len(oc) else None,
                            "output_consistency_auprc": oc.auprc.iloc[0] if len(oc) else np.nan,
                            "best_coupled": cp.monitor.iloc[0] if len(cp) else None,
                            "coupled_auprc": cp.auprc.iloc[0] if len(cp) else np.nan,
                            "diag_fourier_auprc": gg[gg.monitor == "diag_fourier_samepos"].auprc.iloc[0]})
    fin = pd.DataFrame(fin)
    fin.to_csv(OUT / "independent_vs_oracles.csv", index=False)

    # (b) decision coupling: how failures look in the outputs
    dc = []
    for det in ("yolo", "rfdetr"):
        x = lab[lab.target == f"stop_miss_{det}"].merge(stops[stops.detector == det], on=["severity", "trial", "sample_id"])
        mi = x[x.fail == 1]
        dc.append({"target": f"stop_miss_{det}", "failures": len(mi),
                   "silent (no accepted box)": int((mi.stop_n_accepted == 0).sum()),
                   "wrong_box (accepted box but none IoU>=0.5)": int((mi.stop_n_accepted > 0).sum())})
    for t in ("lane_fail_25", "lane_fail_21"):
        x = lab[(lab.target == t) & (lab.fail == 1)]
        dc.append({"target": t, "failures": len(x), "silent (no accepted box)": None,
                   "missing_right_only": int(x.missing_right.sum()), "missing_both": int(x.missing_both.sum()),
                   "geometry_or_error_failures": int(len(x) - x.missing_right.sum() - x.missing_both.sum())})
    pd.DataFrame(dc).to_csv(OUT / "decision_coupling.csv", index=False)

    # (c) route-position confound: Spearman between image scores and true STOP distance, per fog level
    d = lab[lab.target == "stop_miss_yolo"][["severity", "trial", "sample_id", "distance_m"]].merge(img, on=["severity", "trial", "sample_id"])
    cols = [c for c in img.columns if c.startswith("img_")] + ["diag_fourier_samepos"]
    rho = pd.DataFrame({s: [d[d.severity == s][[c, "distance_m"]].rank().corr().iloc[0, 1] for c in cols] for s in SEVS}, index=cols)
    rho.to_csv(OUT / "image_score_vs_distance_spearman.csv")

    # (d) realised alert rates (alpha 0.05), primary deployable monitors
    ab = pd.read_csv(R1 / "alerts.csv")
    ab = ab[ab.alpha == 0.05]
    keys = {"lane_fail_25": None, "stop_miss_yolo": "25-40", "stop_miss_rfdetr": "25-40",
            "stop_spur_yolo": "10-15", "stop_spur_rfdetr": "10-15"}
    ar = []
    for t, band in keys.items():
        x = ab[(ab.target == t) & ((ab.band == band) if band else True)]
        x = x[x.monitor.map(lambda q: MONITORS[q][2])]
        g = x.groupby(["monitor", "severity"])[["n", "n_fail", "alerts", "false_alerts", "true_alerts"]].sum().reset_index()
        g["alert_rate"] = g.alerts / g.n
        g["false_alert_rate"] = g.false_alerts / (g.n - g.n_fail).clip(lower=1)
        g["recall"] = np.where(g.n_fail > 0, g.true_alerts / g.n_fail.clip(lower=1), np.nan)
        g["precision"] = np.where(g.alerts > 0, g.true_alerts / g.alerts.clip(lower=1), np.nan)
        ar.append(g.assign(target=t, band=band or "-"))
    ar = pd.concat(ar, ignore_index=True)
    ar.to_csv(OUT / "alert_rates_alpha0.05.csv", index=False)

    # (e) risk-coverage, (f) trial variability, (g) near-tie sensitivity for key strata
    rc = pd.read_csv(R1 / "riskcov.csv")
    tv = pd.read_csv(R1 / "trialvar.csv")
    nt = pd.read_csv(R1 / "metrics_near_tie_excluded.csv")
    key_strata = [("lane_fail_25", "fog", "30"), ("lane_fail_25", "fog", "75"), ("lane_fail_25", "fog", "90"),
                  ("lane_fail_21", "fog", "90"), ("stop_miss_yolo", "band", "25-40"), ("stop_miss_rfdetr", "band", "25-40"),
                  ("stop_miss_rfdetr", "fog_x_band", "90|25-40"), ("stop_spur_yolo", "band", "10-15"),
                  ("stop_spur_rfdetr", "band", "10-15")]
    prim = [q for q, v in MONITORS.items() if v[2]]
    sel = lambda df: pd.concat([df[(df.target == t) & (df.stratum == s) & (df.key.astype(str) == k)] for t, s, k in key_strata])
    rcs = sel(rc)
    rcs[rcs.monitor.isin(prim)][["target", "stratum", "key", "monitor", "prevalence", "aurc", "aurc_oracle", "excess_aurc",
                                  "risk_at_80", "risk_at_90", "risk_at_95", "risk_full"]].to_csv(OUT / "risk_coverage_key_strata.csv", index=False)
    tvs = sel(tv)
    tvs = tvs[tvs.monitor.isin(prim)].groupby(["target", "stratum", "key", "monitor"]).agg(
        trials_computed=("auprc_t", "count"), auprc_min=("auprc_t", "min"), auprc_max=("auprc_t", "max"),
        auroc_min=("auroc_t", "min"), auroc_max=("auroc_t", "max")).reset_index()
    tvs.to_csv(OUT / "trial_variability_key_strata.csv", index=False)
    a = m[(m.target.str.startswith("lane")) & m.supported & m.monitor.isin(prim)][["target", "stratum", "key", "monitor", "n_fail", "auprc", "auroc"]]
    b = nt[nt.monitor.isin(prim)][["target", "stratum", "key", "monitor", "n_fail", "supported", "auprc", "auroc"]]
    ntc = a.merge(b, on=["target", "stratum", "key", "monitor"], how="left", suffixes=("", "_no_neartie"))
    ntc.to_csv(OUT / "near_tie_sensitivity_lane.csv", index=False)
    unsup = m[~m.supported].drop_duplicates(["target", "stratum", "key"])[["target", "stratum", "key", "n", "n_fail", "n_ok"]]
    unsup.to_csv(OUT / "unsupported_strata.csv", index=False)

    figures(fin, sup, ar, rc)
    summary = {"decisive_table_rows": len(fin), "finest_strata_beating_both_oracles":
               fin[fin.stratum.isin(["fog_x_band"]) | (fin.target.str.startswith("lane") & (fin.stratum == "fog"))]
               .assign(k=lambda x: x.target + " " + x.stratum + ":" + x.key.astype(str))
               .set_index("k").beats_both_oracles.to_dict()}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_columns", 30)
    print(fin.round(3).to_string(index=False))
    print(pd.DataFrame(dc).to_string(index=False))
    print(rho.round(2).to_string())
    print(ar[ar.monitor.isin(["img_contrast_full", "img_specdist_pooled_full", "lane_pexist_far", "stop_maxconf_neg", "stop_ncand", "random"])]
          .pivot_table(index=["target", "monitor"], columns="severity", values="alert_rate").round(3).to_string())
    print(ar[ar.monitor.isin(["img_contrast_full", "img_specdist_pooled_full", "lane_pexist_far", "stop_maxconf_neg", "stop_ncand"])]
          .pivot_table(index=["target", "monitor"], columns="severity", values="recall").round(2).to_string())
    print(rcs[rcs.monitor.isin(["img_contrast_full", "img_specdist_pooled_full", "lane_pexist_far", "stop_maxconf_neg", "stop_ncand", "fog_oracle", "distance_oracle", "random"])]
          [["target", "key", "monitor", "prevalence", "aurc", "aurc_oracle", "risk_at_90"]].round(3).to_string(index=False))
    print(tvs.round(2).to_string(index=False))
    print(ntc[ntc.stratum == "fog"].round(3).to_string(index=False))


def _style(ax):
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.set_facecolor(SURF)


def figures(fin, sup, ar, rc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = OUT / "figures"
    # F1: decisive comparison, finest supported strata
    x = fin[(fin.stratum == "fog_x_band") | (fin.target.str.startswith("lane") & (fin.stratum == "fog"))].copy()
    x["label"] = x.target.str.replace("_", " ") + "  " + x.key.astype(str).str.replace("|", " fog, ", regex=False)
    x = x.sort_values(["target", "key"]).reset_index(drop=True)
    x[["label", "prevalence", "indep_auprc", "best_independent", "fog_oracle_auprc", "distance_oracle_auprc", "coupled_auprc", "best_coupled"]].to_csv(d / "finest_strata_auprc.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(x) + 1.4), dpi=200)
    fig.patch.set_facecolor(SURF); _style(ax)
    y = np.arange(len(x))
    series = [("prevalence", "Prevalence (random)", MUTED, "|"), ("distance_oracle_auprc", "Distance oracle", CAT[1], "s"),
              ("indep_auprc", "Best independent monitor", CAT[0], "o"), ("coupled_auprc", "Best decision-coupled score", CAT[2], "D")]
    for col, name, c, mk in series:
        ax.plot(x[col], y, mk, color=c, markersize=8 if mk != "|" else 14, markeredgecolor=SURF if mk != "|" else c,
                markeredgewidth=2 if mk != "|" else 2, label=name, linestyle="none")
    ax.set_yticks(y, x.label, color=INK2, fontsize=8)
    ax.set_xlim(0, 1.02); ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    ax.set_xlabel("AUPRC within stratum (higher is better)", color=INK2, fontsize=8.5)
    ax.set_title("Finest supported strata: independent monitors vs distance oracle", loc="left", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=4)
    ax.set_title("Finest supported strata: independent monitors vs distance oracle", loc="left", color=INK, fontsize=10, pad=28)
    fig.text(0.01, 0.01, "Fog oracle = prevalence inside a fog stratum. Decision-coupled scores read the detector's own accept/reject signal.",
             color=MUTED, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(d / "finest_strata_auprc.png", facecolor=SURF); fig.savefig(d / "finest_strata_auprc.pdf", facecolor=SURF)
    plt.close(fig)
    # F2: realised alert rate vs fog for alpha 0.05 (lane_fail_25), clear-calibrated
    sel = ["img_contrast_full", "img_specdist_pooled_full", "img_darkchannel_full", "lane_pexist_far"]
    names = {"img_contrast_full": "Image contrast", "img_specdist_pooled_full": "Pooled-clear spectrum distance",
             "img_darkchannel_full": "Dark-channel haze", "lane_pexist_far": "UFLD existence prob. (coupled)"}
    g = ar[(ar.target == "lane_fail_25") & ar.monitor.isin(sel)]
    g[["monitor", "severity", "alert_rate", "false_alert_rate", "recall"]].to_csv(d / "alert_rate_lane25.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), dpi=200, sharey=True)
    fig.patch.set_facecolor(SURF)
    for ax, col, ttl in ((axs[0], "false_alert_rate", "False-alert rate (non-failure frames)"), (axs[1], "recall", "Recall of lane failures at 25 m")):
        _style(ax)
        for i, mon in enumerate(sel):
            gg = g[g.monitor == mon].sort_values("severity")
            ax.plot(gg.severity, gg[col], "-o", color=CAT[i], linewidth=2, markersize=6, markeredgecolor=SURF, markeredgewidth=1.5, label=names[mon])
        if col == "false_alert_rate":
            ax.axhline(0.05, color=MUTED, linewidth=1, linestyle="--")
            ax.text(92, 0.06, "budget 5 %", color=MUTED, fontsize=7, ha="right")
        ax.set_xticks(SEVS, ["Clear"] + [f"Fog{s}" for s in SEVS[1:]], color=INK2, fontsize=7.5)
        ax.set_ylim(-0.02, 1.02); ax.grid(axis="y", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
        ax.set_title(ttl, loc="left", color=INK, fontsize=9)
    axs[0].legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc="upper left")
    fig.text(0.01, 0.01, "Thresholds set on clear frames of the other four trials (alpha = 0.05). The clear budget does not hold under fog. "
             "The three image monitors coincide at 100 % from Fog15 (lines overlap); recall undefined where no failures (Clear, Fog45).",
             color=MUTED, fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(d / "alert_rates_lane25.png", facecolor=SURF); fig.savefig(d / "alert_rates_lane25.pdf", facecolor=SURF)
    plt.close(fig)


def figures_only() -> None:
    d = OUT / "figures"
    if d.exists():
        raise SystemExit(f"{d} exists")
    d.mkdir()
    figures(pd.read_csv(OUT / "independent_vs_oracles.csv"), None, pd.read_csv(OUT / "alert_rates_alpha0.05.csv"), None)


if __name__ == "__main__":
    import sys
    figures_only() if "--figures-only" in sys.argv else main()
