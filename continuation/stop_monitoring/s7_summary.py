"""Summary tables and figures for the STOP §7 completion (scdf env). Reads eval_run_1; writes report/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path.home() / "Do_with_collected_data/scdf"
E = REPO / "results_continuation/stop_monitoring/eval_run_3"
R = REPO / "results_continuation/stop_monitoring/report"
R.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 300)
MONS = ["img_contrast_full", "img_specdist_pooled_full", "four_O_pooled", "iqa_niqe", "iqa_brisque", "stop_maxconf_neg", "stop_ncand",
        "stop_confgap_neg", "stop_maha", "stop_energy_top", "stop_track_loss", "stop_unsupported", "distance_oracle", "fog_oracle", "random"]
FAM = {"img_contrast_full": "image", "img_specdist_pooled_full": "image", "four_O_pooled": "image", "iqa_niqe": "image", "iqa_brisque": "image",
       "stop_maxconf_neg": "model (decision var.)", "stop_ncand": "model", "stop_confgap_neg": "model", "stop_maha": "model (new)",
       "stop_energy_top": "model (new, adapted)", "stop_track_loss": "task", "stop_unsupported": "task", "distance_oracle": "oracle",
       "fog_oracle": "oracle", "random": "random"}
TG = ["stop_miss_yolo", "stop_miss_rfdetr", "stop_spur_yolo", "stop_spur_rfdetr", "stop_spursig_yolo", "stop_spursig_rfdetr",
      "stop_spurbg_yolo", "stop_spurbg_rfdetr"]
M = pd.read_csv(E / "metrics.csv")
rows = []
for tg in TG:
    d = M[M.target == tg]
    for (st, key), g in d.groupby(["stratum", "key"]):
        base = {"target": tg, "stratum": st, "key": key, "n": int(g.n.iloc[0]), "n_fail": int(g.n_fail.iloc[0]),
                "prevalence": g.prevalence.iloc[0], "supported": bool(g.supported.iloc[0])}
        r = g.set_index("monitor")
        for m in MONS:
            rows.append({**base, "monitor": m, "family": FAM[m], "auroc": r.at[m, "auroc"] if m in r.index else np.nan,
                         "auprc": r.at[m, "auprc"] if m in r.index else np.nan})
T = pd.DataFrame(rows)
T.to_csv(R / "stop_monitor_metrics_long.csv", index=False)
main = T[(T.stratum.isin(["pooled", "band"])) & T.supported]
piv = main.pivot_table(index=["monitor"], columns=["target", "key"], values="auroc").reindex(MONS)
piv.to_csv(R / "auroc_pooled_and_bands.csv")
for tg in TG:
    p = main[main.target == tg].pivot_table(index="monitor", columns="key", values="auroc").reindex(MONS)
    hdr = main[main.target == tg].drop_duplicates("key").set_index("key")[["n_fail", "prevalence"]]
    print(f"\n== {tg} AUROC (supported pooled/band strata) | n_fail/prev: " + ", ".join(f"{k}:{int(v.n_fail)}/{v.prevalence:.2f}" for k, v in hdr.iterrows()))
    print(p.round(2).to_string() if len(p.columns) else "  no supported pooled/band stratum")
fx = T[(T.stratum == "fog_x_band") & T.supported]
fxs = fx.groupby(["target", "monitor"]).auroc.median().unstack(0).reindex(MONS)
n_fx = fx.drop_duplicates(["target", "key"]).groupby("target").size()
fxs.to_csv(R / "fog_x_band_median_auroc.csv")
print("\n== fog x band supported strata (count):", n_fx.to_dict()); print(fxs.round(2).to_string())
uns = M[~M.supported].drop_duplicates(["target", "stratum", "key"])[["target", "stratum", "key", "n", "n_fail"]]
uns.to_csv(R / "unsupported_strata.csv", index=False)
print("\n== unsupported strata per target:", uns.groupby("target").size().to_dict())
# alerts alpha 0.05: missed failures and unnecessary alerts (pooled over trials/bands/fog)
A = pd.read_csv(E / "alerts.csv")
a = A[A.alpha == 0.05].groupby(["target", "monitor"])[["n", "n_fail", "alerts", "false_alerts", "true_alerts"]].sum().reset_index()
a["missed_share"] = 1 - a.true_alerts / a.n_fail.replace(0, np.nan)
a["false_alert_rate"] = a.false_alerts / (a.n - a.n_fail)
a = a[a.monitor.isin(MONS)]
a.to_csv(R / "alerts_alpha005.csv", index=False)
print("\n== alpha 0.05 (clear-calibrated): missed share / false-alert rate")
print(a.pivot_table(index="monitor", columns="target", values="missed_share").reindex(MONS).round(2).to_string())
print(a.pivot_table(index="monitor", columns="target", values="false_alert_rate").reindex(MONS).round(2).to_string())
# risk-coverage figure
fig, axs = plt.subplots(1, 4, figsize=(22, 4.8))
for ax, (tg, band) in zip(axs, [("stop_miss_rfdetr", "25-40"), ("stop_miss_yolo", "25-40"), ("stop_spursig_rfdetr", None), ("stop_spurbg_rfdetr", None)]):
    z = pd.read_csv(E / f"z_{tg}.csv.gz")
    d = z if band is None else z[z.band == band]
    grid = np.linspace(0.05, 1, 39)
    for m in ["img_contrast_full", "four_O_pooled", "iqa_niqe", "stop_maxconf_neg", "stop_maha", "stop_energy_top", "stop_unsupported", "distance_oracle", "random"]:
        if m not in d or d[m].isna().all():
            continue
        g = pd.DataFrame({"s": d[m], "y": d.fail}).groupby("s", sort=True).y.agg(["sum", "size"])
        cn, cf = g["size"].cumsum().to_numpy(), g["sum"].cumsum().to_numpy(); N = len(d)
        rk = []
        for c in grid:
            t = c * N; i = min(int(np.searchsorted(cn, t)), len(cn) - 1); pn = cn[i - 1] if i else 0; pf = cf[i - 1] if i else 0
            rk.append((pf + (t - pn) * g["sum"].iat[i] / g["size"].iat[i]) / t)
        ax.plot(grid, rk, "--" if m in ("distance_oracle", "random") else "-", label=m)
    ax.set_title(f"{tg} {'band ' + band if band else 'pooled'} (n={len(d)}, fail={int(d.fail.sum())})", fontsize=9)
    ax.set_xlabel("coverage"); ax.set_ylabel("selective risk"); ax.grid(alpha=0.3); ax.legend(fontsize=6)
fig.tight_layout(); fig.savefig(R / "risk_coverage_stop.png", dpi=90)
print("saved")
