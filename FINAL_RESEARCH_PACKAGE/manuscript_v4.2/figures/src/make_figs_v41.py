"""Manuscript V4.1: cosmetic re-plots of three existing figures from frozen CSVs (no recomputation of any metric).

Inputs (read-only, server repo ~/Do_with_collected_data/scdf):
  results/final/fourier_monitor/position_distances.csv              -> figS8_fourier_global_vs_local_v41.pdf
      (same aggregation as make_paper_figures_v2.py: per-trial mean, then mean and SD over 5 trials;
       local window = sample_id 104..115, i.e. 20-26 m)
  results_continuation/monitoring/m0_ext/report/figures/risk_coverage_curves_data.csv -> figS2_risk_coverage_v41.pdf
  results_continuation/monitoring/m0/report/figures/finest_strata_auprc.csv           -> fig3_finest_strata_auprc_v41.pdf
Changes: no embedded titles, larger fonts, readable labels. Data values plotted unchanged.
Usage: python make_figs_v41.py <repo_root> <out_dir>
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
SEV = [0, 15, 30, 45, 60, 75, 90]


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig. S8 (Fourier, global vs local)
f = pd.read_csv(ROOT / "results/final/fourier_monitor/position_distances.csv")
COL = "spectral_distance_l1"


def summ(df):
    pt = df.groupby(["severity", "trial"], as_index=False)[COL].mean()
    return pt.groupby("severity", as_index=False).agg(mean=(COL, "mean"), std=(COL, lambda x: np.std(x, ddof=1)))


g = summ(f); loc = summ(f[f["sample_id"].isin(range(104, 116))].copy())
fig, ax = plt.subplots(figsize=(4.6, 2.9))
for name, df, mk, c in [("Whole route", g, "o", "#2a6fbb"), ("20-26 m window", loc, "s", "#e8702a")]:
    ax.errorbar(df["severity"], 1e5 * df["mean"], yerr=1e5 * df["std"], marker=mk, lw=1.8, ms=5,
                capsize=3, label=name, color=c)
ax.set_xticks(SEV); ax.set_xlabel("Fog density")
ax.set_ylabel(r"Spectral-shape distance $\times10^5$"); ax.grid(alpha=0.25); ax.legend(frameon=False)
fig.tight_layout(); save(fig, "figS8_fourier_global_vs_local_v41")
pd.concat([g.assign(curve="whole_route"), loc.assign(curve="window_20_26m")]).to_csv(
    OUT / "figS8_fourier_global_vs_local_v41_data.csv", index=False)

# ---------------------------------------------------------------- Fig. S2 (risk-coverage)
rc = pd.read_csv(ROOT / "results_continuation/monitoring/m0_ext/report/figures/risk_coverage_curves_data.csv")
NAME = {"img_contrast_full": "RMS contrast", "img_specdist_pooled_full": "Spectral distance (pooled clear)",
        "four_O_pooled": "Fourier O (pooled clear)", "iqa_niqe": "NIQE", "iqa_brisque": "BRISQUE",
        "lane_pexist_far": "UFLD existence prob.", "lane_msp_far": "Lane MSP", "lane_energy_far": "Lane energy",
        "lane_maha_feat": "Lane Mahalanobis", "stop_maxconf_neg": "STOP max. confidence",
        "lane_width_instability": "Lane-width instability", "stop_track_loss": "STOP track loss",
        "stop_unsupported": "Unsupported box", "distance_oracle": "Distance oracle", "fog_oracle": "Fog oracle",
        "random": "Random"}
STYLE = {  # family colour, distinct line styles within a family
    "img_contrast_full": ("#08306b", "-"), "img_specdist_pooled_full": ("#2171b5", "--"),
    "four_O_pooled": ("#4292c6", "-."), "iqa_niqe": ("#6baed6", ":"), "iqa_brisque": ("#9ecae1", (0, (5, 1, 1, 1))),
    "lane_pexist_far": ("#7f2704", "-"), "lane_msp_far": ("#d94801", "--"), "lane_energy_far": ("#f16913", "-."),
    "lane_maha_feat": ("#fd8d3c", ":"), "stop_maxconf_neg": ("#a63603", "-"),
    "lane_width_instability": ("#238b45", "-"), "stop_track_loss": ("#41ab5d", "--"),
    "stop_unsupported": ("#00441b", "-."),
    "distance_oracle": ("#737373", "--"), "fog_oracle": ("#bdbdbd", ":"), "random": ("#000000", (0, (2, 2)))}
PANELS = [("lane_fail_25", "pooled", "", "(a) Lane failure 25 m, pooled\nn=1925, failures=191"),
          ("lane_fail_25", "fog", "90", "(b) Lane failure 25 m, Fog90\nn=275, failures=116"),
          ("lane_fail_25", "fog", "30", "(c) Lane failure 25 m, Fog30\nn=275, failures=42"),
          ("stop_miss_rfdetr", "band", "25-40", "(d) RF-DETR missed STOP, 25-40 m\nn=1085, failures=262"),
          ("stop_spur_rfdetr", "pooled", "", "(e) RF-DETR spurious box, pooled\nn=3045, failures=266"),
          ("stop_spur_rfdetr", "band", "10-15", "(f) RF-DETR spurious box, 10-15 m\nn=385, failures=143")]
rc["key"] = rc["key"].fillna("").astype(str)
fig, axes = plt.subplots(2, 3, figsize=(7.0, 5.0), sharex=True)
used = []
for ax, (tgt, strat, key, title) in zip(axes.ravel(), PANELS):
    sub = rc[(rc.target == tgt) & (rc.stratum == strat) & (rc.key == key)]
    assert len(sub), (tgt, strat, key)
    for mon, d in sub.groupby("monitor"):
        c, ls = STYLE[mon]
        ax.plot(d["coverage"], d["selective_risk"], color=c, ls=ls, lw=1.3)
        if mon not in used:
            used.append(mon)
    ax.set_title(title, loc="left"); ax.grid(alpha=0.25); ax.set_ylim(bottom=0)
for ax in axes[:, 0]:
    ax.set_ylabel("Selective risk")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.supxlabel("Coverage (share of frames accepted, lowest risk score first)", y=0.0, fontsize=8.5)
order = [m for m in STYLE if m in used]
handles = [Line2D([0], [0], color=STYLE[m][0], ls=STYLE[m][1], lw=1.6) for m in order]
fig.legend(handles, [NAME[m] for m in order], loc="upper center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, -0.02), handlelength=3.0, columnspacing=1.2)
save(fig, "figS2_risk_coverage_v41")

# ---------------------------------------------------------------- Fig. 3 (finest strata AUPRC)
fs = pd.read_csv(ROOT / "results_continuation/monitoring/m0/report/figures/finest_strata_auprc.csv")


def nice(label):
    p = label.split()
    if p[0] == "lane":  # "lane fail 21  90"
        return f"Lane failure {p[2]} m, Fog{p[3]}"
    det = {"rfdetr": "RF-DETR", "yolo": "YOLO26s"}[p[2]]
    fog = p[3]; band = p[5]
    return f"STOP miss {det}, {'Clear' if fog == '0' else 'Fog' + fog}, {band} m"


fs["nice"] = fs["label"].map(nice)
fs = fs.iloc[::-1].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(6.4, 3.9))
y = np.arange(len(fs))
ax.scatter(fs["prevalence"], y, marker="|", s=220, color="#525252", lw=2.2, label="Prevalence (random)", zorder=3)
ax.scatter(fs["distance_oracle_auprc"], y, marker="s", s=34, color="#e8702a", label="Distance oracle", zorder=4)
ax.scatter(fs["indep_auprc"], y, marker="o", s=34, color="#2a6fbb", label="Best independent monitor (post hoc)", zorder=5)
ax.scatter(fs["coupled_auprc"], y, marker="D", s=30, color="#1a9e77", label="Best decision-coupled score", zorder=6)
ax.set_yticks(y); ax.set_yticklabels(fs["nice"]); ax.set_xlim(0, 1.02)
ax.set_xlabel("AUPRC within stratum (higher is better)"); ax.grid(axis="x", alpha=0.3)
ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=2, frameon=False)
fig.tight_layout(); save(fig, "fig3_finest_strata_auprc_v41")
print("done")
