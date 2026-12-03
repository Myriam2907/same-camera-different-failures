"""V3 manuscript variant (printed-width sizing, larger fonts; data unchanged) of the untitled variant of results_continuation/paper_preparation/code/make_figures.py: same pinned inputs and
plotting; figure-level titles removed (captions live in LaTeX), P1 shorter, output to $SCDF_FIG_OUT.
"""
"""SCDF paper-preparation figures (read-only on frozen outputs; no inference, no re-analysis).

Fig. P1  Lane route-level H-L1 effects (CONFIRMATORY statistic, frozen route values)
Fig. P2  Failure-type decomposition by fog, in-band 21-30 m (EXPLORATORY follow-up F1)
Fig. P3  Availability vs correctness-given-output; CLRNet on discriminative cells (EXPLORATORY F1/F1b)
Fig. P4  STOP 25-40 m / 40-60 m miss rate vs spurious boxes per frame, frozen operating points marked
         (curves EXPLORATORY F2; frozen points recomputed exactly from the frozen label table) + matched-FP effect
Each figure is written as PDF + PNG (300 dpi) with a companion CSV of the plotted values (table view).
Palette: dataviz reference categorical slots 1-3 (validated all-pairs, light); aqua < 3:1 contrast -> direct labels,
distinct markers / line styles and the CSVs provide secondary encoding.
"""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RC = Path.home() / "Do_with_collected_data/scdf/results_continuation"
import os
OUT = Path(os.environ.get("SCDF_FIG_OUT", "/tmp/scdf_ms_v2_figs"))


def _no_title(*a, **k):
    """manuscript variant: figure titles are carried by the LaTeX captions"""
    return None
OUT.mkdir(parents=True, exist_ok=True)
LE = RC / "m1v2_1a_lane_eval/analysis"
FL = RC / "section8_followup/lane"
FS = RC / "section8_followup/stop"
SA = RC / "m1v2_1_stop_acq/analysis"

PINNED = {LE / "lane_results.json": "ad1a82f44b378f090fd868bbcead157fd19caf652ecfd109daa2389625f469fc",
          SA / "stop_results.json": "83b328c131e255f915c75a2bd17ae52a934447236a587af776b5deb19f04542a",
          SA / "stop_labels_v21a.csv.gz": "631ef7cbe0ae71540dbf82bc78514b52fad5152d486be6291659407161a2f79c"}
for p, h in PINNED.items():
    assert hashlib.sha256(p.read_bytes()).hexdigest() == h, p

C = {"ufld": "#2a78d6", "clrnet": "#eb6834", "laneatt": "#1baf7a"}      # slots 1-3
NAME = {"ufld": "UFLD-v2", "clrnet": "CLRNet R18", "laneatt": "LaneATT R18"}
MK = {"ufld": "o", "clrnet": "s", "laneatt": "^"}
DET = {"yolo": ("YOLO26s", "#2a78d6", "-"), "rfdetr": ("RF-DETR-L", "#eb6834", "--")}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
FOGS = [0, 15, 30, 45, 60, 75, 90]
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.facecolor": "white",
                     "axes.facecolor": "white", "pdf.fonttype": 42, "lines.linewidth": 1.5})
written = {}


def save(fig, name, data):
    name = name + "_v3"
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    data.to_csv(OUT / f"{name}_data.csv", index=False)
    plt.close(fig)
    for ext in ("pdf", "png"):
        written[f"{name}.{ext}"] = True


# ---------------- P1: route-level H-L1 effects ----------------
res = json.loads((LE / "lane_results.json").read_text())
routes = res["L-G6"]["routes"]
D = {m: pd.read_csv(LE / f"route_correctness_inband_far_{m}.csv", index_col=0).loc[routes, "d"] for m in C}
order = D["ufld"].sort_values().index.tolist()
fig, axs = plt.subplots(1, 3, figsize=(6.875, 4.6), sharey=True)
rows = []
for ax, m in zip(axs, C):
    h = res["H-L1"][m]
    y = np.arange(len(order))
    ax.axvline(0, color=INK2, lw=0.8)
    lo, hi = h["route_boot_ci95"]
    ax.axvspan(lo, hi, color=C[m], alpha=0.12, lw=0)
    ax.axvline(h["mean"], color=C[m], lw=1.2)
    ax.scatter(D[m].loc[order], y, s=24, marker=MK[m], color=C[m], edgecolor="white", linewidth=0.6, zorder=3)
    dec = "H0 rejected" if h["reject_at_0.05"] else "not rejected"
    ax.set_title(f"{NAME[m]}\nd = {h['mean']:+.3f} [{lo:+.2f}, {hi:+.2f}]\nHolm p = {h['p_holm']:.3f}", loc="left", fontsize=8)
    ax.set_xlim(-0.8, 1.05)
    ax.set_xticks([-0.5, 0, 0.5, 1.0])
    for r in order:
        rows.append({"model": m, "route": r, "d": D[m][r], "mean_d": h["mean"], "ci_lo": lo, "ci_hi": hi, "p_holm": h["p_holm"]})
axs[0].set_yticks(np.arange(len(order)))
axs[0].set_yticklabels([r.replace("_", " ", 1).replace("_", " ").replace("junction approach", "junction") for r in order], fontsize=7.5)
fig.supxlabel("d = correctness at fog 0 − mean correctness at fog 60/75/90   (positive = loss in fog)", fontsize=8.5)
_no_title("Fig. P1  Lane H-L1 (confirmatory): route-level fog loss, in-band cells at 21–30 m, 21 routes in 6 towns.\n"
             "Line = mean; band = route-bootstrap 95 % CI; routes ordered by UFLD-v2 d.", x=0.01, ha="left", fontsize=8)
fig.tight_layout(rect=[0, 0, 1, 0.95])
save(fig, "P1_lane_route_effects", pd.DataFrame(rows))

# ---------------- P2: failure-type decomposition ----------------
T2 = pd.read_csv(FL / "T2_inband_far_failure_types_by_model_fog.csv")
parts = [("correct", "Correct", "#c9c8c2"), ("missing_both", "Both boundaries missing", "#2a78d6"),
         ("missing_one", "One boundary missing", "#1baf7a"), ("wrong", "Present but wrong (> 0.30 m or invalid)", "#eb6834")]
T2["n_missing_one"] = T2.n_missing_left + T2.n_missing_right
T2["n_wrong"] = T2.n_wrong_pos + T2.n_invalid_geom
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.8), sharey=True)
rows = []
for ax, m in zip(axs, C):
    g = T2[T2.model == m].set_index("fog").loc[FOGS]
    bottom = np.zeros(len(FOGS))
    for key, lab, col in parts:
        v = (g[f"n_{key}"] / g.n).to_numpy()
        ax.bar(range(len(FOGS)), v, bottom=bottom, color=col, width=0.72, edgecolor="white", linewidth=1.0, label=lab)
        bottom += v
        for f, val in zip(FOGS, v):
            rows.append({"model": m, "fog": f, "part": key, "share": val})
    ax.set_xticks(range(len(FOGS)))
    ax.set_xticklabels(FOGS)
    ax.set_xlabel("fog level")
    ax.set_title(NAME[m] + (" (main panel)" if m == "ufld" else ""), loc="left")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 1)
axs[0].set_ylabel("share of in-band cells, 21–30 m")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
_no_title("Fig. P2  Failure-type decomposition, in-band cells at 21–30 m (exploratory follow-up F1; session A, 21 routes,\n"
             "1,844 cells per model and fog). UFLD-v2's fog loss is withdrawal of output, not wrong geometry.", x=0.01, ha="left", fontsize=8)
fig.tight_layout(rect=[0, 0.07, 1, 0.88])
save(fig, "P2_failure_type_decomposition", pd.DataFrame(rows))

# ---------------- P3: availability vs conditional correctness ----------------
T7 = pd.read_csv(FL / "T7_b3_discriminative_by_model_fog.csv")
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.6))
rows = []
for m in C:
    g = T2[T2.model == m].set_index("fog").loc[FOGS]
    for ax, col, lab in ((axs[0], "availability_present", "availability"), (axs[1], "cond_correct_given_present", "correct | output")):
        ax.plot(FOGS, g[col], color=C[m], marker=MK[m], ms=4.5, mec="white", mew=0.6)
        dy = {"ufld": 3, "clrnet": -4, "laneatt": -12}[m] if col.startswith("cond") else 0
        ax.annotate(NAME[m].split()[0], (90, g[col].iloc[-1]), xytext=(4, dy), textcoords="offset points", va="center",
                    fontsize=6.5, color=INK)
    for f in FOGS:
        rows.append({"panel": "a_b", "model": m, "fog": f, "availability": g.loc[f, "availability_present"],
                     "correct_given_output": g.loc[f, "cond_correct_given_present"]})
axs[0].set_title("(a) Output availability", loc="left")
axs[1].set_title("(b) Correct given an output", loc="left")
for ax in axs[:2]:
    ax.set_xticks(FOGS); ax.set_xlabel("fog level"); ax.set_xlim(-3, 104); ax.set_ylim(0.2, 1.02)
c = T7[(T7.model == "clrnet")]
for b3, ls, lab in (("B3_fails(discriminative)", "-", "curve-dependent cells\n(straight continuation wrong), n=181"),
                    ("B3_passes", ":", "straight-continuation-correct\ncells, n=409")):
    g = c[c.b3 == b3].set_index("fog").loc[FOGS]
    axs[2].plot(FOGS, g.correct, color=C["clrnet"], ls=ls, marker=MK["clrnet"], ms=4, mec="white", mew=0.6)
    axs[2].annotate(lab, (90, g.correct.iloc[-1]), xytext=(-4, -16), textcoords="offset points",
                    ha="right", fontsize=6, color=INK)
    for f in FOGS:
        rows.append({"panel": "c", "model": "clrnet", "cells": b3, "fog": f, "correct": g.loc[f, "correct"]})
axs[2].set_title("(c) CLRNet correctness at 25 m", loc="left")
axs[2].set_xticks(FOGS); axs[2].set_xlabel("fog level"); axs[2].set_ylim(0.6, 1.02)
_no_title("Fig. P3  Exploratory (F1/F1b): CLRNet's apparent fog gain is mostly more outputs; where curvature matters it\n"
             "becomes less accurate in fog. (a, b) in-band cells at 21–30 m; (c) 25 m only (B3 is defined at 25 m).", x=0.01, ha="left", fontsize=8)
fig.tight_layout(rect=[0, 0, 1, 0.9])
save(fig, "P3_availability_vs_conditional_correctness", pd.DataFrame(rows))

# ---------------- P4: STOP tradeoff ----------------
SR = json.loads((SA / "stop_results.json").read_text())
units = SR["after_SG2"]["encounters"]
L = pd.read_csv(SA / "stop_labels_v21a.csv.gz")
L = L[L.unit.isin(units) & (L.session == "A") & L.detector.isin(["yolo", "rfdetr"])]
pts = []
thr = SR["thresholds"]
for d in ["yolo", "rfdetr"]:
    for op in ["original", "fpb_0.05"]:
        s = L[L.detector == d]
        x = s[f"n_spur_{op}"].mean()
        row = {"detector": d, "op": op, "threshold": thr[d][op], "FPB": x}
        for bn, (lo, hi) in {"25-40": (25, 40), "40-60": (40, 60)}.items():
            b = s[(s.distance_m >= lo) & (s.distance_m < hi)]
            row[f"miss_{bn}"] = b.groupby(["unit", "fog"])[f"miss_{op}"].mean().mean()
        pts.append(row)
P = pd.DataFrame(pts)
# consistency with frozen H-S1 (mean over encounters of mean over fogs, 25-40 m)
for r in P.itertuples():
    key = "hypotheses" if r.op == "fpb_0.05" else "secondary_original_op_descriptive"
    frz = np.mean([v[r.detector] for v in SR[key]["H-S1"]["per_encounter"].values()])
    assert abs(frz - r._5) < 1e-3, (r, frz)
fig, axs = plt.subplots(1, 3, figsize=(6.875, 3.1))
rows = []
for d, (nm, col, ls) in DET.items():
    cv = pd.read_csv(FS / f"curve_{d}.csv")
    cv = cv[cv.FPB > 0]
    for ax, bn in ((axs[0], "25-40"), (axs[1], "40-60")):
        ax.plot(cv.FPB, cv[f"miss_{bn}"], color=col, ls=ls, lw=1.5)
        for op, mk in (("original", "o"), ("fpb_0.05", "s")):
            p = P[(P.detector == d) & (P.op == op)].iloc[0]
            ax.scatter(p.FPB, p[f"miss_{bn}"], marker=mk, s=46, color=col, edgecolor=INK, linewidth=0.7, zorder=4)
for ax, bn in ((axs[0], "25–40 m"), (axs[1], "40–60 m")):
    ax.set_xscale("log"); ax.set_xlim(0.004, 8); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("spurious boxes / frame (log)")
    ax.set_title(f"({'a' if bn.startswith('25') else 'b'}) miss rate, {bn}", loc="left")
axs[0].set_ylabel("miss rate")
axs[0].plot([], [], color=DET["yolo"][1], ls="-", label="YOLO26s")
axs[0].plot([], [], color=DET["rfdetr"][1], ls="--", label="RF-DETR-L")
axs[0].scatter([], [], marker="o", color="white", edgecolor=INK, label="frozen original")
axs[0].scatter([], [], marker="s", color="white", edgecolor=INK, label="frozen fpb_0.05")
axs[0].legend(loc="upper right", frameon=False, fontsize=7.5, handlelength=1.8)
F2 = json.loads((FS / "stop_fp_matched_results.json").read_text())
g = [c for c in F2["comparisons"] if c["label"].startswith("grid_FPB_calib_allfogs_target")]
tg = np.array([c["target"] for c in g]); md = np.array([c["mean_D"] for c in g])
ci = np.array([c["boot_ci95_fixed_thr"] for c in g]); rc = np.array([F2["boot_ci95_recalibrated_FPB_allfogs"][str(t)] for t in tg])
ax = axs[2]
ax.axhline(0, color=INK2, lw=0.8)
ax.vlines(tg, rc[:, 0], rc[:, 1], color=INK2, lw=0.8, label="95 % CI, thresholds re-calibrated")
ax.vlines(tg, ci[:, 0], ci[:, 1], color=INK, lw=2.2, label="95 % CI, thresholds fixed")
ax.scatter(tg, md, color=INK, s=18, zorder=3, label="mean D")
ax.set_xscale("log"); ax.set_xlabel("matched spurious boxes / frame")
ax.set_ylabel("D = RF-DETR − YOLO miss rate")
ax.set_title("(c) matched-FP difference, 25–40 m", loc="left")
ax.text(0.0095, 0.165, "↑ YOLO misses less", fontsize=7.5, color=INK2); ax.text(0.0095, -0.355, "↓ RF-DETR misses less", fontsize=7.5, color=INK2)
ax.set_ylim(-0.37, 0.2)
for t, m_, c1, r1 in zip(tg, md, ci, rc):
    rows.append({"series": "matched", "target_FPB": t, "mean_D": m_, "ci_fixed_lo": c1[0], "ci_fixed_hi": c1[1], "ci_recal_lo": r1[0], "ci_recal_hi": r1[1]})
for r in P.itertuples():
    rows.append({"series": "frozen_point", "detector": r.detector, "op": r.op, "threshold": r.threshold, "FPB": r.FPB,
                 "miss_25-40": r._5, "miss_40-60": r._6})
h3, l3 = axs[2].get_legend_handles_labels()
fig.legend(h3, l3, loc="lower right", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(1.0, -0.02))
_no_title("Fig. P4  STOP, 14 independent encounters (session A, 7 fogs). Curves and (c) are exploratory (thresholds swept on the\n"
             "evaluation scenes). Markers = frozen H-S1 operating points (YOLO 0.041 / 0.034, RF-DETR 0.043 / 0.292).", x=0.01, ha="left", fontsize=8)
fig.tight_layout(rect=[0, 0.08, 1, 1])
cvrows = []
for d in DET:
    cv = pd.read_csv(FS / f"curve_{d}.csv"); cv.insert(0, "detector", d); cvrows.append(cv)
save(fig, "P4_stop_miss_vs_fp_tradeoff", pd.concat([pd.DataFrame([r for r in rows if r["series"] != "curve"]),
                                                     pd.concat(cvrows).assign(series="curve")], ignore_index=True))
P.to_csv(OUT / "P4_frozen_operating_points_exact_v3.csv", index=False)
print(P.to_string())
print(json.dumps(sorted(written)))
