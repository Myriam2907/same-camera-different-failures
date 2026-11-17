"""Static figures. Every figure is written next to a CSV of exactly the values
it plots, so no number exists only as pixels.

Colour roles
  detector identity: categorical slots 1-4 (validated: CVD dE >= 9.1)
  fog severity:      one sequential blue ramp, light (clear) -> dark (Fog90)
Light slots sit below 3:1 contrast on white, so every figure carries a legend,
distinct markers, and the companion CSV.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402

DET_COLOR = {"yolo": "#2a78d6", "rfdetr": "#eb6834", "hsv": "#1baf7a", "template": "#eda100"}
DET_MARK = {"yolo": "o", "rfdetr": "s", "hsv": "^", "template": "D"}
SEV_COLOR = dict(zip(C.SEVERITIES, ["#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6",
                                    "#256abf", "#1c5cab", "#104281"]))
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def _style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def _save(fig, data: pd.DataFrame, out: Path, stem: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    data.to_csv(out / f"{stem}_data.csv", index=False)
    plt.close(fig)


def pr_curves(pr: pd.DataFrame, points: pd.DataFrame, out: Path):
    """pr: detector, severity, threshold, precision, recall (pooled over trials).
    points: detector, op_id, severity, precision, recall (operating points)."""
    dets = [d for d in ("yolo", "rfdetr") if d in pr.detector.unique()]
    fig, axes = plt.subplots(1, len(dets), figsize=(5.2 * len(dets), 4.2), sharey=True)
    for ax, d in zip(axes, dets):
        for sev in C.SEVERITIES:
            p = pr[(pr.detector == d) & (pr.severity == sev)].sort_values("recall")
            ax.plot(p.recall, p.precision, color=SEV_COLOR[sev], lw=2,
                    label="Clear" if sev == 0 else f"Fog{sev}")
        o = points[(points.detector == d) & (points.op_id == "original")]
        ax.scatter(o.recall, o.precision, marker="x", color=INK, s=36, zorder=3,
                   label="original threshold")
        ax.set_title(C.LABELS[d], fontsize=10, color=INK, loc="left")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        _style(ax, "Recall (= frame coverage, one GT per frame)", "Box-level precision")
    axes[-1].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("STOP precision-recall from saved raw boxes (one-to-one matching, IoU >= 0.5)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    _save(fig, pr, out, "pr_curves")


def range_vs_fp(curve: pd.DataFrame, points: pd.DataFrame, out: Path, range_col: str, stem: str,
                severities=(0, 30, 90)):
    """curve: detector, severity, threshold, fp_per_trial_mean, <range_col> (mean over trials).
    points: classical / operating-point rows with the same columns."""
    fig, axes = plt.subplots(1, len(severities), figsize=(4.4 * len(severities), 4.0), sharey=True)
    for ax, sev in zip(axes, severities):
        for d in ("yolo", "rfdetr"):
            c = curve[(curve.detector == d) & (curve.severity == sev)].sort_values("fp_per_trial_mean")
            ax.plot(c.fp_per_trial_mean, c[range_col], color=DET_COLOR[d], lw=2, label=C.LABELS[d])
        for d in ("hsv", "template"):
            p = points[(points.detector == d) & (points.severity == sev)]
            ax.scatter(p.fp_per_trial_mean, p[range_col], color=DET_COLOR[d], marker=DET_MARK[d],
                       s=48, edgecolor="white", linewidth=1.5, zorder=3, label=C.LABELS[d])
        ax.set_xscale("symlog", linthresh=1)
        ax.set_title("Clear" if sev == 0 else f"Fog{sev}", fontsize=10, color=INK, loc="left")
        _style(ax, "False-positive boxes per trial (mean of 5)", f"{range_col} (m)")
    axes[0].legend(fontsize=7, frameon=False)
    _save(fig, curve, out, stem)


def distance_coverage(cov: pd.DataFrame, out: Path, op_label: str, stem: str):
    """cov: detector, severity, bin_lo, coverage_mean (over trials)."""
    dets = ["hsv", "template", "yolo", "rfdetr"]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), sharey=True)
    for ax, d in zip(axes, dets):
        for sev in C.SEVERITIES:
            c = cov[(cov.detector == d) & (cov.severity == sev)].sort_values("bin_lo")
            ax.plot(c.bin_lo + 2.5, c.coverage_mean, color=SEV_COLOR[sev], lw=2, marker="o",
                    ms=4, label="Clear" if sev == 0 else f"Fog{sev}")
        ax.set_title(C.LABELS[d], fontsize=10, color=INK, loc="left")
        ax.set_ylim(-0.02, 1.02)
        _style(ax, "Distance to sign (m, 5 m bin centre)", "Correct-detection coverage")
    axes[-1].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle(f"Distance-dependent coverage - {op_label}", fontsize=10, color=INK, x=0.01, ha="left")
    _save(fig, cov, out, stem)
