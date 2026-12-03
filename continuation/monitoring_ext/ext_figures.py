"""POST-HOC figures/tables from saved outputs only (env: scdf, matplotlib).
Writes results_continuation/monitoring/m0_ext/report/ and results_continuation/fourier_ablation/figures/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

REPO = Path.home() / "Do_with_collected_data/scdf"
EXT = REPO / "results_continuation/monitoring/m0_ext"
RUN = EXT / "run_1"
REP = EXT / "report"; (REP / "figures").mkdir(parents=True, exist_ok=True)
FA = REPO / "results_continuation/fourier_ablation"; (FA / "figures").mkdir(parents=True, exist_ok=True)
FAM_COL = {"image_only": "#0072B2", "model_dependent": "#D55E00", "task_specific": "#009E73", "baseline_oracle": "#777777",
           "baseline_random": "#000000", "diagnostic_reference": "#CC79A7", "output_derived": "#E69F00"}
SETS = {
    "lane_fail_25": ["img_contrast_full", "img_specdist_pooled_full", "four_O_pooled", "iqa_niqe", "iqa_brisque",
                     "lane_pexist_far", "lane_msp_far", "lane_energy_far", "lane_maha_feat", "lane_width_instability",
                     "distance_oracle", "fog_oracle", "random"],
    "stop_miss_rfdetr": ["img_contrast_full", "img_specdist_pooled_full", "iqa_niqe", "iqa_brisque", "stop_maxconf_neg",
                         "stop_track_loss", "distance_oracle", "fog_oracle", "random"],
    "stop_spur_rfdetr": ["img_contrast_full", "img_specdist_pooled_full", "iqa_niqe", "iqa_brisque", "stop_maxconf_neg",
                         "stop_unsupported", "distance_oracle", "fog_oracle", "random"],
}
FAMILY = {}
import sys  # noqa: E402
sys.path.insert(0, str(REPO))
from continuation.monitoring import m0 as M0  # noqa: E402
from continuation.monitoring_ext import m0_ext_eval as X  # noqa: E402
FAMILY.update({k: v[0] for k, v in M0.MONITORS.items()}); FAMILY.update({k: v[0] for k, v in X.NEW.items()})


def rc_curve(y, s, grid):
    d = pd.DataFrame({"s": s, "y": y}).groupby("s", sort=True).y.agg(["sum", "size"])
    cn, cf = d["size"].cumsum().to_numpy(), d["sum"].cumsum().to_numpy(); N = len(y)
    out = []
    for c in grid:
        tg = c * N; i = min(int(np.searchsorted(cn, tg)), len(cn) - 1)
        pn = cn[i - 1] if i > 0 else 0; pf = cf[i - 1] if i > 0 else 0
        out.append((pf + (tg - pn) * d["sum"].iat[i] / d["size"].iat[i]) / tg)
    return np.array(out)


# ---------------- 1. risk-coverage curves
panels = [("lane_fail_25", "pooled", None), ("lane_fail_25", "fog", 90), ("lane_fail_25", "fog", 30),
          ("stop_miss_rfdetr", "band", "25-40"), ("stop_spur_rfdetr", "pooled", None), ("stop_spur_rfdetr", "band", "10-15")]
grid = np.linspace(0.05, 1.0, 39)
fig, axs = plt.subplots(2, 3, figsize=(17, 9.5))
rows = []
for ax, (tg, kind, key) in zip(axs.ravel(), panels):
    z = pd.read_csv(RUN / f"z_{tg}.csv.gz")
    d = z if kind == "pooled" else (z[z.severity == key] if kind == "fog" else z[z.band == key])
    npos = int(d.fail.sum()); sup = npos >= 30 and len(d) - npos >= 30
    for m in SETS[tg]:
        if m not in d or d[m].isna().all():
            continue
        r = rc_curve(d.fail.to_numpy(float), d[m].to_numpy(float), grid)
        ls = "--" if FAMILY.get(m, "").startswith("baseline") else "-"
        ax.plot(grid, r, ls, color=FAM_COL.get(FAMILY.get(m), "#999"), lw=1.3, alpha=0.9, label=m)
        rows += [{"target": tg, "stratum": kind, "key": key, "monitor": m, "family": FAMILY.get(m), "coverage": c, "selective_risk": v}
                 for c, v in zip(grid, r)]
    ax.set_title(f"{tg} | {kind} {key or ''} | n={len(d)}, fail={npos}{'' if sup else ' (UNSUPPORTED)'}", fontsize=9)
    ax.set_xlabel("coverage (fraction accepted, lowest risk score first)"); ax.set_ylabel("selective risk")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6, ncol=2)
fig.suptitle("Risk-coverage, M0 development route (POST-HOC extension; colours = monitor family)")
fig.tight_layout(); fig.savefig(REP / "figures/risk_coverage_curves.png", dpi=110); fig.savefig(REP / "figures/risk_coverage_curves.pdf")
pd.DataFrame(rows).to_csv(REP / "figures/risk_coverage_curves_data.csv", index=False)

# ---------------- 2. missed failures at alpha = 0.05 (M0 LOO clear thresholds)
def alerts(z, m, stop):
    al = np.zeros(len(z), dtype=bool)          # plain bool array (a pandas object upcast broke '~' before)
    for t in range(1, 6):
        cal = z[(z.severity == 0) & (z.trial != t)]; tgt = (z.trial == t).to_numpy()
        groups = [(cal, tgt)] if not stop else [(cal[cal.band == b], tgt & (z.band == b).to_numpy()) for b in z.band.unique()]
        for c, msk in groups:
            if len(c) and msk.any():
                al[msk] = z[m].to_numpy()[msk] > np.quantile(c[m].to_numpy(), 0.95, method="higher")
    return pd.Series(al, index=z.index, dtype=bool)


miss_rows, examples = [], []
for tg, mons in SETS.items():
    z = pd.read_csv(RUN / f"z_{tg}.csv.gz"); stop = tg.startswith("stop")
    mons = [m for m in mons if m not in ("distance_oracle", "fog_oracle", "random") and m in z]
    A = pd.DataFrame({m: alerts(z, m, stop) for m in mons})
    F = z.fail == 1
    for m in mons:
        miss_rows.append({"target": tg, "monitor": m, "family": FAMILY.get(m), "n_fail": int(F.sum()),
                          "missed": int((F & ~A[m]).sum()), "missed_share": float((F & ~A[m]).mean() / F.mean()),
                          "unnecessary_alerts_on_ok": int((~F & A[m]).sum()), "n_ok": int((~F).sum())})
    img_m = [m for m in mons if FAMILY.get(m) == "image_only"]
    mod_m = [m for m in mons if FAMILY.get(m) in ("model_dependent", "task_specific")]
    anyimg, anymod = A[img_m].any(axis=1), A[mod_m].any(axis=1)
    cats = {"missed by all monitors": F & ~anyimg & ~anymod, "caught only by model/task signals": F & ~anyimg & anymod,
            "caught only by image-only signals": F & anyimg & ~anymod}
    for c, msk in cats.items():
        miss_rows.append({"target": tg, "monitor": f"[{c}]", "family": "-", "n_fail": int(F.sum()), "missed": int(msk.sum()),
                          "missed_share": float(msk.sum() / max(F.sum(), 1))})
        idx = z[msk].sort_values(["severity", "trial", "sample_id"]).index
        if len(idx):
            pick = idx[np.linspace(0, len(idx) - 1, min(2, len(idx))).astype(int)]
            for i in pick:
                r = z.loc[i]
                examples.append({"target": tg, "category": c, "severity": int(r.severity), "trial": int(r.trial), "sample_id": int(r.sample_id),
                                 "distance_m": float(r.distance_m), "alerted_by": ",".join(m for m in mons if A.at[i, m]) or "none"})
pd.DataFrame(miss_rows).to_csv(REP / "missed_failures_alpha005.csv", index=False)
EX = pd.DataFrame(examples); EX.to_csv(REP / "missed_failure_examples.csv", index=False)
n = len(EX); cols = 3; rws = int(np.ceil(n / cols))
fig, axs = plt.subplots(rws, cols, figsize=(18, 3.6 * rws))
for ax, (_, e) in zip(np.atleast_1d(axs).ravel(), EX.iterrows()):
    rec = f"stop3_clear_0_drift_0p75_trial_{e.trial}" if e.severity == 0 else f"stop3_fog_{e.severity}_drift_0p75_trial_{e.trial}"
    im = Image.open(REPO / f"data/recordings/{rec}/frames/{e.sample_id:04d}.png").convert("RGB")
    dr = ImageDraw.Draw(im)
    if e.target.startswith("lane"):
        dr.line([(0, 410), (1279, 410)], fill=(255, 255, 0), width=2)
    else:
        fr = pd.read_csv(REPO / f"data/recordings/{rec}/frames.csv").set_index("sample_id").loc[e.sample_id]
        if np.isfinite(fr.sign_bbox_x1):
            dr.rectangle([fr.sign_bbox_x1, fr.sign_bbox_y1, fr.sign_bbox_x2, fr.sign_bbox_y2], outline=(255, 255, 0), width=3)
    ax.imshow(im); ax.axis("off")
    ax.set_title(f"{e.target}: {e.category}\nfog{e.severity} t{e.trial} s{e.sample_id} d={e.distance_m:.1f} m | alerts: {e.alerted_by}", fontsize=7)
for ax in np.atleast_1d(axs).ravel()[n:]:
    ax.axis("off")
fig.suptitle("Failure examples by which monitor families alert (alpha 0.05; yellow = 25 m lane row / GT STOP box)")
fig.tight_layout(); fig.savefig(REP / "figures/missed_failure_examples.png", dpi=80)

# ---------------- 3. Fourier ablation figures
s = pd.read_csv(FA / "severity_summary_variants.csv")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for v, g in s.groupby("variant"):
    ax[0].plot(g.severity, g.mean_D / g.mean_D.iloc[0], "o-", label=v)
    ax[1].plot(g.severity, g.mean_D_20_26m / g.mean_D_20_26m.iloc[0], "o-", label=v)
for a, t in zip(ax, ["all M0 positions (samples 51-137)", "20-26 m window (12 positions)"]):
    a.set_yscale("log"); a.set_xlabel("fog severity"); a.set_ylabel("paired L1 distance / clear"); a.set_title(t); a.grid(alpha=0.3); a.legend(fontsize=8)
fig.suptitle("Fourier ablation (one change at a time from O); POST-HOC")
fig.tight_layout(); fig.savefig(FA / "figures/ablation_severity_curves.png", dpi=110); fig.savefig(FA / "figures/ablation_severity_curves.pdf")
b = pd.read_csv(FA / "brightness_sensitivity_frames.csv"); f = pd.read_csv(FA / "brightness_sensitivity_fog_reference.csv").pivot(index="variant", columns="severity", values="mean_paired_l1")
gb = b[b["transform"] == "gain"].groupby("value")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for v in X.VARIANTS:
    ax[0].plot(gb[f"paired_{v}"].mean().index, gb[f"paired_{v}"].mean() / f.loc[v, 30], "o-", label=v)
mg = b[b["transform"] == "matched_gain_fog30"]
for v in X.VARIANTS:
    ax[0].plot(mg.value.mean(), mg[f"paired_{v}"].mean() / f.loc[v, 30], "k*", ms=10)
ax[0].axhline(f.loc["O", 45] / f.loc["O", 30], color="grey", ls=":", label="O: fog45 / fog30")
ax[0].set_xlabel("gain applied to clear images (8-bit, clipped)"); ax[0].set_ylabel("paired distance / fog30 distance"); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3)
ax[0].set_title("Brightness alone vs fog (star = per-frame gain matching fog30 brightness)")
ax[1].plot(gb.clip_hi_frac.mean().index, gb.clip_hi_frac.mean() * 100, "o-", label="pixels clipped at 255 (%)")
for c in ("contrast", "darkchannel", "brightness"):
    ax[1].plot(gb[c].mean().index, gb[c].mean() / gb[c].mean().loc[1.0], "s--", label=f"{c} / unmodified")
ax[1].set_xlabel("gain"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3); ax[1].set_title("Clipping and image-only monitor response")
fig.tight_layout(); fig.savefig(FA / "figures/brightness_sensitivity.png", dpi=110); fig.savefig(FA / "figures/brightness_sensitivity.pdf")
print("figures done")
