import pandas as pd, json, ast
A = r"C:/UTA/Courses/Fall2026/Computer vision/project/scdf/results_continuation/independent_monitoring/analysis/"
out = []

def ci(s):
    a, b = ast.literal_eval(s)
    return f"[{a:.3f}, {b:.3f}]"

# ---- Table S20: M-H2 and M-H1
h2 = pd.read_csv(A + "M_H2_summary.csv")
h1 = pd.read_csv(A + "M_H1_summary.csv")
nm = {"rfdetr": "RF-DETR", "yolo": "YOLO"}
rows = []
for _, r in h2.iterrows():
    det, op, _v = r.det_op_variant.split("|")
    opn = r"\fpb" if op == "fpb" else "orig."
    holm = f"{r.p_holm_fpb_family:.4f}" if pd.notna(r.p_holm_fpb_family) else "--"
    rows.append(f"M-H2 {nm[det]} {opn} & {r.mean_auroc:.3f} {ci(r.ci_unit_boot)} & {int(r.n_gt_0_5) if 'n_gt_0_5' in r else int(r['n_gt_0.5'])}/{int(r.n_encounters_eligible)} & {r.p_one_sided_signflip:.1e} ({holm})\\\\")
t = r"""
\begin{table}[!htb]
\centering\footnotesize\setlength{\tabcolsep}{2.5pt}
\caption{(\conf/\expl) IMON-1 box-level confidence (M-H2) and decision coupling (M-H1). M-H2: per-encounter AUROC of box
confidence for spurious vs.\ correct accepted boxes, mean over eligible encounters with unit-bootstrap 95\% CI, encounters
with AUROC $>0.5$ / eligible, one-sided exact sign-flip $p$ (Holm over the two \fpb{} tests); original rows descriptive.
M-H1: mean per-encounter AUROC(max.\ confidence) $-$ AUROC(no-box indicator), unit-bootstrap CI; criterion: upper bound
$<0.02$.}
\label{tab:imonh12}
\begin{tabular}{@{}lccc@{}}
\toprule
Test & mean [95\% CI] & $>0.5$ / n & $p$ (Holm)\\
\midrule
""" + "\n".join(rows) + r"""
\midrule
Test & $\Delta$ [95\% CI] & n enc. & criterion met\\
\midrule
"""
for _, r in h1.iterrows():
    det, op = r.det_op.split("|")
    opn = r"\fpb" if op.startswith("fpb") else "orig."
    t += f"M-H1 {nm[det]} {opn} & {r.mean_delta_auroc_maxconf_minus_nobox:+.3f} {ci(r.ci_unit_boot)} & {int(r.n_encounters)} & {'yes' if r['criterion_upper_lt_0.02'] else 'no'}\\\\\n"
t += r"""\bottomrule
\end{tabular}
\end{table}
"""
out.append(t)

# ---- Table S21: pooled AUROC
pl = pd.read_csv(A + "pooled_lane.csv")
ps = pd.read_csv(A + "pooled_stop.csv")
cols = [("z_contrast", "contr."), ("z_dark", "dark"), ("z_spec", "spec."), ("o_dist", "dist."), ("o_fog", "fog"), ("nobox", "no-box"), ("z_maxconf", "conf.")]
def getrow(df, target, mon):
    x = df[(df.target == target) & (df.monitor == mon)]
    return f"{x.auroc.iloc[0]:.2f}" if len(x) else "--"
tgts = [("T-L1_missing|ufld|pooled_fog0-90", pl, "Lane missing, UFLD-v2"),
        ("T-L1_missing|clrnet|pooled_fog0-90", pl, "Lane missing, CLRNet"),
        ("T-L1_missing|laneatt|pooled_fog0-90", pl, "Lane missing, LaneATT"),
        ("T-L2_wrong_given_output|ufld|pooled_fog0-90", pl, "Lane wrong, UFLD-v2 (86 events)"),
        ("T-L2_wrong_given_output|clrnet|pooled_fog0-90", pl, "Lane wrong, CLRNet"),
        ("T-L2_wrong_given_output|laneatt|pooled_fog0-90", pl, "Lane wrong, LaneATT"),
        ("T-S1_miss|yolo|fpb_0.05|pooled_fog0-90", ps, r"STOP miss, YOLO \fpb"),
        ("T-S1_miss|rfdetr|fpb_0.05|pooled_fog0-90", ps, r"STOP miss, RF-DETR \fpb")]
t = r"""
\begin{table*}[!htb]
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\caption{(\expl) IMON-1 pooled AUROC over fogs 0--90 (all units pooled; oracle AUROC is the frozen orientation, the reverse
orientation is $1-$AUROC; the comparison oracle in Table~\mainref{tab:imon} uses the better orientation per unit). Image monitors:
RMS contrast, dark channel, pooled spectral distance (leave-one-town-out calibration). dist.: true-distance oracle; fog: fog-level
oracle; no-box: missing-output baseline; conf.: maximum confidence (STOP only). Lane scores are per cell; ``wrong'' is among
cells with an output.}
\label{tab:imonpooled}
\begin{tabular}{@{}l""" + "c" * len(cols) + r"""@{}}
\toprule
Target & """ + " & ".join(c[1] for c in cols) + r"""\\
\midrule
"""
for tg, df, name in tgts:
    t += name + " & " + " & ".join(getrow(df, tg, c[0]) if (df is ps or c[0] not in ("nobox", "z_maxconf")) else "--" for c in cols) + "\\\\\n"
t += r"""\bottomrule
\end{tabular}
\end{table*}
"""
out.append(t)

# ---- Table S22: within fog vs oracle
w = pd.read_csv(A + "M_H3_within_fog_vs_oracle.csv")
w = w[w.target.str.contains("fpb|T-L")]
w = w[~w.target.str.contains("original")]
mons = [("z_contrast", "contrast"), ("z_dark", "dark channel"), ("z_spec", "spectral")]
t = r"""
\begin{table*}[!htb]
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\caption{(\expl) IMON-1 within-fog comparison (M-H3): mean over eligible units of (image-monitor AUROC within fog 15--90
$-$ better orientation of the distance oracle), with unit-bootstrap 95\% CI. n: units with at least 10 failures and 10
non-failures in some fog stratum. A CI entirely below 0 means the oracle is better. UFLD-v2 wrong outputs have one eligible
route and no CI.}
\label{tab:imonwithin}
\begin{tabular}{@{}lc""" + "c" * len(mons) + r"""@{}}
\toprule
Target & n & """ + " & ".join(m[1] for m in mons) + r"""\\
\midrule
"""
for tg in w.target.unique():
    sub = w[w.target == tg]
    n = int(sub.n_units.iloc[0])
    cells = []
    for m, _ in mons:
        r = sub[sub.monitor == m].iloc[0]
        c = ast.literal_eval(r.ci_unit_boot.replace("nan","float('nan')")) if False else (eval(r.ci_unit_boot, {"nan": float("nan")}) if isinstance(r.ci_unit_boot, str) else (float("nan"),)*2)
        cs = f" [{c[0]:.2f}, {c[1]:.2f}]" if c[0] == c[0] else ""
        cells.append(f"{r.mean_delta_vs_oracle:+.3f}{cs}")
    label = tg.replace("_", " ").replace("|fpb 0.05", r" \fpb").replace("|", ", ").replace("T-L1 missing", "Lane missing").replace("T-L2 wrong given output", "Lane wrong").replace("T-S1 miss", "STOP miss")
    t += f"{label} & {n} & " + " & ".join(cells) + "\\\\\n"
t += r"""\bottomrule
\end{tabular}
\end{table*}
"""
out.append(t)

# ---- Table S23: false alert by fog
al = pd.read_csv(A + "alerts_lane.csv"); a2 = pd.read_csv(A + "alerts_stop.csv")
fogs = [0, 15, 30, 45, 60, 75, 90]
t = r"""
\begin{table*}[!htb]
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\caption{(\expl) IMON-1 false-alert rate among non-failure cells (lane) or frames (STOP) at nominal $\alpha=0.05$, per fog level;
thresholds from fog-0 frames of the other towns (leave-one-town-out). The fog-0 column is the clear-weather false-alert
rate, the realised budget; recall is in \path{analysis/alerts_*.csv}.}
\label{tab:imonalert}
\begin{tabular}{@{}llccccccc@{}}
\toprule
Target & Monitor & """ + " & ".join(str(f) for f in fogs) + r"""\\
\midrule
"""
def block(df, tg, name):
    s = ""
    for m, mn in mons:
        k = m.replace("z_", "")
        x = df[(df.target == tg) & (df.monitor == k) & (df.alpha == 0.05)].set_index("fog").false_alert_rate
        s += f"{name if mn == 'contrast' else ''} & {mn} & " + " & ".join(f"{x[f]:.2f}" for f in fogs) + "\\\\\n"
    return s
for tg, nm_ in [("T-L1_missing|ufld", "Lane missing, UFLD-v2"), ("T-L1_missing|clrnet", "Lane missing, CLRNet"), ("T-L1_missing|laneatt", "Lane missing, LaneATT")]:
    t += block(al, tg, nm_) + "\\midrule\n"
t += block(a2, "T-S1_miss|yolo|fpb_0.05", r"STOP miss, YOLO \fpb") + "\\midrule\n"
t += block(a2, "T-S1_miss|rfdetr|fpb_0.05", r"STOP miss, RF-DETR \fpb")
t += r"""\bottomrule
\end{tabular}
\end{table*}
"""
out.append(t)

open(r"<SCRATCH_DIR>/work/imon_tables.tex", "w", encoding="utf8").write("\n".join(out))
print("\n".join(out)[:6000])
