"""M1-Lane report (scdf env: matplotlib). Reads frozen protocol, validation and analysis/run_1; writes report/.
All numbers are generated from the saved tables; interpretation sentences are rule-based and conservative."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
PRIMARY_DEP = ["img_contrast", "img_darkchannel", "img_specdist", "img_brightness_absz",
               "lane_pexist_far", "lane_margin_far", "lane_width_instability"]
FAMILY_ORDER = ["image_only", "decision_coupled", "output_consistency", "oracle", "random_baseline", "output_derived"]


def _rj(p):
    return json.loads(Path(p).read_text())


def fmt(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return f"{x:.{d}f}"


def md_table(df, cols, heads=None, d=3):
    heads = heads or cols
    out = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt(r[c], d) if not isinstance(r[c], str) else r[c] for c in cols) + " |")
    return "\n".join(out)


def build(P, cfg, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = P.report
    if (out / "M1_LANE_REPORT.md").exists():
        print("report exists"); return
    figd = out / "figures"
    figd.mkdir(parents=True, exist_ok=True)
    fz = _rj(P.protocol)
    A = P.analysis / "run_1"
    va, vb = _rj(P.validation / "validate_a.json"), _rj(P.validation / "validate_b.json")
    det = _rj(P.analysis / "determinism.json")
    summ = _rj(A / "summary.json")
    perf = pd.read_csv(A / "lane_performance.csv")
    prr = pd.read_csv(A / "prevalence_per_route.csv")
    ptown = pd.read_csv(A / "prevalence_per_town_evaluation.csv")
    rr = pd.read_csv(A / "reliable_range.csv")
    M = pd.read_csv(A / "metrics.csv")
    BC = pd.read_csv(A / "bootstrap_ci.csv") if os.path.getsize(A / "bootstrap_ci.csv") > 1 else pd.DataFrame()
    DF = pd.read_csv(A / "paired_differences.csv") if os.path.getsize(A / "paired_differences.csv") > 1 else pd.DataFrame()
    RC = pd.read_csv(A / "risk_coverage.csv") if os.path.getsize(A / "risk_coverage.csv") > 1 else pd.DataFrame()
    RCC = pd.read_csv(A / "risk_coverage_curves.csv") if os.path.getsize(A / "risk_coverage_curves.csv") > 1 else pd.DataFrame()
    LOTO = pd.read_csv(A / "leave_one_town_out.csv") if os.path.getsize(A / "leave_one_town_out.csv") > 1 else pd.DataFrame()
    SENS = pd.read_csv(A / "sensitivity.csv") if os.path.getsize(A / "sensitivity.csv") > 1 else pd.DataFrame()
    AF = pd.read_csv(A / "alerts_frame_level.csv")
    H3 = pd.read_csv(A / "h3_clear_alert_inflation.csv")
    fogs, targets = fz["fogs"], fz["distance_targets_m"]
    ev = perf[perf.role == "evaluation"]
    # ---------------- figures
    figs = []

    def heat(mat, rows, cols, title, fname, annot=None, vmax=1.0, xlabel="fog severity", ylabel=""):
        fig, ax = plt.subplots(figsize=(1.0 + 0.9 * len(cols), 0.8 + 0.42 * len(rows)))
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(cols)), [str(c) for c in cols]); ax.set_yticks(range(len(rows)), [str(r) for r in rows])
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10)
        for i in range(len(rows)):
            for j in range(len(cols)):
                t = annot[i][j] if annot is not None else ("" if not np.isfinite(mat[i, j]) else f"{mat[i, j]:.2f}")
                v = mat[i, j]
                ax.text(j, i, t, ha="center", va="center", fontsize=7, color="white" if np.isfinite(v) and v > 0.6 * vmax else "#222")
        fig.colorbar(im, ax=ax, fraction=0.04)
        fig.tight_layout(); fig.savefig(figd / fname, dpi=130); plt.close(fig)
        figs.append(fname)

    mat = np.full((len(targets), len(fogs)), np.nan); ann = [["" for _ in fogs] for _ in targets]
    for i, t in enumerate(targets):
        for j, f in enumerate(fogs):
            r = ev[(ev.fog == f) & (ev.target_m == t)]
            if len(r):
                mat[i, j] = r.prevalence.iloc[0]; ann[i][j] = f"{int(r.n_fail.iloc[0])}/{int(r.n.iloc[0])}"
    heat(mat, [f"{t} m" for t in targets], fogs, "Failure prevalence, evaluation routes (failures/eligible cells)",
         "fig1_prevalence_fog_distance.png", ann)
    for t in (25, 21):
        e = prr[(prr.role == "evaluation") & (prr.target_m == t)]
        routes = sorted(e.route.unique())
        mat = np.full((len(routes), len(fogs)), np.nan); ann = [["" for _ in fogs] for _ in routes]
        for i, r in enumerate(routes):
            for j, f in enumerate(fogs):
                x = e[(e.route == r) & (e.fog == f)]
                if len(x):
                    mat[i, j] = x.prevalence.iloc[0]; ann[i][j] = f"{int(x.n_fail.iloc[0])}/{int(x.n.iloc[0])}"
        heat(mat, routes, fogs, f"Per-route failure prevalence at {t} m (evaluation routes)", f"fig2_route_prevalence_{t}m.png", ann)
    rmap = {"<9": 0, "n/a": np.nan, "9": 9, "15": 15, "21": 21, "25": 25}
    e = rr[rr.role == "evaluation"]
    routes = sorted(e.route.unique())
    mat = np.full((len(routes), len(fogs)), np.nan); ann = [["" for _ in fogs] for _ in routes]
    for i, r in enumerate(routes):
        for j, f in enumerate(fogs):
            x = e[(e.route == r) & (e.fog == f)]
            if len(x):
                v = str(x.reliable_range_m.iloc[0]); mat[i, j] = rmap.get(v, np.nan); ann[i][j] = v
    heat(mat, routes, fogs, "Reliable detection range (m; failure rate <= 0.10 at every target up to d)",
         "fig3_reliable_range.png", ann, vmax=25)
    if len(BC):
        sup = BC.drop_duplicates(["stratum", "key"])
        keys = [(r.stratum, r.key) for r in sup.itertuples()]
        mons = [m for m in PRIMARY_DEP] + ["fog_oracle", "distance_oracle", "random"]
        nc = min(4, len(keys)); nr = int(np.ceil(len(keys) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(3.4 * nc + 1.5, 3.9 * nr + 0.5), sharey=True, squeeze=False)
        for ax in axes.flat[len(keys):]:
            ax.axis("off")
        for ax, (s, k) in zip(axes.flat, keys):
            b = BC[(BC.stratum == s) & (BC.key == k)].set_index("monitor")
            m = M[(M.stratum == s) & (M.key == k)].set_index("monitor")
            for yi, mn in enumerate(mons):
                if mn not in b.index:
                    continue
                fam = b.loc[mn, "family"]
                col = OKABE[FAMILY_ORDER.index(fam) % len(OKABE)]
                ax.plot([b.loc[mn, "auroc_ci_lo"], b.loc[mn, "auroc_ci_hi"]], [yi, yi], color=col, lw=2, solid_capstyle="round")
                ax.plot(m.loc[mn, "auroc"], yi, "o", color=col, ms=6, mec="white", mew=1.5)
            ax.axvline(0.5, color="#999", lw=1, ls=":")
            ax.set_xlim(0, 1); ax.set_title(f"{s}\n{k} (n_fail {int(b.n_fail.iloc[0])}/{int(b.n.iloc[0])})", fontsize=8)
            ax.set_xlabel("AUROC (route-bootstrap 95% CI)"); ax.grid(axis="x", color="#eee")
        for row in axes:
            row[0].set_yticks(range(len(mons)), mons, fontsize=8)
        handles = [plt.Line2D([], [], color=OKABE[FAMILY_ORDER.index(f)], marker="o", lw=2, label=f) for f in FAMILY_ORDER[:5]]
        fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.06 / nr, 1, 1)); fig.savefig(figd / "fig4_auroc_supported_strata.png", dpi=130); plt.close(fig)
        figs.append("fig4_auroc_supported_strata.png")
    if len(RCC):
        key = BC.sort_values("n_fail", ascending=False).iloc[0][["stratum", "key"]].tolist() if len(BC) else None
        if key:
            c = RCC[(RCC.stratum == key[0]) & (RCC.key == key[1])]
            fig, ax = plt.subplots(figsize=(6.4, 4.2))
            show = ["img_contrast", "img_darkchannel", "img_specdist", "lane_pexist_far", "lane_width_instability", "random"]
            for i, mn in enumerate(show):
                x = c[c.monitor == mn]
                ax.plot(x.coverage, x.selective_risk, lw=2, color=OKABE[i], label=mn)
            ax.set_xlabel("coverage (frames kept, lowest monitor score first)"); ax.set_ylabel("selective failure risk")
            ax.set_title(f"Risk-coverage, {key[0]} {key[1]} (evaluation routes)", fontsize=10)
            ax.grid(color="#eee"); ax.legend(fontsize=8, frameon=False)
            fig.tight_layout(); fig.savefig(figd / "fig5_risk_coverage.png", dpi=130); plt.close(fig)
            figs.append("fig5_risk_coverage.png")
    af = AF[(AF.alpha == 0.05) & AF.monitor.isin(PRIMARY_DEP)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, fam in zip(axes, ["image_only", "decision_coupled", "output_consistency"]):
        for i, mn in enumerate([m for m in PRIMARY_DEP if af[af.monitor == m].family.eq(fam).any()]):
            x = af[af.monitor == mn].sort_values("fog")
            ax.plot(x.fog, x.alert_rate, "-o", lw=2, ms=4, color=OKABE[i], label=mn)
        ax.axhline(0.05, color="#999", ls=":", lw=1); ax.set_title(fam, fontsize=10); ax.set_xlabel("fog severity")
        ax.grid(color="#eee"); ax.legend(fontsize=7, frameon=False)
    axes[0].set_ylabel("realised alert rate (alpha = 0.05)")
    fig.tight_layout(); fig.savefig(figd / "fig6_alert_rates.png", dpi=130); plt.close(fig)
    figs.append("fig6_alert_rates.png")
    # ---------------- M0/L1 comparison (development route, original rendering; NOT pooled)
    m0cmp = None
    if (Path(P.root).parents[0] / "monitoring/m0/run_1/labels.csv").exists():
        m0l = pd.read_csv(Path(P.root).parents[0] / "monitoring/m0/run_1/labels.csv")
        rows = []
        for t, tg in ((25, "lane_fail_25"), (21, "lane_fail_21")):
            x = m0l[m0l.target == tg].groupby("severity").fail.agg(["sum", "size"])
            for f in fogs:
                e_ = ev[(ev.fog == f) & (ev.target_m == t)]
                rows.append({"target_m": t, "fog": f,
                             "M0_L1_dev_route": f"{int(x.loc[f, 'sum'])}/{int(x.loc[f, 'size'])}" if f in x.index else "-",
                             "M1_eval_routes": f"{int(e_.n_fail.iloc[0])}/{int(e_.n.iloc[0])}" if len(e_) else "-"})
        m0cmp = pd.DataFrame(rows)
        m0m = pd.read_csv(Path(P.root).parents[0] / "monitoring/m0/run_1/metrics.csv")
        name = {"img_contrast_full": "img_contrast", "img_darkchannel_full": "img_darkchannel",
                "img_specdist_pooled_full": "img_specdist", "img_brightness_absz_full": "img_brightness_absz"}
        aur = []
        for f in fogs:
            for mn0, mn1 in list(name.items()) + [("lane_pexist_far", "lane_pexist_far"), ("lane_margin_far", "lane_margin_far"),
                                                  ("lane_width_instability", "lane_width_instability")]:
                a0 = m0m[(m0m.target == "lane_fail_25") & (m0m.stratum == "fog") & (m0m.key.astype(str) == str(f)) & (m0m.monitor == mn0)]
                a1 = M[(M.stratum == "fog_x_distance") & (M.key == f"{f}|25") & (M.monitor == mn1)]
                if len(a0) or len(a1):
                    aur.append({"fog": f, "monitor": mn1, "M0_auroc_25m": a0.auroc.iloc[0] if len(a0) else np.nan,
                                "M0_supported": bool(a0.supported.iloc[0]) if len(a0) else False,
                                "M1_auroc_25m": a1.auroc.iloc[0] if len(a1) else np.nan,
                                "M1_supported": bool(a1.supported.iloc[0]) if len(a1) else False})
        m0aur = pd.DataFrame(aur)
    # ---------------- markdown
    ver = fz["routes"]
    L = []
    L.append("# M1-Lane (full experiment): report\n")
    L.append(f"Config `{fz['config_name']}`; protocol frozen {fz['frozen_utc']} before acquisition (`frozen/protocol_frozen.json`). "
             "Auto-generated from saved tables. Evaluation results come from held-out evaluation routes only, and the "
             "development-route results (M0/L1, original rendering) are shown side by side and never pooled.\n")
    L.append("## 1. Design (frozen)\n")
    L.append(f"* Rendering: P1 (histogram auto-exposure, motion blur 0, wind 0, {fz['P1']['settle_ticks']} settle ticks, "
             f"{fz['P1']['warmup_ticks_first_pose']} warm-up ticks, far-to-near order, fresh server per batch). {fz['n_poses']} poses "
             f"(0.5 m) per route; fogs {fogs}; distance targets {targets} m (+-0.5 m bands, rows fixed from geometry).")
    L.append(f"* Routes: {sum(r['role'] == 'calibration' for r in ver)} calibration (pilot routes; normalisation and thresholds only), "
             f"{sum(r['role'] == 'evaluation' for r in ver)} evaluation routes from the seeded, town-stratified draw "
             f"(>= {cfg['min_elig_25']} eligible 25 m frames each).")
    rt = pd.DataFrame([{"route": r["route"], "role": r["role"], "town": r["town"], "road": r["road_id"], "lane": r["lane_id"],
                        "rows 9/15/21/25": "/".join(str(r["rows"][str(t)]) for t in targets),
                        "eligible 9/15/21/25": "/".join(str(r["eligible_cells"][str(t)]) for t in targets)} for r in ver])
    L.append(md_table(rt, list(rt.columns)) + "\n")
    L.append(f"* Batches: {fz['n_batches']} ({fz['n_renders']} renders), including "
             f"{sum(b['session'] == 2 for b in fz['batches'])} independent-session repeat batches on the other GPU.\n")
    L.append("## 2. Acquisition and validation gates\n")
    g = [("VA1 completeness / hashes", va["VA1_completeness"]["PASS"],
          f"{va['VA1_completeness']['manifests']}/{va['VA1_completeness']['planned_batches']} batches, "
          f"{va['VA1_completeness']['images_checked']} PNGs re-hashed, {va['VA1_completeness']['n_hash_mismatch']} mismatches"),
         ("VA2 geometry", va["VA2_geometry"]["PASS"], f"max camera error {va['VA2_geometry']['max_cam_err_m']:.2e} m"),
         ("VA3 image render stability", va["VA3_render_stability_images"]["PASS"],
          f"{va['VA3_render_stability_images']['pairs']} repeat pairs; P95 noise/signal " +
          ", ".join(f"{k} {v:.4f}" for k, v in va["VA3_render_stability_images"]["p95_noise_to_signal"].items())),
         ("VB1 label render stability", vb["VB1_render_stability_labels"]["PASS"],
          f"{vb['VB1_render_stability_labels']['label_flips']} label flips / {vb['VB1_render_stability_labels']['repeat_cell_pairs']} "
          f"repeat cells ({fmt(vb['VB1_render_stability_labels']['failures_mean_per_session'], 1)} failures); UFLD success flips "
          f"{vb['VB1_render_stability_labels']['ufld_success_flips']}"),
         ("VB2 clear 9 m availability", vb["VB2_sanity"]["PASS"],
          "min " + fmt(min(v["availability"] for v in vb["VB2_sanity"]["clear_availability_9m"].values()))),
         ("VB3 inference", vb["VB3_inference"]["PASS"],
          f"checkpoint SHA ok {vb['VB3_inference']['S1']['sha256_ok']}; re-run mismatches {vb['VB3_inference']['mismatches']} "
          f"on {vb['VB3_inference']['determinism_subset_images']} images"),
         ("VB4 leakage", summ["leakage"]["PASS"], "no GT columns in score tables; normalisation from calibration routes only"),
         ("Evaluation determinism", det["PASS"], f"{sum(det['per_file'].values())}/{len(det['per_file'])} files byte-identical")]
    L.append(md_table(pd.DataFrame(g, columns=["gate", "pass", "evidence"]).assign(**{"pass": lambda d: d["pass"].map({True: "PASS", False: "FAIL"})}),
                      ["gate", "pass", "evidence"]) + "\n")
    L.append("## 3. Lane performance (evaluation routes, session 1)\n")
    L.append("![prevalence](figures/fig1_prevalence_fog_distance.png)\n")
    e2 = ev.copy()
    e2["prev_ci"] = [f"{fmt(a)}-{fmt(b)}" for a, b in zip(e2.prev_ci_lo, e2.prev_ci_hi)]
    L.append(md_table(e2.sort_values(["target_m", "fog"]), ["target_m", "fog", "n", "n_routes", "availability", "geom_valid_rate", "n_fail",
                                                            "prevalence", "prev_ci", "err_median_m", "err_p90_m", "missing_share_of_failures"],
                      ["target m", "fog", "cells", "routes", "availability", "geom valid", "failures", "prevalence",
                       "route-boot 95% CI", "median |err| m (cond.)", "P90 |err| m", "missing share of failures"]) + "\n")
    L.append(f"H1 (failures are missing outputs): share of evaluation failures with no available output = "
             f"{fmt(summ['H1_missing_share_of_failures_eval'])}.\n")
    L.append("Reliable detection range per route and fog:\n\n![range](figures/fig3_reliable_range.png)\n")
    L.append("Per-route prevalence (25 m and 21 m):\n\n![r25](figures/fig2_route_prevalence_25m.png)\n![r21](figures/fig2_route_prevalence_21m.png)\n")
    pt = ptown[ptown.target_m == 25].pivot_table(index="town", columns="fog", values="prevalence")
    L.append("Per-town failure prevalence at 25 m (evaluation routes):\n")
    L.append(md_table(pt.reset_index(), ["town"] + list(pt.columns), ["town"] + [f"fog {c}" for c in pt.columns]) + "\n")
    cal = perf[(perf.role == "calibration") & (perf.target_m == 25)]
    L.append("Calibration routes (for reference only, not evaluation): 25 m failures by fog " +
             ", ".join(f"{int(r.fog)}: {int(r.n_fail)}/{int(r.n)}" for r in cal.itertuples()) + ".\n")
    L.append("## 4. Monitoring (evaluation routes; thresholds/normalisation from calibration routes)\n")
    sup = pd.DataFrame(summ["supported_strata"])
    if len(sup):
        L.append(f"Supported strata (>= 30/30, failures in >= 3 routes from >= 2 towns): {len(sup)}.\n")
        L.append(md_table(sup, ["stratum", "key", "n", "n_fail", "n_ok", "prevalence", "routes_with_fail", "towns_with_fail"]) + "\n")
    else:
        L.append("**No stratum met the support rule; no monitoring performance claims are made.**\n")
    uns = M[(~M.supported)].drop_duplicates(["stratum", "key"])
    uns = uns[uns.stratum == "fog_x_distance"]
    L.append(f"Unsupported fog x distance strata: {len(uns)} of {len(fogs) * len(targets)} "
             "(counts in `analysis/run_1/metrics.csv`).\n")
    if len(BC):
        L.append("![auroc](figures/fig4_auroc_supported_strata.png)\n")
        for fam in ["image_only", "decision_coupled", "output_consistency", "oracle", "random_baseline"]:
            b = BC[BC.family == fam].merge(M[["stratum", "key", "monitor", "auroc", "auprc"]], on=["stratum", "key", "monitor"])
            if not len(b):
                continue
            b["AUROC (95% CI)"] = [f"{fmt(x)} ({fmt(l)}-{fmt(h)})" for x, l, h in zip(b.auroc, b.auroc_ci_lo, b.auroc_ci_hi)]
            b["AUPRC (95% CI)"] = [f"{fmt(x)} ({fmt(l)}-{fmt(h)})" for x, l, h in zip(b.auprc, b.auprc_ci_lo, b.auprc_ci_hi)]
            L.append(f"### {fam}\n")
            L.append(md_table(b, ["stratum", "key", "monitor", "prevalence", "AUROC (95% CI)", "AUPRC (95% CI)"]) + "\n")
        if len(DF):
            d = DF[DF.monitor.isin(PRIMARY_DEP)].copy()
            d["sig"] = np.where(d.d_auroc_ci_lo > 0, "better", np.where(d.d_auroc_ci_hi < 0, "worse", "n.s."))
            piv = d.groupby(["family", "reference", "sig"]).size().unstack(fill_value=0).reset_index()
            L.append("Paired route-bootstrap AUROC differences (deployable primary monitors vs references; count of "
                     "monitor x stratum pairs whose 95% CI is above / below / spans 0):\n")
            L.append(md_table(piv, list(piv.columns)) + "\n")
    if len(RC):
        r_ = RC[RC.monitor.isin(PRIMARY_DEP + ["random", "fog_oracle", "distance_oracle"])]
        L.append("Risk-coverage (supported strata):\n")
        L.append(md_table(r_, ["stratum", "key", "monitor", "aurc", "aurc_oracle", "excess_aurc", "risk_at_80", "risk_at_90", "risk_full"]) + "\n")
        if "fig5_risk_coverage.png" in figs:
            L.append("![rc](figures/fig5_risk_coverage.png)\n")
    L.append("### Alert budgets\n")
    L.append("![alerts](figures/fig6_alert_rates.png)\n")
    h = H3[H3.alpha == 0.05]
    L.append("H3, clear-weather realised alert rate on evaluation routes at alpha = 0.05 (thresholds from calibration clear):\n")
    L.append(md_table(h, ["monitor", "family", "clear_alert_rate_eval", "ci_lo", "ci_hi", "ratio_to_alpha"]) + "\n")
    if len(LOTO):
        lo = LOTO[LOTO.monitor.isin(PRIMARY_DEP)].groupby(["stratum", "key", "monitor"]).agg(
            auroc_lo_min=("auroc_lo", "min"), auroc_lo_max=("auroc_lo", "max"), towns=("left_out_town", "nunique")).reset_index()
        lo = lo.merge(M[["stratum", "key", "monitor", "auroc"]], on=["stratum", "key", "monitor"])
        L.append("### Town-level sensitivity (leave one evaluation town out)\n")
        L.append(md_table(lo, ["stratum", "key", "monitor", "auroc", "auroc_lo_min", "auroc_lo_max", "towns"]) + "\n")
    if len(SENS):
        s_ = SENS[SENS.monitor.isin(PRIMARY_DEP)].merge(M[["stratum", "key", "monitor", "auroc"]], on=["stratum", "key", "monitor"])
        s_["d_auroc"] = s_.auroc_v - s_.auroc
        agg = s_.groupby("variant").agg(cells_removed_max=("n", "max"), max_abs_d_auroc=("d_auroc", lambda x: x.abs().max())).reset_index()
        agg["cells_removed_max"] = s_.assign(rm=s_.n - s_.n_v).groupby("variant").rm.max().values
        L.append("### Near-tie and render-unstable sensitivity\n")
        L.append(md_table(agg, ["variant", "cells_removed_max", "max_abs_d_auroc"]) + "\n")
    L.append("## 5. Comparison with M0/L1 (development route, original rendering; NOT pooled)\n")
    L.append("Original M0/L1 images used 1 settle tick and wind 10 (render-history sensitive; pilot PG4 showed that the three "
             "original Fog30 25 m failures disappear under P1). The columns are separate experiments.\n")
    if m0cmp is not None:
        L.append(md_table(m0cmp, ["target_m", "fog", "M0_L1_dev_route", "M1_eval_routes"],
                          ["target m", "fog", "M0/L1 dev route failures/cells", "M1 evaluation routes failures/cells"]) + "\n")
        if len(m0aur):
            L.append("AUROC at 25 m within fog (M0 stratum = fog on the 25 m row; M1 = fog x 25 m on evaluation routes):\n")
            L.append(md_table(m0aur, ["fog", "monitor", "M0_auroc_25m", "M0_supported", "M1_auroc_25m", "M1_supported"]) + "\n")
    L.append("## 6. Negative findings (rule-based)\n")
    neg = []
    if not len(sup):
        neg.append("No fog x distance stratum met the support rule.")
    zero = ev[(ev.n_fail == 0)]
    neg.append(f"{len(zero)} of {len(ev)} fog x distance cells on evaluation routes have zero failures "
               f"(including clear weather at all distances: {bool(ev[ev.fog == 0].n_fail.sum() == 0)}).")
    if len(BC):
        bb = BC[BC.monitor.isin(PRIMARY_DEP)]
        ns = bb[(bb.auroc_ci_lo <= 0.5) & (bb.auroc_ci_hi >= 0.5)]
        neg.append(f"{len(ns)} of {len(bb)} deployable primary monitor x supported-stratum AUROC CIs include 0.5.")
    infl = H3[(H3.alpha == 0.05) & (H3.ci_lo > 0.05)]
    if len(infl):
        neg.append("Clear-weather alert budget exceeded (CI above alpha = 0.05) for: " + ", ".join(infl.monitor) + ".")
    rf = prr[(prr.role == "evaluation") & (prr.target_m == 25)].groupby("route").n_fail.sum()
    neg.append(f"Evaluation routes with no 25 m failure at any fog: {int((rf == 0).sum())} of {len(rf)}.")
    L += [f"* {x}" for x in neg]
    L.append("\n## 7. Limitations\n")
    L += ["* One renderer (CARLA 0.9.16) and its asset style; route-level independence only within CARLA; straight 3.5 m "
          "(Town07 3.2 m) marked lanes; synthetic homogeneous fog; one lane model (UFLD-v2 culane_res18, frozen).",
          "* Towns are few (evaluation towns listed above), so town effects are only probed by leave-one-town-out; route and "
          "town effects remain partly confounded.",
          "* P1 removes wind animation and stabilises exposure; numbers are not comparable pixel-for-pixel with M0/L1.",
          "* Labels depend on the L1 rule (0.30 m centre tolerance); near-tie cells exist and are reported as sensitivity.",
          "* Monitors were pre-registered from M0; no monitor was tuned on evaluation routes. Results are descriptive for "
          "this simulator and do not establish real-world validity.\n"]
    L.append("## 8. Reproducibility\n")
    L.append(f"* Code SHA-256 checked at every stage against the frozen protocol; env pip-freeze hashes recorded; UFLD checkpoint "
             f"{fz['ufld_checkpoint_sha256'][:16]}...; CARLA {fz['carla']['version']}.")
    L.append(f"* Every render has a manifest with per-PNG SHA-256 (`manifests/`); evaluation run twice, byte-identical: {det['PASS']}.")
    L.append(f"* Route-cluster bootstrap B = {cfg['bootstrap']}, seeds derived from {cfg['seed']}.\n")
    tmp = out / ".M1_LANE_REPORT.md.tmp"
    tmp.write_text("\n".join(L))
    os.replace(tmp, out / "M1_LANE_REPORT.md")
    print("report written", out / "M1_LANE_REPORT.md", len(figs), "figures")
