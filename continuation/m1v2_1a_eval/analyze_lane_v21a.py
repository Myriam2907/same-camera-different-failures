"""M1 v2.1a-Lane gates + confirmatory analysis (CPU, env scdf-carla). FROZEN before any inference output is read.
Protocol M1V2_1_LANE_PROTOCOL.json (sha 491ba214...) + amendment M1V2_1A_LANE_AMENDMENT.json (renders) + the analysis
decisions below (user, 2026-11-21, chosen BEFORE any model output was read; recorded in frozen/analysis_plan.json).

Labels (protocol "labels"): eligible cells = frozen GT cells with E1-E4 eligible (frozen/lane_gt_cells.csv.gz, computed
from the rendered route CSVs). Primary label: curve-aware perpendicular lateral error on the local road plane
(audit_r1.perp_label, r1), fail unless available AND valid width/straddle AND err <= tau, tau = 0.30 m. Sensitivity:
tau 0.15 / 0.50 and the frozen row-scaled label (m1lane.pipeline.label_cells). Inference pass 1 is analysed.

Gates, in the frozen order:
  L-G3 label flips (decision "strict per fog"): per route x model x fog in {0, 60}: flips = eligible cells (all 6 distances,
       50 poses) whose primary label differs between sessions A and B; pass iff flips <= 1 % of eligible cells AND
       flips <= 5 % of failure cells (cells failing in A or B; 0 failure cells -> 0 flips -> pass). A route fails L-G3 if
       its pixel part failed (acquisition_checks.json) or any model x fog fails; failing routes are excluded by rule.
       Stopping rule: > 25 % of the 28 routes fail -> all lane results descriptive.
  L-G4 inference reproducibility: pass1 and pass2 CSVs byte-identical per model. Failure -> stop (no analysis).
  L-G5 model sanity (decision "N/A where undefined"): PG6r criteria (r1 gate6, thresholds continuation.lane_eval.config.GATE)
       on each calibration route (I032_Town04_mild_curve, I126_Town06_mild_curve), fog 0, session A, eligible 9 m cells.
       A criterion whose GT input has zero variance (std < 0.01 px; I126 9 m GT std is 6e-4 px float noise,
       I032 7.2 px - set from GT only) is NOT EVALUABLE on that route: beats_trivial
       (std gt_x), corr_left (std gt_left_x), corr_right (std gt_right_x); all other criteria apply unchanged. A model
       must pass every evaluable criterion on both routes; a failing model is excluded from H-L1/H-L2.
  L-G6 support: >= 12 confirmatory routes from >= 4 towns remain after L-G3; otherwise descriptive only.
  L-G7 leakage: applies to monitoring (Q3), which is not run here -> not applicable.
Confirmatory (only if L-G4 pass, L-G3 stopping rule not triggered, L-G6 met):
  H-L1 (per L-G5-passing model; Holm over the models tested): route-level d_r = correctness(fog 0) - mean over fogs
       60/75/90 of correctness(fog), on in-band (|heading_rel| <= 10 deg) eligible cells at 21/25/30 m, session A, primary
       label; one-sided exact sign-flip permutation test of mean(d_r) > 0 (all 2^n sign patterns); routes without in-band
       cells cannot contribute and are listed.
  H-L2 (UFLD vs CLRNet, UFLD vs LaneATT; Holm over the comparisons tested): e_r = d_r(UFLD) - d_r(other); one-sided
       exact sign-flip test of mean(e_r) > 0.
  Effect sizes: mean route-level difference; route-cluster bootstrap 95 % CI and town-cluster bootstrap 95 % CI
       (B = 10,000, seed 20261121, percentile); leave-one-town-out direction check.
Secondary (descriptive): per tier, per distance, out-of-band clear-weather floor (|heading| > 10 deg), tau / row-label
       sensitivity, descriptive routes, availability.
Writes results_continuation/m1v2_1a_lane_eval/analysis/*. Usage: python analyze_lane_v21a.py
"""
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.home() / "Do_with_collected_data/scdf"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "continuation/m1v2_r1"))
RC = REPO / "results_continuation"
OUT = Path(os.environ.get("LANE_EVAL_OUT", RC / "m1v2_1a_lane_eval"))   # override only for the synthetic smoke test
AN = OUT / "analysis"
MODELS = ["ufld", "clrnet", "laneatt"]
NAMES = {"ufld": "UFLD-v2", "clrnet": "CLRNet R18", "laneatt": "LaneATT R18"}
CAL = ["I032_Town04_mild_curve", "I126_Town06_mild_curve"]
FAR = [21, 25, 30]
FOG_HI = [60, 75, 90]
SEED, B = 20261121, 10000
TAUS = [0.15, 0.30, 0.50]
ZERO_VAR_PX = 0.01


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jdump(p, o):
    Path(p).write_text(json.dumps(o, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))


# ------------------------------------------------------------------ statistics
def signflip_p(d):
    """one-sided exact sign-flip permutation p for mean(d) > 0 (all 2^n patterns)."""
    d = np.asarray(d, float); n = len(d)
    if n == 0:
        return None
    obs, total, cnt = d.mean(), 1 << n, 0
    bits = np.arange(n, dtype=np.int64)
    step = 1 << min(n, 16)
    for s in range(0, total, step):
        idx = np.arange(s, min(s + step, total), dtype=np.int64)
        sg = 1 - 2 * ((idx[:, None] >> bits) & 1)
        cnt += int(((sg @ d) / n >= obs - 1e-12).sum())
    return cnt / total


def holm(ps):
    keys = [k for k in ps if ps[k] is not None]
    order = sorted(keys, key=lambda k: ps[k]); m = len(order); adj, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k])); adj[k] = run
    return adj


def effect(d, towns, rng):
    d = np.asarray(d, float); towns = np.asarray(towns)
    n = len(d)
    rb = np.array([d[rng.integers(0, n, n)].mean() for _ in range(B)])
    ut = np.unique(towns); bt = []
    for _ in range(B):
        pick = rng.choice(ut, len(ut), replace=True)
        bt.append(np.concatenate([d[towns == t] for t in pick]).mean())
    loto = {t: float(d[towns != t].mean()) for t in ut}
    return {"n_routes": n, "n_towns": int(len(ut)), "mean": float(d.mean()), "median": float(np.median(d)),
            "n_positive": int((d > 0).sum()), "n_zero": int((d == 0).sum()), "n_negative": int((d < 0).sum()),
            "route_boot_ci95": [float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))],
            "town_boot_ci95": [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))],
            "leave_one_town_out_mean": loto, "loto_same_sign_all": bool(all(np.sign(v) == np.sign(d.mean()) for v in loto.values()))}


# ------------------------------------------------------------------ labels
def build_labels():
    import audit_r1 as AR
    GR, PL = AR.GR, AR.PL
    cells = pd.read_csv(OUT / "frozen/lane_gt_cells.csv.gz")
    e = cells[cells.eligible == 1].set_index(["unit", "pose", "target_m"])
    M = pd.read_csv(RC / "m1v2_1a_lane/frozen/route_manifest.csv")
    routes = {r: pd.read_csv(RC / "m1v2_r2/lane_design/routes" / f"{r}_route.csv") for r in M.route}
    X = pd.concat([pd.read_csv(OUT / "inference" / f"lane_{m}_pass1.csv") for m in MODELS], ignore_index=True)
    X = X.merge(e.reset_index(), on=["unit", "pose", "target_m"], suffixes=("", "_gt"), validate="many_to_one")
    assert (X.row_y == X.row_y_gt).all(), "inference row_y differs from frozen GT row"
    per = X.groupby("model").size().to_dict()
    assert all(v == len(e) * 9 for v in per.values()) and len(per) == 3, f"incomplete label table {per} vs {len(e)} x 9"
    err = np.full(len(X), np.nan); valid = np.zeros(len(X), int)
    for (u, k, t), idx in X.groupby(["unit", "pose", "target_m"]).indices.items():
        g = e.loc[(u, k, t)]
        fr = GR.pose_frame(routes[u].iloc[k])
        er, va, _, _, _ = AR.perp_label(routes[u], fr, g.row_y, GR.road_plane(g), X.left_x.to_numpy()[idx], X.right_x.to_numpy()[idx], g.lane_width_m)
        err[idx], valid[idx] = er, va
    X["err_perp_m"], X["valid_perp"] = err, valid
    for tau in TAUS:
        X[f"fail_perp_{tau:.2f}"] = (~(np.isfinite(err) & (valid == 1) & (err <= tau))).astype(int)
    av, vr, er_row, fr_row = PL.label_cells(X)
    X["available"], X["fail_row"] = av.values, fr_row.values
    X["fail"] = X["fail_perp_0.30"]
    X["inband"] = (X.heading_rel_deg.abs() <= 10).astype(int)
    keep = ["model", "unit", "fog", "session", "pose", "target_m", "row_y", "left_x", "right_x", "gt_x", "gt_left_x", "gt_right_x",
            "heading_rel_deg", "inband", "available", "valid_perp", "err_perp_m", "fail", "fail_perp_0.15", "fail_perp_0.50", "fail_row"]
    X[keep].to_csv(AN / "lane_labels_v21a.csv.gz", index=False)
    return X[keep]


# ------------------------------------------------------------------ gates
def lg3(X, acq, M):
    rows = []
    for (m, u, f), g in X[X.fog.isin([0, 60])].groupby(["model", "unit", "fog"]):
        w = g.pivot_table(index=["pose", "target_m"], columns="session", values="fail")
        assert w.notna().all().all() and len(w) == len(g) // 2
        fl = int((w.A != w.B).sum()); fc = int(((w.A == 1) | (w.B == 1)).sum()); n = len(w)
        rows.append({"model": m, "route": u, "fog": int(f), "eligible_cells": n, "failure_cells_A_or_B": fc, "flips": fl,
                     "flip_share_eligible": fl / n, "flip_share_failure": (fl / fc) if fc else 0.0,
                     "pass": bool(fl <= 0.01 * n and (fc == 0 or fl <= 0.05 * fc))})
    T = pd.DataFrame(rows); T.to_csv(AN / "LG3_label_flips.csv", index=False)
    pix_fail = set(acq["LG3_pixel_routes_failing"])
    lab = T.groupby("route")["pass"].all()
    R = M[["route", "town", "tier", "analysis_role"]].copy()
    R["pixel_pass"] = ~R.route.isin(pix_fail); R["label_pass"] = R.route.map(lab).fillna(False).astype(bool)
    R["LG3_pass"] = R.pixel_pass & R.label_pass
    R.to_csv(AN / "LG3_routes.csv", index=False)
    share = float((~R.LG3_pass).mean())
    return T, R, {"pairs": int(len(T)), "pairs_pass": int(T["pass"].sum()), "routes_failing": sorted(R[~R.LG3_pass].route),
                  "routes_failing_label_part": sorted(R[~R.label_pass].route), "routes_failing_pixel_part": sorted(pix_fail),
                  "fail_share_of_28": share, "stopping_rule_gt25pct_triggered": bool(share > 0.25),
                  "total_flips_by_model": T.groupby("model").flips.sum().to_dict(),
                  "max_flip_share_eligible": float(T.flip_share_eligible.max()), "max_flip_share_failure": float(T.flip_share_failure.max())}


def lg4():
    out = {}
    for m in MODELS:
        a, b = OUT / "inference" / f"lane_{m}_pass1.csv", OUT / "inference" / f"lane_{m}_pass2.csv"
        out[m] = {"pass1_sha256": sha(a), "pass2_sha256": sha(b), "identical": sha(a) == sha(b)}
    return {"per_model": out, "PASS": all(v["identical"] for v in out.values())}


def gate6(g, m):
    from continuation.lane_eval import config as LC
    Gt = LC.GATE
    a = g[g.available == 1]
    cx = (a.left_x + a.right_x) / 2
    gw, pw = (a.gt_right_x - a.gt_left_x), (a.right_x - a.left_x)
    std = {"gt_x": float(g.gt_x.std()), "gt_left_x": float(g.gt_left_x.std()), "gt_right_x": float(g.gt_right_x.std())}
    r = {"n": int(len(g)), "availability": float(g.available.mean()), "cond_mae_px": float((cx - a.gt_x).abs().mean()),
         "trivial_mae_px": float((640 - a.gt_x).abs().mean()), "bias_px": float((cx - a.gt_x).mean()),
         "corr_left": float(np.corrcoef(a.left_x, a.gt_left_x)[0, 1]) if len(a) > 2 else np.nan,
         "corr_right": float(np.corrcoef(a.right_x, a.gt_right_x)[0, 1]) if len(a) > 2 else np.nan,
         "straddle": float(((a.left_x < a.gt_x) & (a.gt_x < a.right_x)).mean()), "width_mae_px": float((pw - gw).abs().mean()),
         "width_cv": float(pw.std() / pw.mean()), "gt_width_px": float(gw.mean()), "gt_std_px": std}
    crit = {"availability": r["availability"] >= Gt["availability_min"], "beats_trivial": r["cond_mae_px"] < r["trivial_mae_px"],
            "bias": abs(r["bias_px"]) <= Gt["abs_bias_max_frac_width"] * r["gt_width_px"],
            "corr_left": r["corr_left"] > Gt["boundary_corr_min"], "corr_right": r["corr_right"] > Gt["boundary_corr_min"],
            "straddle": r["straddle"] >= Gt["straddle_min"], "width_mae": r["width_mae_px"] <= Gt["width_mae_max_frac"] * r["gt_width_px"],
            "width_cv": r["width_cv"] <= Gt["width_cv_max"]}
    na = {"beats_trivial": std["gt_x"] < ZERO_VAR_PX, "corr_left": std["gt_left_x"] < ZERO_VAR_PX, "corr_right": std["gt_right_x"] < ZERO_VAR_PX}
    r["criteria"] = {k: ("NOT_EVALUABLE" if na.get(k) else bool(v)) for k, v in crit.items()}
    r["pass"] = bool(all(v is True for v in r["criteria"].values() if v != "NOT_EVALUABLE"))
    return r


def lg5(X):
    out = {}
    for m in MODELS:
        per = {u: gate6(X[(X.model == m) & (X.unit == u) & (X.fog == 0) & (X.session == "A") & (X.target_m == 9)], m) for u in CAL}
        out[m] = {"routes": per, "pass": bool(all(v["pass"] for v in per.values()))}
    return {"per_model": out, "models_passing": [m for m in MODELS if out[m]["pass"]], "PASS_all": bool(all(v["pass"] for v in out.values()))}


# ------------------------------------------------------------------ analysis
def route_d(X, m, routes, label="fail", inband=1, targets=FAR):
    s = X[(X.model == m) & (X.session == "A") & X.unit.isin(routes) & X.target_m.isin(targets)]
    if inband is not None:
        s = s[s.inband == inband]
    c = (1 - s[label]).groupby([s.unit, s.fog]).mean().unstack()
    d = c[0] - c[FOG_HI].mean(axis=1)
    return c, d.dropna()


def main():
    AN.mkdir(parents=True, exist_ok=True)
    plan = json.loads((OUT / "frozen/analysis_plan.json").read_text())
    here = Path(__file__).resolve().parent
    code_ok = {f: sha(here / f) == h for f, h in plan["code_sha256"].items()}
    assert all(code_ok.values()), f"analysis code changed since freeze: {code_ok}"
    M = pd.read_csv(RC / "m1v2_1a_lane/frozen/route_manifest.csv")
    acq = json.loads((RC / "m1v2_1a_lane/analysis/acquisition_checks.json").read_text())
    res = {"utc": now(), "analysis_plan_sha256": sha(OUT / "frozen/analysis_plan.json"), "code_sha_ok": code_ok}
    # frozen order: L-G3 (labels from pass 1), L-G4, L-G5, L-G6
    X = build_labels()
    T3, R3, g3 = lg3(X, acq, M)
    res["L-G3"] = g3
    g4 = lg4(); res["L-G4"] = g4
    g5 = lg5(X); res["L-G5"] = g5
    prim = R3[(R3.analysis_role == "confirmatory") & R3.LG3_pass]
    res["L-G6"] = {"primary_routes_remaining": int(len(prim)), "towns": int(prim.town.nunique()), "routes": sorted(prim.route),
                   "met": bool(len(prim) >= 12 and prim.town.nunique() >= 4)}
    res["L-G7"] = "not applicable (no monitor / Q3 analysis in this stage)"
    confirm = bool(g4["PASS"] and not g3["stopping_rule_gt25pct_triggered"] and res["L-G6"]["met"])
    res["confirmatory_allowed"] = confirm
    res["confirmatory_blockers"] = [b for b, c in (("L-G4 failed (stop)", not g4["PASS"]), ("L-G3 > 25 % routes failed", g3["stopping_rule_gt25pct_triggered"]),
                                                   ("L-G6 not met", not res["L-G6"]["met"])) if c]
    rng = np.random.default_rng(SEED)
    town = M.set_index("route").town
    tier = M.set_index("route").tier
    if not g4["PASS"]:
        jdump(AN / "lane_results.json", res); print(json.dumps(res, indent=1, default=str)); return
    proutes = sorted(prim.route)
    # descriptive tables (always, labelled descriptive when not confirmatory)
    desc = {}
    for m in MODELS:
        c, d = route_d(X, m, sorted(M.route))
        c.assign(d=d, town=c.index.map(town), tier=c.index.map(tier), role=c.index.map(M.set_index("route").analysis_role)).to_csv(AN / f"route_correctness_inband_far_{m}.csv")
        s = X[(X.model == m) & (X.session == "A") & X.unit.isin(proutes)]
        desc[m] = {"by_distance_fog_inband": (1 - s[s.inband == 1].groupby(["target_m", "fog"]).fail.mean()).round(4).unstack().to_dict("index"),
                   "outband_floor_clear_far": float(1 - s[(s.inband == 0) & (s.fog == 0) & s.target_m.isin(FAR)].fail.mean()) if len(s[(s.inband == 0) & s.target_m.isin(FAR)]) else None,
                   "availability_by_fog": s.groupby("fog").available.mean().round(4).to_dict(),
                   "by_tier_mean_d": d[d.index.isin(proutes)].groupby(d[d.index.isin(proutes)].index.map(tier)).mean().round(4).to_dict(),
                   "descriptive_routes_d": d[d.index.isin(M[M.analysis_role == "descriptive"].route)].round(4).to_dict()}
    res["descriptive"] = desc
    if confirm:
        tested = [m for m in MODELS if m in g5["models_passing"]]
        H1, p1 = {}, {}
        for m in tested:
            _, d = route_d(X, m, proutes)
            H1[m] = {"routes_without_inband_cells": sorted(set(proutes) - set(d.index)), "p_one_sided": signflip_p(d.values),
                     **effect(d.values, d.index.map(town).to_numpy(), rng)}
            p1[m] = H1[m]["p_one_sided"]
        for m, a in holm(p1).items():
            H1[m]["p_holm"] = a; H1[m]["reject_at_0.05"] = bool(a <= 0.05)
        H2, p2 = {}, {}
        if "ufld" in tested:
            _, du = route_d(X, "ufld", proutes)
            for o in [m for m in ("clrnet", "laneatt") if m in tested]:
                _, do = route_d(X, o, proutes)
                ee = (du - do).dropna()
                H2[f"ufld_vs_{o}"] = {"p_one_sided": signflip_p(ee.values), **effect(ee.values, ee.index.map(town).to_numpy(), rng)}
                p2[f"ufld_vs_{o}"] = H2[f"ufld_vs_{o}"]["p_one_sided"]
            for k, a in holm(p2).items():
                H2[k]["p_holm"] = a; H2[k]["reject_at_0.05"] = bool(a <= 0.05)
        sens = {}
        for m in tested:
            sens[m] = {}
            for lab in ("fail_perp_0.15", "fail_perp_0.50", "fail_row"):
                _, d = route_d(X, m, proutes, label=lab)
                sens[m][lab] = {"mean_d": float(d.mean()), "n_positive": int((d > 0).sum()), "n": int(len(d)), "p_one_sided_descriptive": signflip_p(d.values)}
        res.update({"H-L1": H1, "H-L2": H2, "sensitivity_descriptive": sens,
                    "models_tested": tested, "models_excluded_by_L-G5": [m for m in MODELS if m not in tested]})
    jdump(AN / "lane_results.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "descriptive"}, indent=1, default=str))


if __name__ == "__main__":
    main()
