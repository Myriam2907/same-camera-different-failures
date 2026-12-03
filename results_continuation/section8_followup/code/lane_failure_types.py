"""Section 8 follow-up F1 (EXPLORATORY, post-hoc, read-only): Lane v2.1a failure types.

Input (frozen, read-only): results_continuation/m1v2_1a_lane_eval/analysis/lane_labels_v21a.csv.gz (primary label
tau 0.30 m; produced by the frozen analyze_lane_v21a.py) and lane_results.json (confirmatory route list after L-G3).
Failure taxonomy of an eligible cell under the primary label (fail = NOT (err finite AND valid_perp AND err <= 0.30)):
  correct        : not fail
  missing_both   : left_x and right_x both absent at the GT row
  missing_left / missing_right : exactly one ego boundary absent
  invalid_geom   : both present, valid_perp == 0 (frozen width/straddle validity failed)
  wrong_pos      : both present, valid, err_perp > 0.30 m
Scope: session A, inference pass 1, 21 confirmatory routes (L-G3 pass). Writes only to
results_continuation/section8_followup/lane/. No inference, no model, no frozen file is modified.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

RC = Path.home() / "Do_with_collected_data/scdf/results_continuation"
SRC = RC / "m1v2_1a_lane_eval/analysis"
OUT = RC / "section8_followup/lane"
OUT.mkdir(parents=True, exist_ok=True)
FAR = [21, 25, 30]
HI = [60, 75, 90]
SEED, B = 20261123, 10000
EXPECT = {"lane_labels_v21a.csv.gz": None, "lane_results.json": "ad1a82f44b378f090fd868bbcead157fd19caf652ecfd109daa2389625f469fc"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


inputs = {f: sha(SRC / f) for f in EXPECT}
assert inputs["lane_results.json"] == EXPECT["lane_results.json"], "lane_results.json changed"
res = json.loads((SRC / "lane_results.json").read_text())
ROUTES = res["L-G6"]["routes"]
assert len(ROUTES) == 21

X = pd.read_csv(SRC / "lane_labels_v21a.csv.gz")
X = X[(X.session == "A") & X.unit.isin(ROUTES)].copy()
lm, rm = X.left_x.isna(), X.right_x.isna()
cat = np.select(
    [X.fail == 0, lm & rm, lm & ~rm, ~lm & rm, X.valid_perp == 0, X.err_perp_m > 0.30],
    ["correct", "missing_both", "missing_left", "missing_right", "invalid_geom", "wrong_pos"], default="other")
X["cat"] = cat
assert (X.cat != "other").all(), X[X.cat == "other"].head()
X["missing"] = X.cat.str.startswith("missing").astype(int)
X["present"] = 1 - X.missing
X["ok"] = (X.cat == "correct").astype(int)
# consistency with the frozen availability column (row-label availability)
xtab = pd.crosstab(X.available, X.missing).to_dict()

CATS = ["correct", "missing_both", "missing_left", "missing_right", "invalid_geom", "wrong_pos"]


def shares(g):
    n = len(g)
    s = g.cat.value_counts().reindex(CATS, fill_value=0)
    out = {"n": n, **{f"n_{c}": int(s[c]) for c in CATS}}
    nf = n - int(s["correct"])
    out["n_fail"] = nf
    out["fail_rate"] = nf / n if n else np.nan
    out["missing_share_of_fail"] = (s[["missing_both", "missing_left", "missing_right"]].sum() / nf) if nf else np.nan
    out["availability_present"] = g.present.mean()
    pres = g[g.present == 1]
    out["cond_correct_given_present"] = pres.ok.mean() if len(pres) else np.nan
    out["median_err_present_m"] = pres.err_perp_m.median() if len(pres) else np.nan
    return pd.Series(out)


# T1: model x inband x distance x fog
T1 = X.groupby(["model", "inband", "target_m", "fog"]).apply(shares).reset_index()
T1.to_csv(OUT / "T1_failure_types_by_model_band_distance_fog.csv", index=False)

# focus set used by H-L1: in-band, 21-30 m
F = X[(X.inband == 1) & X.target_m.isin(FAR)]
T2 = F.groupby(["model", "fog"]).apply(shares).reset_index()
T2.to_csv(OUT / "T2_inband_far_failure_types_by_model_fog.csv", index=False)
T3 = F.groupby(["model", "unit", "fog"]).apply(shares).reset_index()
T3.to_csv(OUT / "T3_inband_far_failure_types_by_model_route_fog.csv", index=False)

# route-level decomposition of the H-L1 statistic: correctness = availability x conditional correctness
rows = []
for (m, u), g in F.groupby(["model", "unit"]):
    def lv(fogs):
        h = g[g.fog.isin(fogs)]
        per = h.groupby("fog").agg(c=("ok", "mean"), a=("present", "mean"))
        cc = h[h.present == 1].groupby("fog").ok.mean().reindex(per.index)
        wrong = h[h.cat.isin(["invalid_geom", "wrong_pos"])].groupby("fog").size().reindex(per.index, fill_value=0) / h.groupby("fog").size()
        miss = h[h.missing == 1].groupby("fog").size().reindex(per.index, fill_value=0) / h.groupby("fog").size()
        return per.c.mean(), per.a.mean(), cc.mean(), wrong.mean(), miss.mean()
    c0, a0, k0, w0, m0 = lv([0]); ch, ah, kh, wh, mh = lv(HI)
    rows.append({"model": m, "unit": u, "town": u.split("_")[1], "tier": "_".join(u.split("_")[2:]),
                 "n_cells_per_fog": int(len(g[g.fog == 0])), "corr_fog0": c0, "corr_hi": ch, "d": c0 - ch,
                 "avail_fog0": a0, "avail_hi": ah, "d_avail": a0 - ah, "condcorr_fog0": k0, "condcorr_hi": kh,
                 "d_condcorr": (k0 - kh) if np.isfinite(k0) and np.isfinite(kh) else np.nan,
                 "wrong_rate_fog0": w0, "wrong_rate_hi": wh, "d_wrong_rate": wh - w0,
                 "missing_rate_fog0": m0, "missing_rate_hi": mh, "d_missing_rate": mh - m0})
R = pd.DataFrame(rows)
R.to_csv(OUT / "T4_route_decomposition_inband_far.csv", index=False)
# check: d reproduces the frozen route correctness CSVs
chk = {}
for m in ["ufld", "clrnet", "laneatt"]:
    fz = pd.read_csv(SRC / f"route_correctness_inband_far_{m}.csv", index_col=0)
    mine = R[R.model == m].set_index("unit").d
    chk[m] = float((fz.loc[mine.index, "d"] - mine).abs().max())
assert all(v < 1e-9 for v in chk.values()), chk

# identity: d = (missing_hi - missing_0) + (wrong_hi - wrong_0)  (fail = missing + wrong); exact per route
R["d_check"] = R.d_missing_rate + R.d_wrong_rate
assert (R.d - R.d_check).abs().max() < 1e-9

rng = np.random.default_rng(SEED)


def boot(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) == 0:
        return [np.nan, np.nan]
    idx = rng.integers(0, len(v), (B, len(v)))
    m = v[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


summary = {"label": "EXPLORATORY post-hoc descriptive (not part of any frozen hypothesis)", "inputs_sha256": inputs,
           "available_vs_missing_crosstab": {str(k): {str(kk): int(vv) for kk, vv in v.items()} for k, v in xtab.items()},
           "frozen_d_reproduced_max_abs_diff": chk, "per_model": {}}
for m, g in R.groupby("model"):
    s = {}
    for col in ["d", "d_missing_rate", "d_wrong_rate", "d_avail", "d_condcorr"]:
        s[col] = {"mean": float(g[col].mean()), "median": float(g[col].median()), "route_boot_ci95": boot(g[col])}
    s["n_routes"] = int(len(g))
    s["n_routes_d_condcorr_defined"] = int(g.d_condcorr.notna().sum())
    s["share_of_mean_d_from_missing"] = float(g.d_missing_rate.mean() / g.d.mean()) if g.d.mean() != 0 else None
    s["routes_wrong_rate_falls_in_fog"] = int((g.d_wrong_rate < 0).sum())
    s["routes_missing_rate_rises_in_fog"] = int((g.d_missing_rate > 0).sum())
    summary["per_model"][m] = s

# pose-matched transitions fog 0 -> each high fog (same route, pose, distance)
key = ["model", "unit", "pose", "target_m"]
f0 = F[F.fog == 0].set_index(key).cat
TR = []
for fg in HI:
    fh = F[F.fog == fg].set_index(key).cat
    j = pd.concat([f0.rename("fog0"), fh.rename("fog_hi")], axis=1, join="inner").reset_index()
    j["fog_hi_level"] = fg
    TR.append(j)
TR = pd.concat(TR)
TRc = TR.groupby(["model", "fog0", "fog_hi"]).size().rename("cells").reset_index()
TRc.to_csv(OUT / "T5_posematched_transitions_fog0_to_fog60_75_90.csv", index=False)
coarse = lambda c: "missing" if c.startswith("missing") else ("correct" if c == "correct" else "wrong")
TR["a"], TR["b"] = TR.fog0.map(coarse), TR.fog_hi.map(coarse)
summary["posematched_transition_shares"] = {
    m: pd.crosstab(g.a, g.b, normalize="index").round(4).to_dict("index") for m, g in TR.groupby("model")}
summary["posematched_transition_counts"] = {
    m: pd.crosstab(g.a, g.b).to_dict("index") for m, g in TR.groupby("model")}

# wrong-geometry character for present outputs: signed lateral error is not stored; report |err| quantiles
E = F[F.present == 1].groupby(["model", "fog"]).err_perp_m.describe(percentiles=[.5, .9]).round(4)
E.to_csv(OUT / "T6_err_perp_present_outputs_by_model_fog.csv")

# overall failure composition (in-band far) per model x fog for the report
comp = T2.set_index(["model", "fog"])[["n", "fail_rate", "missing_share_of_fail", "availability_present", "cond_correct_given_present",
                                       "n_missing_both", "n_missing_left", "n_missing_right", "n_invalid_geom", "n_wrong_pos"]]
summary["inband_far_composition"] = {f"{m}|{f}": {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in r.items()}
                                     for (m, f), r in comp.iterrows()}
(OUT / "lane_failure_summary.json").write_text(json.dumps(summary, indent=1, default=float))
print(json.dumps(summary, indent=1, default=float)[:20000])
