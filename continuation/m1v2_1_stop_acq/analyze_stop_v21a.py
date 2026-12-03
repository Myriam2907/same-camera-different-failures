"""M1 v2.1-STOP detector-stage analysis (CPU). FROZEN (frozen/analysis_plan.json) before any detector output is read.
Protocol M1V2_1_STOP_PROTOCOL.json (sha db17531c...) + acquisition amendment v2.1a-S.

Labels (pilot continuation/m1v2/analyze.py stop_labels, unchanged): per detector / operating point / frame, accepted boxes
= confidence >= threshold (YOLO26s / RF-DETR-L: server_v2 operating_points.csv 'original' 0.041 / 0.043 and 'fpb_0.05'
0.034 / 0.292; HSV: its single runtime output, 'original'); miss = no accepted box with IoU >= 0.5 to the GT box of the
ego sign; spurious box = accepted box with IoU < 0.1 to the GT box; signage = spurious box with IoU >= 0.1 to a projected
ego-irrelevant sign box (frozen acq_other_signs.csv); spur frame = >= 1 spurious box.
SG2 (blind, evaluated and applied BEFORE any outcome table is computed): per encounter, YOLO26s and RF-DETR-L, fog 0 and
60, both operating points, labels miss and spur: flips between sessions A and B over the encounter's poses <= 1 (or
<= 1 % if >= 100 poses) - protocol text; any failure excludes the encounter by rule. Sensitivity (reported only): the
stricter r1 implementation g1_ok (0 flips if < 100 poses). Stopping: > 25 % of the 16 encounters fail SG2 -> all STOP
results descriptive. Confirmatory only if >= 10 encounters from >= 2 towns remain after SG2.
Hypotheses (primary operating point fpb_0.05 = the operating point of the protocol's development figures 0.09 / 0.24;
'original' reported as secondary; session A; per encounter = unit; distances from the frozen GT):
  H-S1  miss rate at 25-40 m (mean over the 7 fogs of per-fog rates) YOLO26s < RF-DETR-L     (PRIMARY + ROI_ONLY)
  H-S2  per detector: mean over fogs 60/75/90 of the 25-40 m miss rate > fog-0 rate (2 tests) (PRIMARY + ROI_ONLY)
  H-S3  PRIMARY encounters with >= 5 spurious detector-frames (YOLO + RF-DETR pooled, all fogs): share of spurious boxes
        overlapping ego-irrelevant signage > 0.5
  Tests: exact two-sided sign (binomial, p = 0.5) tests over encounters, ties dropped; Holm across the tests run (<= 4).
  Effect sizes: per-encounter differences (median, mean) with encounter-bootstrap 95 % CI (B = 10,000, seed 20261121).
Usage: python analyze_stop_v21a.py
"""
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.home() / "Do_with_collected_data/scdf"
RC = REPO / "results_continuation"
OUT = Path(os.environ.get("STOP_EVAL_OUT", RC / "m1v2_1_stop_acq"))   # override only for the synthetic smoke test
AN = OUT / "analysis"
DEEP = ["yolo", "rfdetr"]
DETS = ["yolo", "rfdetr", "hsv"]
OPS = ["original", "fpb_0.05"]
PRIMARY_OP = "fpb_0.05"
FOGS = [0, 15, 30, 45, 60, 75, 90]
FOG_HI = [60, 75, 90]
BAND = (25.0, 40.0)
SEED, B = 20261121, 10000


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jdump(p, o):
    Path(p).write_text(json.dumps(o, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))


def iou(b, g):
    ix = max(0, min(b[2], g[2]) - max(b[0], g[0])); iy = max(0, min(b[3], g[3]) - max(b[1], g[1])); i = ix * iy
    u = (b[2] - b[0]) * (b[3] - b[1]) + (g[2] - g[0]) * (g[3] - g[1]) - i
    return i / u if u > 0 else 0.0


def thresholds():
    op = pd.read_csv(RC / "stop_reeval/server_v2/operating_points.csv")
    t = {d: {o: float(op[(op.detector == d) & (op.op_id == o)].threshold.iloc[0]) for o in OPS} for d in DEEP}
    assert t == {"yolo": {"original": 0.041, "fpb_0.05": 0.034}, "rfdetr": {"original": 0.043, "fpb_0.05": 0.292}}, t
    return t


def labels(F, O, THR):
    out = []
    Og = {k: [(r.x1, r.y1, r.x2, r.y2) for r in g.itertuples()] for k, g in O.groupby(["unit", "pose"])}
    for det in DETS:
        Bx = pd.read_csv(OUT / "inference" / f"stop_{det}_pass1.csv")
        Bg = {k: g for k, g in Bx.groupby(["unit", "fog", "session", "pose"])}
        ops = THR[det] if det in THR else {"original": -np.inf}
        for r in F.rename(columns={"class": "enc_class"}).itertuples():
            g = (r.gt_x1, r.gt_y1, r.gt_x2, r.gt_y2)
            for fog in FOGS:
                for ses in (["A", "B"] if fog in (0, 60) else ["A"]):
                    b = Bg.get((r.unit, fog, ses, int(r.pose)))
                    rec = {"detector": det, "unit": r.unit, "town": r.town, "class": r.enc_class, "fog": fog, "session": ses, "pose": int(r.pose),
                           "distance_m": r.distance_m}
                    for op, t in ops.items():
                        acc = b[b.confidence >= t] if b is not None else None
                        ious = [iou((x.x1, x.y1, x.x2, x.y2), g) for x in acc.itertuples()] if acc is not None else []
                        spur = [x for x, i in zip(acc.itertuples(), ious) if i < 0.1] if acc is not None else []
                        ob = Og.get((r.unit, int(r.pose)), [])
                        sig = sum(1 for x in spur if any(iou((x.x1, x.y1, x.x2, x.y2), o) >= 0.1 for o in ob))
                        rec.update({f"miss_{op}": int(not any(i >= 0.5 for i in ious)), f"spur_{op}": int(len(spur) > 0),
                                    f"n_spur_{op}": len(spur), f"n_spur_signage_{op}": sig})
                    out.append(rec)
    L = pd.DataFrame(out)
    L.to_csv(AN / "stop_labels_v21a.csv.gz", index=False)
    return L


def sg2(L, units):
    rows = []
    for (u, det, fog), g in L[L.detector.isin(DEEP) & L.fog.isin([0, 60])].groupby(["unit", "detector", "fog"]):
        for op in OPS:
            for lab in ("miss", "spur"):
                w = g.pivot_table(index="pose", columns="session", values=f"{lab}_{op}")
                n = len(w); fl = int((w.A != w.B).sum())
                rows.append({"unit": u, "detector": det, "fog": int(fog), "op": op, "label": lab, "poses": n, "flips": fl,
                             "pass_protocol": bool(fl <= (0.01 * n if n >= 100 else 1)),
                             "pass_r1_code_sensitivity": bool(fl == 0 or (fl <= 1 and n >= 100))})
    T = pd.DataFrame(rows); T.to_csv(AN / "SG2_flips.csv", index=False)
    per = T.groupby("unit").pass_protocol.all(); per_r1 = T.groupby("unit").pass_r1_code_sensitivity.all()
    hsv = []
    for (u, fog), g in L[(L.detector == "hsv") & L.fog.isin([0, 60])].groupby(["unit", "fog"]):
        for lab in ("miss", "spur"):
            w = g.pivot_table(index="pose", columns="session", values=f"{lab}_original")
            hsv.append({"unit": u, "fog": int(fog), "label": lab, "flips": int((w.A != w.B).sum())})
    return T, {"per_unit_pass": per.to_dict(), "failing_units": sorted(per[~per].index), "fail_share_of_16": float((~per).mean()),
               "stopping_rule_gt25pct_triggered": bool((~per).mean() > 0.25),
               "sensitivity_r1_code_failing_units": sorted(per_r1[~per_r1].index),
               "hsv_flips_descriptive": hsv, "units_evaluated": int(len(per)), "units_expected": len(units)}


def band_rate(L, det, op, units, fogs):
    s = L[(L.detector == det) & (L.session == "A") & L.unit.isin(units) & L.fog.isin(fogs) & L.distance_m.between(*BAND)]
    return s.groupby(["unit", "fog"])[f"miss_{op}"].mean().unstack()


def sign_test(diff):
    """two-sided exact binomial sign test on per-encounter differences (ties dropped)."""
    d = np.asarray(diff, float)
    k, n = int((d > 0).sum()), int((d != 0).sum())
    if n == 0:
        return {"n_nonzero": 0, "n_positive": 0, "p_two_sided": None}
    pk = sum(math.comb(n, i) for i in range(0, n + 1) if math.comb(n, i) <= math.comb(n, k) + 1e-9) / 2 ** n
    return {"n_nonzero": n, "n_positive": k, "n_negative": n - k, "n_ties": int((d == 0).sum()), "p_two_sided": float(min(1.0, pk))}


def boot(d, rng):
    d = np.asarray(d, float)
    if len(d) == 0:
        return None
    m = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def holm(ps):
    keys = [k for k in ps if ps[k] is not None]
    order = sorted(keys, key=lambda k: ps[k]); m = len(order); adj, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k])); adj[k] = run
    return adj


def hypotheses(L, units, prim_units, op, rng):
    H, ps = {}, {}
    ry, rr = band_rate(L, "yolo", op, units, FOGS), band_rate(L, "rfdetr", op, units, FOGS)
    my, mr = ry.mean(axis=1), rr.mean(axis=1)
    d1 = (mr - my).dropna()                                   # > 0  <=>  YOLO misses less
    H["H-S1"] = {"statistic": "per encounter RF-DETR minus YOLO 25-40 m miss rate (mean over 7 fogs); positive = YOLO lower",
                 "per_encounter": pd.DataFrame({"yolo": my, "rfdetr": mr}).round(4).to_dict("index"),
                 "encounters_without_25_40m_poses": sorted(set(units) - set(d1.index)),
                 **sign_test(d1.values), "mean_diff": float(d1.mean()) if len(d1) else None, "median_diff": float(d1.median()) if len(d1) else None,
                 "boot_ci95_mean_diff": boot(d1.values, rng)}
    ps["H-S1"] = H["H-S1"]["p_two_sided"]
    for det in DEEP:
        r = band_rate(L, det, op, units, FOGS)
        d2 = (r[FOG_HI].mean(axis=1) - r[0]).dropna()
        k = f"H-S2_{det}"
        H[k] = {"statistic": "per encounter mean(fog 60/75/90) minus fog-0 25-40 m miss rate; positive = more misses in fog",
                "per_encounter": pd.DataFrame({"fog0": r[0], "fog_hi_mean": r[FOG_HI].mean(axis=1)}).round(4).to_dict("index"),
                **sign_test(d2.values), "mean_diff": float(d2.mean()) if len(d2) else None, "median_diff": float(d2.median()) if len(d2) else None,
                "boot_ci95_mean_diff": boot(d2.values, rng)}
        ps[k] = H[k]["p_two_sided"]
    s = L[L.detector.isin(DEEP) & (L.session == "A") & L.unit.isin(prim_units)]
    g = s.groupby("unit").agg(spur_frames=(f"spur_{op}", "sum"), n_spur=(f"n_spur_{op}", "sum"), n_sig=(f"n_spur_signage_{op}", "sum"))
    q = g[g.spur_frames >= 5].copy(); q["share_signage"] = q.n_sig / q.n_spur
    d3 = q.share_signage - 0.5
    H["H-S3"] = {"statistic": "per PRIMARY encounter with >= 5 spurious detector-frames: share of spurious boxes on ego-irrelevant signage minus 0.5",
                 "per_encounter": g.assign(share_signage=g.n_sig / g.n_spur.replace(0, np.nan)).round(4).to_dict("index"),
                 "qualifying_encounters": sorted(q.index), **sign_test(d3.values),
                 "median_share": float(q.share_signage.median()) if len(q) else None, "boot_ci95_mean_share": boot(q.share_signage.values, rng)}
    ps["H-S3"] = H["H-S3"]["p_two_sided"]
    for k, a in holm(ps).items():
        H[k]["p_holm"] = a; H[k]["reject_at_0.05"] = bool(a <= 0.05)
    return H


def main():
    AN.mkdir(parents=True, exist_ok=True)
    plan = json.loads((OUT / "frozen/analysis_plan.json").read_text())
    here = Path(__file__).resolve().parent
    code_ok = {f: sha(here / f) == h for f, h in plan["code_sha256"].items()}
    assert all(code_ok.values()), f"analysis code changed since freeze: {code_ok}"
    THR = thresholds()
    F = pd.read_csv(OUT / "frozen/acq_frames.csv")
    O = pd.read_csv(OUT / "frozen/acq_other_signs.csv")
    units = sorted(F.unit.unique())
    res = {"utc": now(), "analysis_plan_sha256": sha(OUT / "frozen/analysis_plan.json"), "code_sha_ok": code_ok, "thresholds": THR,
           "inference_identity": {d: {"pass1_pass2_identical": sha(OUT / "inference" / f"stop_{d}_pass1.csv") == sha(OUT / "inference" / f"stop_{d}_pass2.csv")}
                                  for d in DETS if (OUT / "inference" / f"stop_{d}_pass2.csv").exists()}}
    L = labels(F, O, THR)
    T, g2 = sg2(L, units)
    res["SG2"] = g2
    keep = [u for u in units if g2["per_unit_pass"].get(u, False)]
    cls = F.groupby("unit")["class"].first()
    town = F.groupby("unit").town.first()
    prim = [u for u in keep if cls[u] == "PRIMARY_CANDIDATE"]
    res["after_SG2"] = {"encounters": keep, "n": len(keep), "n_primary": len(prim), "n_roi_only": len(keep) - len(prim),
                        "towns": sorted(town[keep].unique()), "n_towns": int(town[keep].nunique())}
    confirm = bool(not g2["stopping_rule_gt25pct_triggered"] and len(keep) >= 10 and town[keep].nunique() >= 2)
    res["confirmatory_allowed"] = confirm
    rng = np.random.default_rng(SEED)
    res["descriptive"] = {
        "miss_by_band_fog": {f"{d}|{op}": (L[(L.detector == d) & (L.session == "A") & L.unit.isin(keep)]
                                           .assign(band=pd.cut(L.distance_m, [0, 15, 25, 40, 60], right=False))
                                           .groupby(["band", "fog"], observed=True)[f"miss_{op}"].mean().round(4).unstack().rename(index=str).to_dict("index"))
                             for d in DETS for op in (THR[d] if d in THR else {"original": 0})},
        "spurious_per_frame": {f"{d}|{op}": {"spur_frame_rate": float(L[(L.detector == d) & (L.session == "A") & L.unit.isin(keep)][f"spur_{op}"].mean()),
                                             "signage_share_of_spurious_boxes": float(L[(L.detector == d) & (L.session == "A") & L.unit.isin(keep)][f"n_spur_signage_{op}"].sum()
                                                                                      / max(1, L[(L.detector == d) & (L.session == "A") & L.unit.isin(keep)][f"n_spur_{op}"].sum()))}
                               for d in DETS for op in (THR[d] if d in THR else {"original": 0})}}
    res["hypotheses_primary_op"] = PRIMARY_OP
    res["hypotheses"] = hypotheses(L, keep, prim, PRIMARY_OP, rng) if confirm else None
    res["secondary_original_op_descriptive"] = hypotheses(L, keep, prim, "original", rng)
    if not confirm:
        res["descriptive_tests_primary_op_not_confirmatory"] = hypotheses(L, keep, prim, PRIMARY_OP, rng)
    jdump(AN / "stop_results.json", res)
    print(json.dumps({k: v for k, v in res.items() if k not in ("descriptive",)}, indent=1, default=str)[:20000])


if __name__ == "__main__":
    main()
