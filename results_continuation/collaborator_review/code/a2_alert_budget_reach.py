#!/usr/bin/env python3
"""Collaborator-review audit A2 (READ-ONLY on frozen evidence; writes only to results_continuation/collaborator_review/data).

Items 2-4: nominal 5 % alert budget (calibration population, threshold rule, denominators, ties, realised false-alert rates),
monitor score orientation, lane_reach and missing-output baselines, monitoring of wrong outputs when outputs exist.
Uses the frozen M0 run_1 labels/scores (sha-checked) and the frozen M0 functions (imported, not modified).
Run: ~/miniconda3/envs/scdf-ufld/bin/python -I a2_alert_budget_reach.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.home() / "Do_with_collected_data/scdf"
RC = REPO / "results_continuation"
OUT = RC / "collaborator_review/data"
R1 = RC / "monitoring/m0/run_1"
sys.path.insert(0, str(REPO))
from continuation.monitoring import m0 as M0  # noqa: E402  (frozen, unmodified)

TRIALS, SEVS = M0.TRIALS, M0.SEVS


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load():
    labels = pd.read_csv(R1 / "labels.csv")
    img = pd.read_csv(R1 / "scores_image.csv")
    lane = pd.read_csv(R1 / "scores_lane_model.csv")
    stop = pd.read_csv(R1 / "scores_stop_model.csv")
    k = ["severity", "trial", "sample_id"]
    out = {}
    for t in sorted(labels.target.unique()):
        x = labels[labels.target == t].reset_index(drop=True).merge(img, on=k, how="left")
        if t.startswith("lane"):
            x = x.merge(lane, on=k, how="left"); x["distance_oracle"] = x.distance_m
        else:
            det = t.split("_")[-1]
            x = x.merge(stop[stop.detector == det].drop(columns="detector"), on=k, how="left")
            x["distance_oracle"] = x.distance_m if t.startswith("stop_miss") else -x.distance_m
        x["fog_oracle"] = x.severity.astype(float)
        out[t] = x
    return out


def budget_detail(x, target, mon, alpha=0.05):
    """Re-implements M0.evaluate_target's alert block for ONE monitor and reports the calibration population and tie mass."""
    stop = target.startswith("stop")
    d = x.copy()
    if stop:
        d["band"] = d.distance_m.map(M0.band_of)
    z = M0.normalise(d, [mon], ["band"] if stop else [])
    rows = []
    for t in TRIALS:
        cal = z[(z.severity == 0) & (z.trial != t)]
        tgt = z[z.trial == t]
        groups = [("all", cal, tgt)] if not stop else [(b, cal[cal.band == b], tgt[tgt.band == b]) for b in sorted(z.band.unique())]
        for b, c, g in groups:
            if len(c) == 0 or len(g) == 0:
                continue
            thr = float(np.quantile(c[mon].to_numpy(), 1 - alpha, method="higher"))
            al = g[mon] > thr
            cl = g[g.severity == 0]
            rows.append({"target": target, "monitor": mon, "heldout_trial": t, "band": b, "n_cal_clear": len(c), "n_cal_clear_fail": int(c.fail.sum()),
                         "cal_frac_gt_thr": float((c[mon] > thr).mean()), "cal_frac_eq_thr": float((c[mon] == thr).mean()),
                         "cal_n_unique": int(c[mon].nunique()), "thr_z": thr,
                         "heldout_clear_n": len(cl), "heldout_clear_alerts": int((cl[mon] > thr).sum()),
                         "heldout_clear_nonfail_n": int((cl.fail == 0).sum()), "heldout_clear_false_alerts": int(((cl[mon] > thr) & (cl.fail == 0)).sum()),
                         "all_fog_n": len(g), "all_fog_nonfail": int((g.fail == 0).sum()), "all_fog_false_alerts": int(((g[mon] > thr) & (g.fail == 0)).sum()),
                         "all_fog_fail": int(g.fail.sum()), "all_fog_true_alerts": int(((g[mon] > thr) & (g.fail == 1)).sum())})
    return pd.DataFrame(rows)


def main():
    X = load()
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 400)
    # ---- (1) budget detail for selected monitors, plus exact equality with frozen alerts.csv
    sel = {"lane_fail_25": ["lane_reach", "lane_pexist_far", "lane_width_instability", "img_contrast_full", "img_specdist_pooled_full", "img_brightness_absz_full", "img_darkchannel_full"],
           "stop_miss_yolo": ["stop_maxconf_neg", "stop_ncand", "stop_confgap_neg", "stop_n_accepted", "stop_track_loss", "img_contrast_full", "img_specdist_pooled_full"],
           "stop_miss_rfdetr": ["stop_maxconf_neg", "stop_ncand", "stop_confgap_neg", "stop_n_accepted", "stop_track_loss", "img_contrast_full", "img_specdist_pooled_full"],
           "stop_spur_yolo": ["stop_maxconf_neg", "stop_unsupported", "img_contrast_full"],
           "stop_spur_rfdetr": ["stop_maxconf_neg", "stop_unsupported", "img_contrast_full"]}
    det = pd.concat([budget_detail(X[t], t, m) for t, ms in sel.items() for m in ms], ignore_index=True)
    det.to_csv(OUT / "A2_budget_calibration_detail_per_heldout_trial.csv", index=False)
    al = pd.read_csv(R1 / "alerts.csv")
    al = al[al.alpha == 0.05]
    eq = []
    for (t, m), g in det.groupby(["target", "monitor"]):
        f = al[(al.target == t) & (al.monitor == m)]
        eq.append({"target": t, "monitor": m, "alerts_recomputed": int(g.all_fog_false_alerts.sum() + g.all_fog_true_alerts.sum()), "alerts_frozen": int(f.alerts.sum()),
                   "false_alerts_recomputed": int(g.all_fog_false_alerts.sum()), "false_alerts_frozen": int(f.false_alerts.sum())})
    eq = pd.DataFrame(eq); eq["match"] = (eq.alerts_recomputed == eq.alerts_frozen) & (eq.false_alerts_recomputed == eq.false_alerts_frozen)
    eq.to_csv(OUT / "A2_budget_recompute_vs_frozen_alerts.csv", index=False)
    s = det.groupby(["target", "monitor"]).agg(n_cal_clear_mean=("n_cal_clear", "mean"), cal_fail_total=("n_cal_clear_fail", "sum"),
                                               cal_frac_gt_thr_mean=("cal_frac_gt_thr", "mean"), cal_frac_eq_thr_mean=("cal_frac_eq_thr", "mean"),
                                               cal_unique_min=("cal_n_unique", "min"),
                                               clear_n=("heldout_clear_n", "sum"), clear_alerts=("heldout_clear_alerts", "sum"),
                                               clear_nonfail_n=("heldout_clear_nonfail_n", "sum"), clear_false=("heldout_clear_false_alerts", "sum"),
                                               allfog_nonfail=("all_fog_nonfail", "sum"), allfog_false=("all_fog_false_alerts", "sum"),
                                               allfog_fail=("all_fog_fail", "sum"), allfog_true=("all_fog_true_alerts", "sum")).reset_index()
    s["clear_alert_rate"] = s.clear_alerts / s.clear_n
    s["clear_false_alert_rate"] = s.clear_false / s.clear_nonfail_n.clip(lower=1)
    s["allfog_false_alert_rate"] = s.allfog_false / s.allfog_nonfail.clip(lower=1)
    s["allfog_recall"] = s.allfog_true / s.allfog_fail.clip(lower=1)
    s.to_csv(OUT / "A2_budget_summary.csv", index=False)
    print("== alert-budget recompute equals frozen alerts.csv:", bool(eq.match.all()), len(eq)); print(s.round(4).to_string())
    # ---- (2) every primary/secondary monitor: clear-weather realised alert rate + false-alert rate by fog (from frozen alerts.csv)
    a5 = al.copy()
    a5["is_clear"] = a5.severity == 0
    g = a5.groupby(["target", "monitor", "severity"])[["n", "n_fail", "alerts", "false_alerts"]].sum().reset_index()
    g["false_alert_rate"] = g.false_alerts / (g.n - g.n_fail).clip(lower=1)
    g["alert_rate"] = g.alerts / g.n
    g.to_csv(OUT / "A2_frozen_alerts_alpha005_by_fog.csv", index=False)
    cl = g[g.severity == 0].pivot_table(index="monitor", columns="target", values="alert_rate")
    print("== clear-weather realised ALERT rate (nominal 0.05), frozen alerts.csv"); print(cl.round(3).to_string())
    # ---- (3) lane: missing vs wrong, missing-output baseline vs lane_reach
    pr = pd.read_csv(RC / "lane_eval/l1/inference/pass_1/per_frame_grid_predictions.csv")
    rows = []
    for name, row in M0.PROTOCOL["rows"].items():
        x = X[name].copy()
        p = pr[pr.row_y == row][["severity", "trial", "sample_id", "left_x", "right_x"]]
        x = x.merge(p, on=["severity", "trial", "sample_id"], how="left")
        L, R = x.left_x.to_numpy(float), x.right_x.to_numpy(float)
        avail = np.isfinite(L) & np.isfinite(R) & (L >= 0) & (L < 1280) & (R >= 0) & (R < 1280) & (L < R)
        x["missing"] = (~avail).astype(int)
        x["wrong"] = ((x.fail == 1) & avail).astype(int)
        x["miss_score"] = x.missing.astype(float)
        for scope, d in [("pooled", x)] + [(f"fog{s}", x[x.severity == s]) for s in SEVS]:
            if d.fail.sum() == 0:
                rows.append({"row": name, "scope": scope, "n": len(d), "fail": 0, "missing": int(d.missing.sum()), "wrong": int(d.wrong.sum())}); continue
            r = {"row": name, "scope": scope, "n": len(d), "fail": int(d.fail.sum()), "missing": int(d.missing.sum()), "wrong": int(d.wrong.sum()),
                 "fail_eq_missing_exact": bool((d.fail == d.missing).all()),
                 "auprc_missing_baseline": M0.auprc(d.fail, d.miss_score), "auroc_missing_baseline": M0.auroc(d.fail, d.miss_score),
                 "auprc_lane_reach": M0.auprc(d.fail, d.lane_reach), "auroc_lane_reach": M0.auroc(d.fail, d.lane_reach),
                 "auprc_pexist": M0.auprc(d.fail, d.lane_pexist_far), "auroc_pexist": M0.auroc(d.fail, d.lane_pexist_far), "prevalence": float(d.fail.mean())}
            # monitoring of wrong outputs when output exists
            e = d[d.missing == 0]
            r["n_output_present"] = len(e); r["wrong_given_output"] = int(e.wrong.sum())
            rows.append(r)
        if name == "lane_fail_25":
            # concordance of lane_reach with the availability decision (reach in anchor index; row 410 anchor)
            an = pd.read_csv(RC / "lane_eval/l1/inference/pass_1/anchors_all_lanes.csv.gz")
            ay = an[an.anchor_k == an.anchor_k.iloc[0]]
            print("anchor index vs y (lane 1), first 3 and 72nd:", an[(an.lane == 1) & (an.severity == 0) & (an.trial == 1) & (an.sample_id == 51)][["anchor_k", "anchor_y"]].iloc[[0, 1, 2, 17, 24, 71]].values.tolist())
            x["reach_gt_row"] = None
    L1 = pd.DataFrame(rows); L1.to_csv(OUT / "A2_lane_missing_vs_wrong_and_baseline.csv", index=False)
    print("== lane dev route: missing/wrong and baseline AUPRC"); print(L1.round(4).to_string())
    # ---- (4) STOP dev: no-accepted-box baseline vs maxconf/confgap; output-present misses
    rows = []
    for t in ("stop_miss_yolo", "stop_miss_rfdetr", "stop_spur_yolo", "stop_spur_rfdetr"):
        x = X[t].copy()
        x["band"] = x.distance_m.map(M0.band_of)
        x["no_box"] = (x.stop_n_accepted == 0).astype(int)
        for scope, d in [("pooled", x)] + [(f"band{b}", x[x.band == b]) for b in sorted(x.band.unique())]:
            if d.fail.sum() == 0 or d.fail.sum() == len(d):
                continue
            r = {"target": t, "scope": scope, "n": len(d), "fail": int(d.fail.sum()), "prev": float(d.fail.mean()),
                 "fail_with_no_accepted_box": int(((d.fail == 1) & (d.no_box == 1)).sum()), "fail_with_box_present": int(((d.fail == 1) & (d.no_box == 0)).sum()),
                 "nonfail_with_no_box": int(((d.fail == 0) & (d.no_box == 1)).sum())}
            for m in ("no_box", "stop_maxconf_neg", "stop_confgap_neg", "stop_n_accepted", "stop_ncand", "stop_track_loss", "stop_unsupported"):
                r[f"auroc_{m}"] = M0.auroc(d.fail, d[m]); r[f"auprc_{m}"] = M0.auprc(d.fail, d[m])
            rows.append(r)
    S1 = pd.DataFrame(rows); S1.to_csv(OUT / "A2_stop_no_box_baseline.csv", index=False)
    print("== STOP dev: no-accepted-box baseline vs M0 scores"); print(S1.round(3).to_string())
    meta = {"inputs_sha256": {"labels.csv": sha(R1 / "labels.csv"), "scores_image.csv": sha(R1 / "scores_image.csv"), "scores_lane_model.csv": sha(R1 / "scores_lane_model.csv"),
                              "scores_stop_model.csv": sha(R1 / "scores_stop_model.csv"), "alerts.csv": sha(R1 / "alerts.csv"), "m0.py": sha(REPO / "continuation/monitoring/m0.py"),
                              "per_frame_grid_predictions.csv": sha(RC / "lane_eval/l1/inference/pass_1/per_frame_grid_predictions.csv")},
            "recompute_equals_frozen_alerts": bool(eq.match.all())}
    (OUT / "A2_meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
