#!/usr/bin/env python3
"""Analyse the rendering-stability renders.
  ufld     (scdf-ufld env, read-only use): UFLD on every render -> m1_stability/analysis/ufld_outputs.csv
  analyze  (scdf-carla env): pixel, image-score, UFLD and lane-label variability per condition -> analysis/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
S = REPO / "results_continuation" / "m1_stability"
A = S / "analysis"
GRID = [503, 488, 476, 466, 457, 450, 444, 439, 434, 430, 426, 423, 420, 417, 415, 412, 410, 504]
LABEL_ROWS = {"lane_fail_25": 410, "lane_fail_23": 415, "lane_fail_21": 420, "lane_fail_19": 426}


def renders():
    for cdir in sorted((S / "renders").iterdir()):
        for sdir in sorted(cdir.iterdir()):
            for d in sorted(p for p in sdir.iterdir() if p.is_dir()):
                sev, pas = d.name.split("_")
                for png in sorted(d.glob("*.png")):
                    yield cdir.name, int(sdir.name.split("_")[1]), int(sev[3:]), int(pas[4:]), int(png.stem), png


def cmd_ufld():
    A.mkdir(parents=True, exist_ok=True)
    out = A / "ufld_outputs.csv"
    if out.exists():
        raise SystemExit("exists")
    from continuation.lane_eval import run_ufld_l1 as U
    net, cfg, s1 = U.s1_model(Path.home() / "Do_with_collected_data/third_party/Ultra-Fast-Lane-Detection-v2")
    assert s1["S1_pass"]
    tr = U.make_transform(cfg)
    rows = []
    for cond, ses, sev, pas, sid, png in renders():
        pred, w, h = U.infer(net, cfg, tr, png)
        L = U.decode_lane(pred, 1, cfg.row_anchor, w, h); R = U.decode_lane(pred, 2, cfg.row_anchor, w, h)
        for y in GRID:
            lx, rx = U.x_at_y(L, float(y)), U.x_at_y(R, float(y))
            rows.append({"cond": cond, "session": ses, "severity": sev, "pass": pas, "sample_id": sid, "row_y": y,
                         "left_x": lx, "right_x": rx, "success": int(lx is not None and rx is not None and lx < rx)})
    pd.DataFrame(rows).to_csv(out, index=False)
    print("ufld rows", len(rows))


def feats(img):
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255
    dark = cv2.erode(img.min(axis=2), np.ones((15, 15), np.uint8)).astype(np.float64) / 255
    p = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2)
    yy, xx = np.indices(g.shape); r = np.hypot(yy - 360, xx - 640).astype(int); m = r < 360
    prof = np.bincount(r[m], p[m], minlength=360) / np.maximum(np.bincount(r[m], minlength=360), 1)
    return {"contrast": g.std(), "darkchannel": dark.mean(), "brightness": g.mean()}, prof / prof.sum()


def lane_labels(u):
    el = pd.read_csv(REPO / "results_continuation/lane_eval/l1_feasibility/eligibility_dense_rows.csv")
    el = el[(el.pose_set == "trial_1") & (el.eligible == 1)]
    x = u.merge(el[["sample_id", "row_y", "gt_x", "gt_width_px", "m_per_px"]], on=["sample_id", "row_y"])
    L, R = x.left_x.astype(float), x.right_x.astype(float)
    av = L.notna() & R.notna() & (L >= 0) & (L < 1280) & (R >= 0) & (R < 1280) & (L < R)
    w = R - L
    valid = av & (w >= 0.5 * x.gt_width_px) & (w <= 1.5 * x.gt_width_px) & (L < x.gt_x) & (x.gt_x < R)
    err = ((L + R) / 2 - x.gt_x).abs() * x.m_per_px
    x["fail"] = (~(av & valid & (err <= 0.30))).astype(int)
    return x


def cmd_analyze():
    import cv2
    out = A / "summary.json"
    if out.exists():
        raise SystemExit("exists")
    rows, profs = [], {}
    for cond, ses, sev, pas, sid, png in renders():
        img = cv2.cvtColor(cv2.imread(str(png)), cv2.COLOR_BGR2RGB)
        f, prof = feats(img)
        rows.append({"cond": cond, "session": ses, "severity": sev, "pass": pas, "sample_id": sid, **f})
        profs[(cond, ses, sev, pas, sid)] = (img, prof)
    F = pd.DataFrame(rows)
    pairs = {"across_session": ((1, 1), (2, 1)), "within_session_history": ((1, 1), (1, 2))}
    res = []
    for cond in sorted(F.cond.unique()):
        sig = F[(F.cond == cond) & (F.session == 1) & (F["pass"] == 1)].pivot(index="sample_id", columns="severity")
        for pname, ((s_a, p_a), (s_b, p_b)) in pairs.items():
            for sev in (0, 90):
                for sid in sorted(F.sample_id.unique()):
                    ia, pa = profs[(cond, s_a, sev, p_a, sid)]; ib, pb = profs[(cond, s_b, sev, p_b, sid)]
                    d = np.abs(ia.astype(np.int16) - ib.astype(np.int16))
                    mse = float((d.astype(float) ** 2).mean())
                    fa = F[(F.cond == cond) & (F.session == s_a) & (F["pass"] == p_a) & (F.severity == sev) & (F.sample_id == sid)].iloc[0]
                    fb = F[(F.cond == cond) & (F.session == s_b) & (F["pass"] == p_b) & (F.severity == sev) & (F.sample_id == sid)].iloc[0]
                    r = {"cond": cond, "pair": pname, "severity": sev, "sample_id": sid, "identical": bool(d.max() == 0),
                         "frac_px_diff": float((d.max(axis=2) > 0).mean()), "mean_abs": float(d.mean()),
                         "psnr": float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse),
                         "spec_l1_diff": float(np.abs(pa - pb).sum()),
                         "spec_l1_clear_vs_fog90": float(np.abs(profs[(cond, 1, 0, 1, sid)][1] - profs[(cond, 1, 90, 1, sid)][1]).sum())}
                    for k in ("contrast", "darkchannel", "brightness"):
                        r[f"{k}_diff"] = abs(fa[k] - fb[k])
                        r[f"{k}_fog_signal"] = abs(sig.loc[sid, (k, 0)] - sig.loc[sid, (k, 90)])
                    res.append(r)
    P = pd.DataFrame(res)
    P.to_csv(A / "pairwise_image_and_scores.csv", index=False)
    for k in ("contrast", "darkchannel", "brightness"):
        P[f"{k}_noise_to_signal"] = P[f"{k}_diff"] / P[f"{k}_fog_signal"]
    P["spec_noise_to_signal"] = P.spec_l1_diff / P.spec_l1_clear_vs_fog90
    img_s = P.groupby(["cond", "pair"]).agg(
        identical=("identical", "mean"), frac_px_diff=("frac_px_diff", "mean"), mean_abs=("mean_abs", "mean"),
        psnr_min=("psnr", "min"), psnr_median=("psnr", "median"),
        contrast_n2s_max=("contrast_noise_to_signal", "max"), dark_n2s_max=("darkchannel_noise_to_signal", "max"),
        bright_n2s_max=("brightness_noise_to_signal", "max"), spec_n2s_max=("spec_noise_to_signal", "max")).reset_index()
    img_s.to_csv(A / "image_variability_by_condition.csv", index=False)
    # UFLD and labels
    U = pd.read_csv(A / "ufld_outputs.csv")
    lab = lane_labels(U)
    ures, lres = [], []
    for cond in sorted(U.cond.unique()):
        for pname, ((s_a, p_a), (s_b, p_b)) in pairs.items():
            a = U[(U.cond == cond) & (U.session == s_a) & (U["pass"] == p_a)]
            b = U[(U.cond == cond) & (U.session == s_b) & (U["pass"] == p_b)]
            j = a.merge(b, on=["severity", "sample_id", "row_y"], suffixes=("_a", "_b"))
            dx = np.r_[(j.left_x_a - j.left_x_b).abs().dropna(), (j.right_x_a - j.right_x_b).abs().dropna()]
            ures.append({"cond": cond, "pair": pname, "cells": len(j), "success_flips": int((j.success_a != j.success_b).sum()),
                         "dx_median": float(np.median(dx)), "dx_p99": float(np.percentile(dx, 99)), "dx_max": float(dx.max())})
            la = lab[(lab.cond == cond) & (lab.session == s_a) & (lab["pass"] == p_a)]
            lb = lab[(lab.cond == cond) & (lab.session == s_b) & (lab["pass"] == p_b)]
            jl = la.merge(lb, on=["severity", "sample_id", "row_y"], suffixes=("_a", "_b"))
            for name, row in LABEL_ROWS.items():
                q = jl[jl.row_y == row]
                lres.append({"cond": cond, "pair": pname, "label": name, "cells": len(q),
                             "failures_a": int(q.fail_a.sum()), "failures_b": int(q.fail_b.sum()),
                             "label_flips": int((q.fail_a != q.fail_b).sum())})
    pd.DataFrame(ures).to_csv(A / "ufld_variability_by_condition.csv", index=False)
    L = pd.DataFrame(lres)
    L.to_csv(A / "lane_label_flips_by_condition.csv", index=False)
    ser = {e: pd.read_csv(S / "series" / e / "series.csv") for e in ("histogram", "manual")}
    conv = {}
    for e, s in ser.items():
        for sev, g in s.groupby("severity"):
            g = g.sort_values("tick")
            below = g[g.mean_abs_to_last < 0.5].tick
            settled = int(next((t for t in g.tick if (g[g.tick >= t].mean_abs_to_last < 0.5).all()), -1))
            conv[f"{e}_sev{sev}"] = {"first_tick_mean_abs_to_final_below_0.5": settled,
                                     "intensity_tick0": float(g.mean_intensity.iloc[0]), "intensity_final": float(g.mean_intensity.iloc[-1]),
                                     "mean_abs_to_prev_last20": float(g.mean_abs_to_prev.tail(20).mean())}
    summ = {"series_convergence": conv,
            "image": img_s.round(4).to_dict("records"),
            "ufld": pd.DataFrame(ures).round(3).to_dict("records"),
            "labels": L.groupby(["cond", "pair"])[["cells", "label_flips"]].sum().reset_index().to_dict("records")}
    out.write_text(json.dumps(summ, indent=1, default=str))
    pd.set_option("display.width", 220, "display.max_rows", 200)
    print(json.dumps(conv, indent=1))
    print(img_s.round(3).to_string(index=False))
    print(pd.DataFrame(ures).round(3).to_string(index=False))
    print(L.pivot_table(index=["cond", "pair"], columns="label", values="label_flips").to_string())
    print(L.groupby("label")[["cells", "failures_a"]].first().to_string())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["ufld", "analyze"]); a = ap.parse_args()
    {"ufld": cmd_ufld, "analyze": cmd_analyze}[a.cmd]()


if __name__ == "__main__":
    main()
