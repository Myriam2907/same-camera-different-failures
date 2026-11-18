#!/usr/bin/env python3
"""M1-Lane pilot analysis against the FROZEN criteria (protocol_frozen.json); never changes them.
  ufld     (scdf-ufld env, read-only): UFLD + decoder near-tie flags on every pilot / bridge render
  analyze  (scdf-carla env): labels, PG1-PG4 verdicts, route variability, render-unstable cells, cost
Writes results_continuation/m1_lane_pilot/analysis/ (refuses to overwrite).
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
P = REPO / "results_continuation" / "m1_lane_pilot"
A = P / "analysis"
A0, AS = 0.42 * 720, (1.0 - 0.42) * 720 / 71


def images():
    fz = json.loads((P / "protocol_frozen.json").read_text())
    rows = {r["route"]: r["rows"] for r in fz["routes"]}
    for rdir in sorted((P / "renders").iterdir()):
        for fdir in sorted(rdir.iterdir()):
            for sdir in sorted(fdir.iterdir()):
                for png in sorted(sdir.glob("*.png")):
                    yield ("pilot", rdir.name, int(fdir.name[3:]), int(sdir.name.split("_")[1]), int(png.stem), png,
                           {int(t): y for t, y in rows[rdir.name].items()})
    for sevdir in sorted((P / "bridge").iterdir()):
        for sdir in sorted(sevdir.iterdir()):
            for png in sorted(sdir.glob("*.png")):
                yield ("bridge", "dev_trial1", int(sevdir.name[3:]), int(sdir.name.split("_")[1]), int(png.stem), png, {9: 504, 25: 410})


def cmd_ufld():
    import torch
    A.mkdir(parents=True, exist_ok=False)
    from continuation.lane_eval import run_ufld_l1 as U
    net, cfg, s1 = U.s1_model(Path.home() / "Do_with_collected_data/third_party/Ultra-Fast-Lane-Detection-v2")
    assert s1["S1_pass"]
    tr = U.make_transform(cfg)
    out = []
    for kind, route, fog, ses, pose, png, rows in images():
        pred, w, h = U.infer(net, cfg, tr, png)
        L = U.decode_lane(pred, 1, cfg.row_anchor, w, h); R = U.decode_lane(pred, 2, cfg.row_anchor, w, h)
        top = torch.topk(pred["loc_row"][0], 2, dim=0)
        margin = (top.values[0] - top.values[1]).numpy()            # (72, 4)
        pex = pred["exist_row"].softmax(1)[0, 1].numpy()
        vc = pred["exist_row"].argmax(1)[0].numpy().sum(axis=0)
        for t, y in rows.items():
            lx, rx = U.x_at_y(L, float(y)), U.x_at_y(R, float(y))
            ka = int(np.clip(np.floor((y - A0) / AS), 0, 71)); kb = min(ka + 1, 71)
            nt = False
            for lane in (1, 2):
                nt |= bool(min(margin[ka, lane], margin[kb, lane]) < 0.01)
                nt |= bool(any(abs(pex[k, lane] - 0.5) < 0.01 and abs(A0 + k * AS - y) <= AS + 1e-6 for k in (ka, kb)))
                nt |= bool(vc[lane] in (36, 37))
            out.append({"kind": kind, "route": route, "fog": fog, "session": ses, "pose": pose, "target_m": t, "row_y": y,
                        "left_x": lx, "right_x": rx, "success": int(lx is not None and rx is not None and lx < rx), "near_tie": int(nt)})
    pd.DataFrame(out).to_csv(A / "ufld_cells.csv", index=False)
    print("ufld cells", len(out))


def feats(path):
    import cv2
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255
    dark = cv2.erode(img.min(axis=2), np.ones((15, 15), np.uint8)).astype(np.float64) / 255
    p = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2)
    yy, xx = np.indices(g.shape); r = np.hypot(yy - 360, xx - 640).astype(int); m = r < 360
    prof = np.bincount(r[m], p[m], minlength=360) / np.maximum(np.bincount(r[m], minlength=360), 1)
    return img, {"contrast": g.std(), "darkchannel": dark.mean()}, prof / prof.sum()


def label(df):
    L, R = df.left_x.astype(float), df.right_x.astype(float)
    av = L.notna() & R.notna() & (L >= 0) & (L < 1280) & (R >= 0) & (R < 1280) & (L < R)
    w = R - L
    gw = df.gt_right_x - df.gt_left_x
    valid = av & (w >= 0.5 * gw) & (w <= 1.5 * gw) & (L < df.gt_x) & (df.gt_x < R)
    err = ((L + R) / 2 - df.gt_x).abs() * df.m_per_px
    return av.astype(int), (~(av & valid & (err <= 0.30))).astype(int)


def cmd_analyze():
    out = A / "pilot_report.json"
    if out.exists():
        raise SystemExit("exists")
    fz = json.loads((P / "protocol_frozen.json").read_text())
    C = fz["criteria"]
    gt = pd.read_csv(P / "gt_eligibility.csv")
    u = pd.read_csv(A / "ufld_cells.csv")
    pu = u[u.kind == "pilot"].merge(gt, on=["route", "pose", "target_m", "row_y"], how="left")
    pu["available"], pu["fail"] = label(pu)
    el = pu[pu.eligible == 1].copy()
    # ---------------- PG1
    k = ["route", "fog", "pose", "target_m"]
    s1, s2 = el[el.session == 1].set_index(k), el[el.session == 2].set_index(k)
    j = s1.join(s2, lsuffix="_1", rsuffix="_2", how="inner")
    j["label_flip"] = j.fail_1 != j.fail_2
    j["success_flip"] = j.success_1 != j.success_2
    dx = np.r_[(j.left_x_1 - j.left_x_2).abs().dropna(), (j.right_x_1 - j.right_x_2).abs().dropna()]
    n_cells, n_flip = len(j), int(j.label_flip.sum())
    n_fail = float((j.fail_1.sum() + j.fail_2.sum()) / 2)
    c1 = C["PG1_render_protocol"]
    flips_ok = n_flip <= 1 if n_fail < 20 else (n_flip <= c1["label_flips_max_frac_cells"] * n_cells and n_flip <= c1["label_flips_max_frac_failures"] * n_fail)
    if n_fail >= 20:
        flips_ok = flips_ok and n_flip <= c1["label_flips_max_frac_cells"] * n_cells
    succ_ok = j.success_flip.mean() <= c1["ufld_success_flips_max_frac"]
    unstable = j[j.label_flip | j.success_flip].reset_index()
    unstable.to_csv(A / "render_unstable_cells.csv", index=False)
    # image scores and pixels
    F, profs, imgs = [], {}, {}
    for kind, route, fog, ses, pose, png, rows in images():
        if kind != "pilot":
            continue
        img, f, prof = feats(png)
        F.append({"route": route, "fog": fog, "session": ses, "pose": pose, **f})
        profs[(route, fog, ses, pose)] = prof
        imgs[(route, fog, ses, pose)] = png
    F = pd.DataFrame(F)
    import cv2
    pairs = []
    for (route, fog, ses, pose), prof in profs.items():
        if ses != 1 or (route, fog, 2, pose) not in profs:
            continue
        a = cv2.imread(str(imgs[(route, fog, 1, pose)])).astype(np.int16); b = cv2.imread(str(imgs[(route, fog, 2, pose)])).astype(np.int16)
        d = np.abs(a - b); mse = float((d.astype(float) ** 2).mean())
        f1 = F[(F.route == route) & (F.fog == fog) & (F.session == 1) & (F.pose == pose)].iloc[0]
        f2 = F[(F.route == route) & (F.fog == fog) & (F.session == 2) & (F.pose == pose)].iloc[0]
        c0 = F[(F.route == route) & (F.fog == 0) & (F.session == 1) & (F.pose == pose)].iloc[0]
        c9 = F[(F.route == route) & (F.fog == 90) & (F.session == 1) & (F.pose == pose)].iloc[0]
        r = {"route": route, "fog": fog, "pose": pose, "identical": bool(d.max() == 0), "frac_px_diff": float((d.max(axis=2) > 0).mean()),
             "mean_abs": float(d.mean()), "psnr": float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)}
        for s_ in ("contrast", "darkchannel"):
            r[f"{s_}_n2s"] = abs(f1[s_] - f2[s_]) / max(abs(c0[s_] - c9[s_]), 1e-12)
        r["spectrum_n2s"] = float(np.abs(prof - profs[(route, fog, 2, pose)]).sum() / max(np.abs(profs[(route, 0, 1, pose)] - profs[(route, 90, 1, pose)]).sum(), 1e-12))
        pairs.append(r)
    PR = pd.DataFrame(pairs)
    PR.to_csv(A / "image_pairs_session1_vs_2.csv", index=False)
    p95 = {s_: float(PR[f"{s_}_n2s"].quantile(0.95)) for s_ in ("contrast", "darkchannel", "spectrum")}
    img_ok = all(v <= c1["image_score_noise_to_fog_signal_p95_max"] for v in p95.values())
    pg1 = {"eligible_cell_pairs": n_cells, "failures_mean_per_session": n_fail, "label_flips": n_flip,
           "label_flip_frac_cells": n_flip / n_cells, "label_flip_frac_failures": n_flip / n_fail if n_fail else None,
           "ufld_success_flips": int(j.success_flip.sum()), "ufld_success_flip_frac": float(j.success_flip.mean()),
           "dx_median_px": float(np.median(dx)), "dx_p99_px": float(np.percentile(dx, 99)), "dx_max_px": float(dx.max()),
           "image_noise_to_signal_p95": p95, "pixels": {"identical": int(PR.identical.sum()), "of": len(PR),
                                                         "frac_px_diff_median": float(PR.frac_px_diff.median()),
                                                         "psnr_median": float(PR.psnr.median()), "psnr_min": float(PR.psnr.min())},
           "near_tie_cells_s1": int(el[el.session == 1].near_tie.sum()),
           "near_tie_among_unstable": int(unstable[["near_tie_1", "near_tie_2"]].max(axis=1).sum()) if len(unstable) else 0,
           "criteria": {"labels": bool(flips_ok), "ufld_success": bool(succ_ok), "image_scores": bool(img_ok)}}
    pg1["PASS"] = all(pg1["criteria"].values())
    # ---------------- PG2
    c2 = C["PG2_both_classes"]
    s = el[(el.fog == 90) & (el.target_m == 25)]
    per = s.groupby(["route", "session"]).agg(eligible=("fail", "size"), failures=("fail", "sum")).reset_index()
    per["nonfailures"] = per.eligible - per.failures
    per.to_csv(A / "pg2_fog90_25m_per_route.csv", index=False)
    p1 = per[per.session == 1]
    pg2 = {"per_route_session1": p1.drop(columns="session").to_dict("records"),
           "per_route_session2": per[per.session == 2].drop(columns="session").to_dict("records"),
           "pooled_failures_s1": int(p1.failures.sum()), "pooled_nonfailures_s1": int(p1.nonfailures.sum()),
           "routes_with_failures_s1": int((p1.failures > 0).sum())}
    pg2["PASS"] = bool(pg2["pooled_failures_s1"] >= c2["min_failures_pooled"] and pg2["pooled_nonfailures_s1"] >= c2["min_nonfailures_pooled"]
                       and pg2["routes_with_failures_s1"] >= c2["min_routes_with_failures"])
    # ---------------- PG3
    av9 = el[(el.fog == 0) & (el.target_m == 9)].groupby(["route", "session"]).available.mean().unstack()
    cams = []
    for rdir in sorted((P / "renders").iterdir()):
        fr = {(int(f.name[3:]), int(sd.name.split("_")[1])): pd.read_csv(sd / "frames_rendered.csv") for f in rdir.iterdir() for sd in f.iterdir()}
        base = fr[(0, 1)]
        cams.append(max(float(np.abs(v[["cam_x", "cam_y", "cam_z", "cam_yaw"]].to_numpy() - base[["cam_x", "cam_y", "cam_z", "cam_yaw"]].to_numpy()).max()) for v in fr.values()))
    routes_csv_marked = all(pd.read_csv(f).columns.isin(["left_marking", "right_marking"]).sum() == 2 for f in (P / "routes").glob("*.csv"))
    pg3 = {"clear_availability_9m": {r: dict(v) for r, v in av9.round(3).iterrows()},
           "max_camera_pose_diff_across_fogs_sessions": max(cams), "markings_recorded": routes_csv_marked}
    pg3["PASS"] = bool((av9.min(axis=1) >= C["PG3_sanity"]["clear_availability_9m_min_per_route"]).all() and max(cams) <= 1e-3 and routes_csv_marked)
    # ---------------- PG4 bridge (never pooled with pilot)
    from continuation.lane_eval import geometry as G
    b = u[u.kind == "bridge"]
    l1 = pd.read_csv(REPO / "results_continuation/lane_eval/l1/inference/pass_1/per_frame_grid_predictions.csv")
    elv = pd.read_csv(REPO / "results_continuation/lane_eval/l1_feasibility/eligibility_dense_rows.csv")
    elv = elv[(elv.pose_set == "trial_1") & elv.row_y.isin([504, 410])]
    pg4 = {}
    for sev, rec in ((0, "stop3_clear_0_drift_0p75_trial_1"), (30, "stop3_fog_30_drift_0p75_trial_1")):
        orig = pd.read_csv(REPO / f"data/recordings/{rec}/frames.csv").set_index("sample_id")
        cam_err, imgst = [], []
        for ses in (1, 2):
            fr = pd.read_csv(P / "bridge" / f"sev{sev}" / f"session_{ses}" / "frames_rendered.csv")
            for _, r in fr.iterrows():
                sid = int(r["name"]); o = orig.loc[sid]
                exp = G.carla_matrix(o.ego_x, o.ego_y, o.ego_z, o.ego_pitch, o.ego_yaw, o.ego_roll) @ G.carla_matrix(1.5, 0, 1.7, 0, 0, 0)
                cam_err.append(float(np.linalg.norm(exp[:3, 3] - np.array([r.cam_x, r.cam_y, r.cam_z]))))
                if ses == 1:
                    a = cv2.imread(str(REPO / f"data/recordings/{rec}/frames/{sid:04d}.png"), cv2.IMREAD_COLOR).astype(np.int16)
                    bb = cv2.imread(str(P / "bridge" / f"sev{sev}" / "session_1" / f"{sid:04d}.png")).astype(np.int16)
                    d = np.abs(a - bb); mse = float((d.astype(float) ** 2).mean())
                    imgst.append({"mean_abs": float(d.mean()), "psnr": 10 * np.log10(255 ** 2 / mse) if mse else float("inf")})
        bb = b[(b.fog == sev) & (b.session == 1)].rename(columns={"pose": "sample_id"})
        ref = l1[(l1.severity == sev) & (l1.trial == 1) & l1.row_y.isin([504, 410])]
        jj = bb.merge(ref, on=["sample_id", "row_y"], suffixes=("_p1", "_orig"))
        jj = jj.merge(elv[["sample_id", "row_y", "eligible", "gt_x", "gt_left_x", "gt_right_x", "m_per_px"]], on=["sample_id", "row_y"])
        jj = jj[jj.eligible == 1]
        a1 = jj.rename(columns={"left_x_p1": "left_x", "right_x_p1": "right_x"}); _, f_new = label(a1)
        a2 = jj.drop(columns=["left_x_p1", "right_x_p1"]).rename(columns={"left_x_orig": "left_x", "right_x_orig": "right_x"}); _, f_old = label(a2)
        I = pd.DataFrame(imgst)
        pg4[f"sev{sev}"] = {"max_camera_err_m": max(cam_err), "image_vs_original_psnr_median": float(I.psnr.median()),
                            "image_vs_original_mean_abs": float(I.mean_abs.mean()), "eligible_cells_compared": len(jj),
                            "ufld_success_flips_vs_original": int((jj.success_p1 != jj.success_orig).sum()),
                            "label_flips_vs_original": int((f_new.values != f_old.values).sum()),
                            "failures_original": int(f_old.sum()), "failures_P1": int(f_new.sum())}
    pg4["PASS"] = bool(all(v["max_camera_err_m"] <= 1e-3 for v in pg4.values() if isinstance(v, dict)))
    # ---------------- route variability, cost
    rv = el[el.session == 1].groupby(["route", "fog", "target_m"]).agg(eligible=("fail", "size"), failures=("fail", "sum"),
                                                                       availability=("available", "mean"), near_tie=("near_tie", "mean")).reset_index()
    rv.to_csv(A / "route_variability_session1.csv", index=False)
    metas = [json.loads(p.read_text()) for p in (P / "renders").glob("*/*/*/meta.json")]
    bmetas = [json.loads(p.read_text()) for p in (P / "bridge").glob("*/*/meta.json")]
    sec = sum(m["seconds"] for m in metas)
    n = sum(m["n"] for m in metas)
    du = subprocess.check_output(["du", "-sb", str(P / "renders"), str(P / "bridge")], text=True).split()
    per_pose_s = sec / n
    full_renders = 11200 * 1.2
    cost = {"pilot_renders": n, "batches": len(metas), "render_seconds_sum": round(sec, 1), "seconds_per_pose_per_server": round(per_pose_s, 2),
            "bridge_renders": sum(m["n"] for m in bmetas), "disk_bytes_renders": int(du[0]), "disk_bytes_bridge": int(du[2]),
            "projected_full_M1_lane": {"renders": int(full_renders), "server_hours": round(full_renders * per_pose_s / 3600, 1),
                                       "wall_hours_2_gpus": round(full_renders * per_pose_s / 3600 / 2, 1),
                                       "disk_GB": round(full_renders * int(du[0]) / n / 1e9, 1)}}
    rep = {"frozen_utc": fz["frozen_utc"], "PG1": pg1, "PG2": pg2, "PG3": pg3, "PG4": pg4, "cost": cost,
           "ALL_MANDATORY_PASS": bool(pg1["PASS"] and pg2["PASS"] and pg3["PASS"] and pg4["PASS"])}
    out.write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(rv.pivot_table(index=["route", "target_m"], columns="fog", values="failures").to_string())
    print(rv.pivot_table(index=["route", "target_m"], columns="fog", values="eligible").to_string())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["ufld", "analyze"]); a = ap.parse_args()
    {"ufld": cmd_ufld, "analyze": cmd_analyze}[a.cmd]()


if __name__ == "__main__":
    main()
