"""POST-HOC, EXPLORATORY. Render-stability audit of M1-Lane repeat batches (read-only on the frozen run).

Reads results_continuation/m1_lane/{manifests,renders,validation,inference}; writes only to
results_continuation/m1_lane_posthoc/audit/. No CARLA, no GPU, no inference.
Run: ~/miniconda3/envs/scdf/bin/python -I continuation/m1lane_posthoc/audit_render.py
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPO = Path.home() / "Do_with_collected_data/scdf"
SRC = REPO / "results_continuation/m1_lane"
OUT = REPO / "results_continuation/m1_lane_posthoc/audit"
MAP_ROUTES = {("E12_Town07", 60), ("E12_Town07", 0), ("C1_Town03", 60), ("E08_Town06", 60)}
DS = 4  # downsample factor for stored difference maps


def gray(p):
    a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
    return a, a @ np.array([0.299, 0.587, 0.114])


def pair_job(args):
    route, fog, pose, p1, p2, keep_map = args
    a1, g1 = gray(p1)
    a2, g2 = gray(p2)
    d = g2 - g1
    ad = np.abs(d)
    H = d.shape[0]
    r = {"route": route, "fog": fog, "pose": pose,
         "identical": bool(np.array_equal(a1, a2)),
         "mean_gray_s1": g1.mean(), "mean_gray_s2": g2.mean(),
         "signed_dgray": d.mean(), "mean_absdiff": ad.mean(), "p99_absdiff": float(np.percentile(ad, 99)),
         "frac_px_gt_2": float((ad > 2 / 255).mean()), "frac_px_gt_10": float((ad > 10 / 255).mean()),
         "dgray_top": d[: H // 3].mean(), "dgray_mid": d[H // 3: 2 * H // 3].mean(), "dgray_bottom": d[2 * H // 3:].mean(),
         "absdiff_top": ad[: H // 3].mean(), "absdiff_mid": ad[H // 3: 2 * H // 3].mean(), "absdiff_bottom": ad[2 * H // 3:].mean(),
         # lane-relevant band: rows 400-520 (UFLD target rows 410-502), centre half of the image
         "dgray_laneband": d[400:520, 320:960].mean(), "absdiff_laneband": ad[400:520, 320:960].mean()}
    for c, n in enumerate("RGB"):
        r[f"d{n}"] = float((a2[..., c] - a1[..., c]).mean())
    # global affine fit g2 ~ a*g1 + b (does a single exposure/tone change explain the difference?)
    x, y = g1[::4, ::4].ravel(), g2[::4, ::4].ravel()
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    r["affine_gain"], r["affine_offset"] = float(coef[0]), float(coef[1])
    r["affine_resid_mae"] = float(np.abs(resid).mean())
    r["absdiff_explained_by_affine"] = float(1 - np.abs(resid).mean() / max(np.abs(y - x).mean(), 1e-12))
    m = None
    if keep_map:
        m = d.reshape(H // DS, DS, d.shape[1] // DS, DS).mean(axis=(1, 3)).astype(np.float32)
    return r, m


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # ---- batch metadata for every repeat batch pair
    man = {p.stem: json.loads(p.read_text()) for p in (SRC / "manifests").glob("*.json")}
    s2 = [k for k, v in man.items() if v["batch"]["session"] == 2]
    meta, jobs = [], []
    for k2 in sorted(s2):
        b2 = man[k2]["batch"]
        k1 = [k for k, v in man.items() if v["batch"]["session"] == 1 and v["batch"]["route"] == b2["route"] and v["batch"]["fog"] == b2["fog"]][0]
        b1 = man[k1]["batch"]
        d1, d2 = SRC / man[k1]["dir"], SRC / man[k2]["dir"]
        f1 = pd.read_csv(d1 / "frames_rendered.csv", dtype={"name": str})
        f2 = pd.read_csv(d2 / "frames_rendered.csv", dtype={"name": str})
        fd = (f2.frame - f1.frame)
        meta.append({"route": b2["route"], "town": b2["town"], "fog": b2["fog"],
                     "gpu_s1": man[k1]["gpu"], "gpu_s2": man[k2]["gpu"], "cross_gpu": man[k1]["gpu"] != man[k2]["gpu"],
                     "order_s1": b1["order"], "order_s2": b2["order"],
                     "start_s1": man[k1]["render_start_utc"], "start_s2": man[k2]["render_start_utc"],
                     "seconds_s1": man[k1]["meta"]["seconds"], "seconds_s2": man[k2]["meta"]["seconds"],
                     "frame_offset_s2_minus_s1_median": float(fd.median()), "frame_offset_min": int(fd.min()), "frame_offset_max": int(fd.max()),
                     "first_frame_s1": int(f1.frame.iloc[0]), "first_frame_s2": int(f2.frame.iloc[0]),
                     "cam_pose_identical": bool(np.allclose(f1[["cam_x", "cam_y", "cam_z", "cam_yaw"]], f2[["cam_x", "cam_y", "cam_z", "cam_yaw"]], atol=1e-4)),
                     "png_identical_count": int((f1.png_sha256 == f2.png_sha256).sum())})
        keep = (b2["route"], b2["fog"]) in MAP_ROUTES
        for i in range(len(f1)):
            jobs.append((b2["route"], b2["fog"], i, str(d1 / f"{i:03d}.png"), str(d2 / f"{i:03d}.png"), keep))
    M = pd.DataFrame(meta)
    M.to_csv(OUT / "repeat_batch_metadata.csv", index=False)
    print(f"{len(M)} repeat batch pairs, {len(jobs)} image pairs", flush=True)
    rows, maps = [], {}
    with ProcessPoolExecutor(32) as ex:
        for r, m in ex.map(pair_job, jobs, chunksize=8):
            rows.append(r)
            if m is not None:
                maps.setdefault((r["route"], r["fog"]), []).append((r["pose"], m))
    PX = pd.DataFrame(rows).sort_values(["route", "fog", "pose"])
    PX.to_csv(OUT / "pixel_pair_stats.csv", index=False)
    for (route, fog), lst in maps.items():
        lst.sort()
        arr = np.stack([m for _, m in lst])
        np.save(OUT / f"diffmap_{route}_fog{fog:02d}.npy", arr)
    agg = PX.groupby(["route", "fog"]).agg(
        identical=("identical", "sum"), mean_absdiff=("mean_absdiff", "mean"), signed_dgray_mean=("signed_dgray", "mean"),
        signed_dgray_sd=("signed_dgray", "std"), frac_px_gt_10=("frac_px_gt_10", "mean"),
        absdiff_top=("absdiff_top", "mean"), absdiff_mid=("absdiff_mid", "mean"), absdiff_bottom=("absdiff_bottom", "mean"),
        absdiff_laneband=("absdiff_laneband", "mean"), affine_gain=("affine_gain", "median"), affine_offset=("affine_offset", "median"),
        affine_explained=("absdiff_explained_by_affine", "median")).reset_index()
    agg = M.merge(agg, on=["route", "fog"])
    agg.to_csv(OUT / "repeat_batch_pixel_summary.csv", index=False)

    # ---- per route x fog feature stability (VA3 recomputed per stratum, incl. brightness), raw and noise-to-signal
    F = pd.read_csv(SRC / "validation/image_features.csv")
    PR = np.load(SRC / "validation/image_profiles.npy")
    pairs = pd.read_csv(SRC / "validation/repeat_image_pairs.csv")
    idx = {(r.route, r.fog, r.session, r.pose): i for i, r in enumerate(F.itertuples())}
    raw = []
    for r in pairs.itertuples():
        i, j = idx[(r.route, r.fog, 2, r.pose)], idx[(r.route, r.fog, 1, r.pose)]
        c0, c9 = idx[(r.route, 0, 1, r.pose)], idx[(r.route, 90, 1, r.pose)]
        row = {"route": r.route, "fog": r.fog, "pose": r.pose}
        for s in ("contrast", "darkchannel", "brightness"):
            row[f"{s}_abs"] = abs(F.at[i, s] - F.at[j, s])
            row[f"{s}_signal"] = abs(F.at[c0, s] - F.at[c9, s])
            row[f"{s}_signed_s2_minus_s1"] = F.at[i, s] - F.at[j, s]
        row["spectrum_abs"] = float(np.abs(PR[i] - PR[j]).sum())
        row["spectrum_signal"] = float(np.abs(PR[c0] - PR[c9]).sum())
        raw.append(row)
    RW = pairs.merge(pd.DataFrame(raw), on=["route", "fog", "pose"])
    RW.to_csv(OUT / "repeat_feature_pairs_raw.csv", index=False)
    sc = ["contrast", "darkchannel", "spectrum", "brightness"]
    st = []
    for (route, fog), g in RW.groupby(["route", "fog"]):
        row = {"route": route, "fog": fog, "n_pairs": len(g)}
        for s in sc:
            row[f"{s}_n2s_p95"] = g[f"{s}_n2s"].quantile(0.95)
            row[f"{s}_n2s_frac_gt_0.05"] = (g[f"{s}_n2s"] > 0.05).mean()
            row[f"{s}_abs_median"] = g[f"{s}_abs"].median()
            row[f"{s}_signal_median"] = g[f"{s}_signal"].median()
        row["brightness_signed_median"] = g["brightness_signed_s2_minus_s1"].median()
        row["brightness_signed_frac_positive"] = (g["brightness_signed_s2_minus_s1"] > 0).mean()
        row["unstable_any_frozen_score_p95_gt_0.05"] = bool(any(row[f"{s}_n2s_p95"] > 0.05 for s in sc[:3]))
        row["unstable_incl_brightness_p95_gt_0.05"] = bool(any(row[f"{s}_n2s_p95"] > 0.05 for s in sc))
        st.append(row)
    ST = pd.DataFrame(st)
    ST.to_csv(OUT / "stability_per_route_fog.csv", index=False)
    # why pooled VA3 passed: pooled p95 with and without Town07, share of pairs above 0.05
    why = {"pooled_pairs": len(RW), "town07_pairs": int((RW.route == "E12_Town07").sum())}
    for s in sc:
        why[s] = {"pooled_p95": float(RW[f"{s}_n2s"].quantile(0.95)),
                  "pooled_p95_without_E12": float(RW[RW.route != "E12_Town07"][f"{s}_n2s"].quantile(0.95)),
                  "pooled_frac_pairs_gt_0.05": float((RW[f"{s}_n2s"] > 0.05).mean()),
                  "E12_frac_pairs_gt_0.05": float((RW[RW.route == "E12_Town07"][f"{s}_n2s"] > 0.05).mean()),
                  "E12_p95": float(RW[RW.route == "E12_Town07"][f"{s}_n2s"].quantile(0.95)),
                  "worst_other_route_fog_p95": float(ST[ST.route != "E12_Town07"][f"{s}_n2s_p95"].max()),
                  "in_frozen_gate": s != "brightness"}
    (OUT / "va3_pooling_explanation.json").write_text(json.dumps(why, indent=1))

    # ---- UFLD output stability on repeat batches (existing inference outputs, no re-inference)
    I = pd.concat([pd.read_csv(p) for p in sorted((SRC / "inference/parts").glob("*_img.csv.gz"))])
    C = pd.concat([pd.read_csv(p) for p in sorted((SRC / "inference/parts").glob("*_cells.csv.gz"))])
    k = ["route", "fog", "pose"]
    Ij = I[I.session == 1].merge(I[I.session == 2], on=k, suffixes=("_1", "_2"))
    Ck = k + ["target_m"]
    Cj = C[C.session == 1].merge(C[C.session == 2], on=Ck, suffixes=("_1", "_2"))
    Cj["dx_left"] = (Cj.left_x_2 - Cj.left_x_1).abs()
    Cj["dx_right"] = (Cj.right_x_2 - Cj.right_x_1).abs()
    Cj["success_flip"] = Cj.success_1 != Cj.success_2
    u1 = Ij.groupby(["route", "fog"]).apply(lambda g: pd.Series({
        "pexist_far_mean_s1": g.pexist_far_1.mean(), "pexist_far_mean_s2": g.pexist_far_2.mean(),
        "pexist_far_abs_diff_median": (g.pexist_far_2 - g.pexist_far_1).abs().median(),
        "pexist_far_signed_diff_mean": (g.pexist_far_2 - g.pexist_far_1).mean(),
        "margin_far_signed_diff_mean": (g.margin_far_2 - g.margin_far_1).mean(),
        "reach_signed_diff_mean": (g.reach_2 - g.reach_1).mean()}), include_groups=False).reset_index()
    u2 = Cj.groupby(["route", "fog"]).apply(lambda g: pd.Series({
        "cells_all": len(g), "success_s1": g.success_1.mean(), "success_s2": g.success_2.mean(),
        "success_flips_all_cells": int(g.success_flip.sum()),
        "flips_s1fail_s2ok": int(((g.success_1 == 0) & (g.success_2 == 1)).sum()),
        "flips_s1ok_s2fail": int(((g.success_1 == 1) & (g.success_2 == 0)).sum()),
        "dx_median_px": np.nanmedian(np.r_[g.dx_left, g.dx_right]),
        "dx_p95_px": np.nanpercentile(np.r_[g.dx_left, g.dx_right], 95)}), include_groups=False).reset_index()
    U = u1.merge(u2, on=["route", "fog"])
    U.to_csv(OUT / "ufld_repeat_stability.csv", index=False)
    # E12 fog60 per pose: image change vs output change vs label flip
    L = pd.read_csv(SRC / "validation/labels_eligible_cells.csv.gz")
    lj = L[L.session == 1].merge(L[L.session == 2], on=Ck, suffixes=("_1", "_2"))
    e = lj[(lj.route == "E12_Town07") & (lj.fog == 60)]
    fl = e.groupby("pose").apply(lambda g: pd.Series({"elig_cells": len(g), "label_flips": int((g.fail_1 != g.fail_2).sum()),
                                                      "fail_s1": int(g.fail_1.sum()), "fail_s2": int(g.fail_2.sum())}), include_groups=False).reset_index()
    pp = PX[(PX.route == "E12_Town07") & (PX.fog == 60)][["pose", "signed_dgray", "mean_absdiff", "dgray_laneband", "absdiff_laneband", "affine_gain", "affine_offset"]]
    ip = Ij[(Ij.route == "E12_Town07") & (Ij.fog == 60)][["pose", "pexist_far_1", "pexist_far_2"]]
    EP = pp.merge(ip, on="pose").merge(fl, on="pose", how="left").fillna({"elig_cells": 0, "label_flips": 0})
    EP.to_csv(OUT / "E12_fog60_per_pose.csv", index=False)
    corr = {"spearman_absdiff_vs_flips": float(EP[["mean_absdiff", "label_flips"]].rank().corr().iloc[0, 1]),
            "spearman_laneband_absdiff_vs_flips": float(EP[["absdiff_laneband", "label_flips"]].rank().corr().iloc[0, 1]),
            "spearman_pose_vs_signed_dgray": float(EP[["pose", "signed_dgray"]].rank().corr().iloc[0, 1]),
            "frac_poses_s2_brighter": float((EP.signed_dgray > 0).mean()),
            "eligible_label_cells_E12_fog60_pairs": int(len(e)),
            "label_flips_s1fail_s2ok": int(((e.fail_1 == 1) & (e.fail_2 == 0)).sum()),
            "label_flips_s1ok_s2fail": int(((e.fail_1 == 0) & (e.fail_2 == 1)).sum())}
    (OUT / "E12_fog60_correlations.json").write_text(json.dumps(corr, indent=1))
    print("audit done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
