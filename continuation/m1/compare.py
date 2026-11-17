#!/usr/bin/env python3
"""F1 (render reproducibility) and F2 (bridge to the original development data): geometry, GT and images.
Run in scdf-carla (numpy, pandas, OpenCV). Writes results_continuation/m1_feasibility/{f1,f2}/."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from continuation.lane_eval import geometry as G
from continuation.lane_eval import config as LC

REPO = Path(__file__).resolve().parents[2]
R = REPO / "results_continuation" / "m1_feasibility"


def load(p):
    return cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def ssim(a, b):
    a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64); b = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = blur(a), blur(b)
    va, vb, cab = blur(a * a) - ma ** 2, blur(b * b) - mb ** 2, blur(a * b) - ma * mb
    s = ((2 * ma * mb + C1) * (2 * cab + C2)) / ((ma ** 2 + mb ** 2 + C1) * (va + vb + C2))
    return float(s.mean())


def img_stats(a, b):
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    mse = float((d.astype(np.float64) ** 2).mean())
    return {"identical": bool(d.max() == 0), "frac_pixels_diff": float((d.max(axis=2) > 0).mean()),
            "max_abs": int(d.max()), "mean_abs": float(d.mean()),
            "psnr_db": float("inf") if mse == 0 else float(10 * np.log10(255 ** 2 / mse)), "ssim": ssim(a, b)}


def lane_gt_from_cam(row, route):
    """lane centre GT at y=504 projected from the RENDERED camera transform."""
    c2w = G.carla_matrix(row.cam_x, row.cam_y, row.cam_z, row.cam_pitch, row.cam_yaw, row.cam_roll)
    w2c = np.linalg.inv(c2w)
    cur = float(row.route_s_m)
    sel = (route.route_s_m >= cur - 1e-6) & (route.route_s_m <= cur + LC.LOOK_FORWARD_M)
    u, v, d = G.project(route.loc[sel, ["lane_x", "lane_y", "lane_z"]].to_numpy(float), w2c)
    cr = G.first_crossing(u, v, 504.0)
    return np.nan if cr is None else cr["u"]


def main():
    f1, f2 = R / "f1", R / "f2"
    for d in (f1, f2):
        d.mkdir(exist_ok=False)
    A, B, F = R / "f1_session_a_clear", R / "f1_session_b_clear", R / "f2_session_a_fog30"
    sids = json.loads((A / "render_meta.json").read_text())["sids"]
    # ---------------- F1
    rows = [{"sample_id": s, **img_stats(load(A / f"{s:04d}.png"), load(B / f"{s:04d}.png"))} for s in sids]
    t1 = pd.DataFrame(rows)
    fa, fb = pd.read_csv(A / "frames_rendered.csv"), pd.read_csv(B / "frames_rendered.csv")
    num = [c for c in fa.columns if c not in ("frame",)]
    f1res = {"images": len(t1), "identical_images": int(t1.identical.sum()), "max_abs_diff": int(t1.max_abs.max()),
             "max_frac_pixels_diff": float(t1.frac_pixels_diff.max()), "min_psnr_db": float(t1.psnr_db.min()),
             "min_ssim": float(t1.ssim.min()),
             "transforms_and_gt_max_abs_diff": float(np.nanmax(np.abs(fa[num].to_numpy(float) - fb[num].to_numpy(float))))}
    t1.to_csv(f1 / "f1_pixel_reproducibility.csv", index=False)
    (f1 / "f1_summary.json").write_text(json.dumps(f1res, indent=1))
    # ---------------- F2
    route = pd.read_csv(REPO / LC.ROUTE_CSV)
    out, geo = [], []
    for name, rd, rec in (("clear", A, "stop3_clear_0_drift_0p75_trial_1"), ("fog30", F, "stop3_fog_30_drift_0p75_trial_1")):
        orig = pd.read_csv(REPO / f"data/recordings/{rec}/frames.csv").set_index("sample_id")
        rend = pd.read_csv(rd / "frames_rendered.csv").set_index("sample_id")
        for s in sids:
            o, r = orig.loc[s], rend.loc[s]
            exp = G.carla_matrix(o.ego_x, o.ego_y, o.ego_z, o.ego_pitch, o.ego_yaw, o.ego_roll) @ G.carla_matrix(*LC.CAMERA_XYZ, 0, 0, 0)
            cam_err = float(np.linalg.norm(exp[:3, 3] - np.array([r.cam_x, r.cam_y, r.cam_z])))
            yaw_err = abs(((r.cam_yaw - o.ego_yaw) + 180) % 360 - 180)
            veh_err = float(np.linalg.norm([r.veh_x - o.ego_x, r.veh_y - o.ego_y, r.veh_z - o.ego_z]))
            rr = r.copy(); rr["route_s_m"] = o.route_s_m
            lane_new = lane_gt_from_cam(rr, route)
            box_err = (float(np.nanmax(np.abs(np.array([r.box_x1 - o.sign_bbox_x1, r.box_y1 - o.sign_bbox_y1,
                                                        r.box_x2 - o.sign_bbox_x2, r.box_y2 - o.sign_bbox_y2]))))
                       if "box_x1" in r and np.isfinite(r.get("box_x1", np.nan)) and np.isfinite(o.sign_bbox_x1) else np.nan)
            geo.append({"set": name, "sample_id": s, "vehicle_pos_err_m": veh_err, "camera_pos_err_m": cam_err,
                        "camera_yaw_err_deg": yaw_err, "sign_box_max_abs_px": box_err,
                        "lane_gt_x_saved": o.lane_gt_x, "lane_gt_x_from_render": lane_new,
                        "lane_gt_abs_px": abs(lane_new - o.lane_gt_x) if np.isfinite(o.lane_gt_x) else np.nan})
            out.append({"set": name, "sample_id": s, **img_stats(load(REPO / f"data/recordings/{rec}/frames/{s:04d}.png"),
                                                                  load(rd / f"{s:04d}.png"))})
    g, im = pd.DataFrame(geo), pd.DataFrame(out)
    g.to_csv(f2 / "f2_geometry_gt.csv", index=False)
    im.to_csv(f2 / "f2_image_vs_original.csv", index=False)
    f2res = {"poses": len(g), "max_vehicle_pos_err_m": float(g.vehicle_pos_err_m.max()),
             "max_camera_pos_err_m": float(g.camera_pos_err_m.max()), "max_camera_yaw_err_deg": float(g.camera_yaw_err_deg.max()),
             "max_sign_box_err_px": float(g.sign_box_max_abs_px.max()), "max_lane_gt_err_px": float(g.lane_gt_abs_px.max()),
             "image_vs_original": {k: {"identical": int(v.identical.sum()), "mean_abs_mean": float(v.mean_abs.mean()),
                                       "max_abs_max": int(v.max_abs.max()), "frac_pixels_diff_mean": float(v.frac_pixels_diff.mean()),
                                       "psnr_db_median": float(v.psnr_db.median()), "psnr_db_min": float(v.psnr_db.min()),
                                       "ssim_median": float(v.ssim.median()), "ssim_min": float(v.ssim.min())}
                                   for k, v in im.groupby("set")}}
    (f2 / "f2_summary.json").write_text(json.dumps(f2res, indent=1))
    # difference heatmap of the worst clear frame (for inspection)
    worst = im[im.set == "clear"].sort_values("mean_abs").iloc[-1]
    a = load(REPO / f"data/recordings/stop3_clear_0_drift_0p75_trial_1/frames/{int(worst.sample_id):04d}.png")
    b = load(A / f"{int(worst.sample_id):04d}.png")
    diff = np.clip(np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2) * 4, 0, 255).astype(np.uint8)
    cv2.imwrite(str(f2 / f"f2_absdiff_x4_clear_{int(worst.sample_id):04d}.png"), diff)
    print(json.dumps({"F1": f1res, "F2": f2res}, indent=1))


if __name__ == "__main__":
    main()
