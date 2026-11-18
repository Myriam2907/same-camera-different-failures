#!/usr/bin/env python3
"""M1-Lane pilot under the frozen bounded-variability protocol P1 (scdf-carla env).

  freeze                      choose the 4 pilot routes by the frozen rule, extract route geometry / markings from the
                              CARLA map, fix distance rows, compute GT + eligibility, write protocol_frozen.json
                              (P1, PG1-PG4, hashes). Refuses to overwrite.
  render --route R --fog F --session S --port P   one fresh-session batch under P1 (orchestrator restarts the server)
  bridge --sev S --session K --port P             PG4: development poses (trial 1, samples 51-127 step 4) under P1
Outputs: results_continuation/m1_lane_pilot/ (never overwritten).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import queue
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import carla

from continuation.m1 import render as RN
from continuation.lane_eval import geometry as G

COL = RN.COL
REPO = RN.REPO
OUT = REPO / "results_continuation" / "m1_lane_pilot"
PILOT_TOWNS = ["Town03", "Town04", "Town05", "Town06"]
FOGS = [0, 30, 60, 90]
N_POSES, STEP, ROUTE_M = 60, 0.5, 95.0
TARGETS_M = [9, 15, 21, 25]
BAND_HALF_M = 0.5
P1 = {"exposure": "histogram (CARLA defaults: exposure_speed_up 3, exposure_speed_down 1, bloom 0.675, lens flare 0.1)",
      "motion_blur_intensity": 0.0, "sensor_tick": 0.0, "image": [1280, 720], "fov": 90.0,
      "camera_xyz_on_vehicle": [1.5, 0.0, 1.7], "vehicle": "vehicle.tesla.model3, physics off, z = waypoint z + 0.25",
      "weather": "ClearNoon; fog_density = severity, fog_distance 0, fog_falloff 0.2 (collector make_weather); wind_intensity 0",
      "settle_ticks": 60, "warmup_ticks_first_pose": 60, "fixed_delta_s": 0.05, "synchronous": True,
      "order": "far-to-near along the route = driving direction, pose index 0 -> 59, identical every batch",
      "session": "fresh CARLA server per (route, fog, session) batch", "repeat": "2 independent sessions for every batch",
      "pose": "lane centre (waypoint transform), no lateral offset"}
PG = {
    "PG1_render_protocol": {"label_flips_max_frac_cells": 0.01, "label_flips_max_frac_failures": 0.05,
                            "label_flips_if_failures_lt_20": "<= 1 flip", "ufld_success_flips_max_frac": 0.01,
                            "image_score_noise_to_fog_signal_p95_max": 0.05,
                            "image_scores": ["contrast", "darkchannel", "spectrum"],
                            "definition": "session 1 vs session 2, all eligible cells; noise/signal per pose = |score_s1 - score_s2| / "
                                          "|score_fog0 - score_fog90| (session 1); 95th percentile over poses x routes x fogs"},
    "PG2_both_classes": {"stratum": "Fog90 x 25 m band (24.5-25.5 m)", "min_failures_pooled": 10, "min_nonfailures_pooled": 10,
                         "min_routes_with_failures": 2, "labels": "session 1 (primary); session 2 reported"},
    "PG3_sanity": {"clear_availability_9m_min_per_route": 0.9, "gt_identical_across_fogs": True, "markings_recorded": True},
    "PG4_bridge": {"definition": "20 development poses (trial 1, samples 51-127 step 4) at Clear and Fog30 rendered under P1; "
                                 "camera / GT must match the saved originals (camera <= 1e-3 m, GT <= 1e-2 px); image and UFLD "
                                 "shift vs saved originals reported, never pooled",
                   "pass": "comparison completed and geometry/GT match"},
    "mandatory": ["PG1", "PG2", "PG3", "PG4"],
    "lane_label": "fail = NOT(available AND geometrically valid AND |centre error| <= 0.30 m) (L1 rule)",
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def client(port):
    c = carla.Client("127.0.0.1", port)
    c.set_timeout(180.0)
    return c


def sync(c, town):
    w = c.get_world()
    if not w.get_map().name.endswith(town):
        w = c.load_world(town)
    s = w.get_settings(); s.synchronous_mode, s.fixed_delta_seconds = True, 0.05
    w.apply_settings(s); w.tick()
    return w


def marked(mk):
    return mk is not None and "NONE" not in str(mk.type).upper()


# ------------------------------------------------------------------ freeze
def route_points(m, x, y, road, lane):
    wp = None
    for z in np.arange(-20.0, 60.0, 0.5):          # stacked roads (overpasses): match road/lane and xy, not z = 0
        c_ = m.get_waypoint(carla.Location(x=x, y=y, z=float(z)), project_to_road=True, lane_type=carla.LaneType.Driving)
        if c_ is not None and c_.road_id == road and c_.lane_id == lane and                 np.hypot(c_.transform.location.x - x, c_.transform.location.y - y) < 0.5:
            wp = c_
            break
    if wp is None:
        raise RuntimeError(f"start waypoint for road {road} lane {lane} at ({x:.1f},{y:.1f}) not found")
    pts, cur = [wp], wp
    for _ in range(int(ROUTE_M / STEP)):
        cur = cur.next(STEP)[0]
        pts.append(cur)
    rows = []
    for i, p in enumerate(pts):
        t = p.transform
        rows.append({"idx": i, "s_m": i * STEP, "x": t.location.x, "y": t.location.y, "z": t.location.z,
                     "pitch": t.rotation.pitch, "yaw": t.rotation.yaw, "roll": t.rotation.roll,
                     "is_junction": int(p.is_junction), "road_id": p.road_id, "lane_id": p.lane_id,
                     "lane_width": p.lane_width, "left_marking": str(p.left_lane_marking.type).split(".")[-1],
                     "right_marking": str(p.right_lane_marking.type).split(".")[-1],
                     "markings_present": int(marked(p.left_lane_marking) and marked(p.right_lane_marking))})
    return pd.DataFrame(rows)


def pose_frame(r):
    return {"ego_x": r.x, "ego_y": r.y, "ego_z": r.z + 0.25, "ego_pitch": r.pitch, "ego_yaw": r.yaw, "ego_roll": r.roll}


def gt_for_pose(route, k, rows_y):
    """Centre / edge GT at the given rows for pose k (poses are route points 0..N_POSES-1)."""
    w2c, cam = G.world_to_camera(pose_frame(route.iloc[k]))
    sel = route.iloc[k:]
    xyz = sel[["x", "y", "z"]].to_numpy(float)
    rv = G.right_vector(sel.pitch.to_numpy(float), sel.yaw.to_numpy(float), sel.roll.to_numpy(float))
    half = sel.lane_width.to_numpy(float)[:, None] / 2
    u, v, d = G.project(xyz, w2c)
    ua, va, _ = G.project(xyz - half * rv, w2c)
    ub, vb, _ = G.project(xyz + half * rv, w2c)
    out = []
    for y in rows_y:
        cr = G.first_crossing(u, v, float(y), extra={"depth": d, "X": xyz[:, 0], "Y": xyz[:, 1], "Z": xyz[:, 2], "s": sel.s_m.to_numpy(float)})
        if cr is None:
            out.append({"row_y": y, "crossing": 0}); continue
        pa, pb = G.first_crossing(ua, va, float(y)), G.first_crossing(ub, vb, float(y))
        a_, b_ = sel.iloc[cr["a"]], sel.iloc[cr["b"]]
        xa = pa["u"] if pa else np.nan; xb = pb["u"] if pb else np.nan
        out.append({"row_y": y, "crossing": 1, "gt_x": cr["u"], "gt_left_x": min(xa, xb), "gt_right_x": max(xa, xb),
                    "camera_range_m": float(np.linalg.norm(np.array([cr["X"], cr["Y"], cr["Z"]]) - cam)),
                    "m_per_px": cr["depth"] / G.FX, "target_s_m": cr["s"],
                    "target_junction": int(a_.is_junction or b_.is_junction),
                    "target_markings": int(a_.markings_present and b_.markings_present)})
    return out


def cmd_freeze(a):
    if OUT.exists():
        raise SystemExit(f"{OUT} exists")
    sel = pd.read_csv(REPO / "results_continuation/m1_inventory/lanes/lane_routes_selected.csv")
    sel = sel[sel.tier == "straight10"].sort_values(["town", "yaw_span", "road_id", "lane_id", "x"])
    chosen = [sel[sel.town == t].iloc[0] for t in PILOT_TOWNS]
    OUT.mkdir(parents=True)
    (OUT / "routes").mkdir()
    c = client(a.port)
    routes_meta, gt_rows = [], []
    for i, r in enumerate(chosen):
        rid = f"R{i + 1}_{r.town}"
        w = sync(c, r.town)
        route = route_points(w.get_map(), float(r.x), float(r.y), int(r.road_id), int(r.lane_id))
        route.to_csv(OUT / "routes" / f"{rid}_route.csv", index=False)
        # fixed rows: per target, integer row whose median camera range over the 60 poses is closest
        cand = list(range(380, 530))
        rng = np.array([[g.get("camera_range_m", np.nan) for g in gt_for_pose(route, k, cand)] for k in range(0, N_POSES, 6)])
        med = np.nanmedian(rng, axis=0)
        rows = {t: int(cand[int(np.nanargmin(np.abs(med - t)))]) for t in TARGETS_M}
        for k in range(N_POSES):
            for g in gt_for_pose(route, k, list(rows.values())):
                t = [tt for tt, yy in rows.items() if yy == g["row_y"]][0]
                elig = (g["crossing"] == 1 and 0 <= g.get("gt_x", -1) < 1280 and g.get("target_junction", 1) == 0
                        and g.get("target_markings", 0) == 1 and abs(g.get("camera_range_m", 1e9) - t) <= BAND_HALF_M)
                gt_rows.append({"route": rid, "town": r.town, "pose": k, "target_m": t, **g, "eligible": int(elig)})
        routes_meta.append({"route": rid, "town": r.town, "road_id": int(r.road_id), "lane_id": int(r.lane_id),
                            "start_xy": [float(r.x), float(r.y)], "yaw_span_deg": float(r.yaw_span),
                            "lane_width_m": float(r.lane_width), "rows": rows,
                            "median_range_at_rows": {t: float(med[cand.index(y)]) for t, y in rows.items()},
                            "route_csv_sha256": sha(OUT / "routes" / f"{rid}_route.csv")})
        RN.restore(w)
    gt = pd.DataFrame(gt_rows)
    gt.to_csv(OUT / "gt_eligibility.csv", index=False)
    envs = {e: hashlib.sha256(subprocess.check_output([str(Path.home() / f"miniconda3/envs/{e}/bin/python"), "-m", "pip", "freeze"])).hexdigest()
            for e in ("scdf-carla", "scdf-ufld")}
    T = Path.home() / "Do_with_collected_data/third_party/carla_0.9.16"
    code = {p: sha(REPO / p) for p in ("continuation/m1/lane_pilot.py", "continuation/m1/render.py", "carla/collect_data.py",
                                        "continuation/lane_eval/geometry.py", "continuation/lane_eval/run_ufld_l1.py")}
    fz = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "P1": P1, "criteria": PG,
          "fogs": FOGS, "n_poses": N_POSES, "pose_step_m": STEP, "distance_targets_m": TARGETS_M, "band_half_m": BAND_HALF_M,
          "route_selection_rule": "per town (Town03-06), tier straight10 of lane_routes_selected.csv sorted by (yaw_span, road_id, lane_id, x); first",
          "eligibility": "crossing inside image, target segment non-junction, both markings present at target (map), |range - target| <= 0.5 m",
          "routes": routes_meta, "gt_eligibility_sha256": sha(OUT / "gt_eligibility.csv"),
          "eligible_cells_per_route_target": gt.groupby(["route", "target_m"]).eligible.sum().astype(int).unstack().to_dict("index"),
          "code_sha256": code, "env_pip_freeze_sha256": envs,
          "carla": {"version": (T / "CARLA/VERSION").read_text().strip(),
                    "archives_sha256": {f.name: f.read_text().split()[0] for f in T.glob("*.sha256")}},
          "ufld_checkpoint_sha256": "956616371ee758551c455d28c1c8a9732b39d7fbd85bc70b9869424a5121f967"}
    (OUT / "protocol_frozen.json").write_text(json.dumps(fz, indent=1, default=str))
    print(json.dumps({k: fz[k] for k in ("frozen_utc", "routes", "eligible_cells_per_route_target", "code_sha256")}, indent=1, default=str))


# ------------------------------------------------------------------ rendering
def verify():
    fz = json.loads((OUT / "protocol_frozen.json").read_text())
    for p, h in fz["code_sha256"].items():
        if sha(REPO / p) != h:
            raise SystemExit(f"{p} changed after freezing")
    return fz


def rig(w):
    bl = w.get_blueprint_library()
    veh = None
    for sp in w.get_map().get_spawn_points():
        veh = w.try_spawn_actor(bl.filter("vehicle.tesla.model3")[0], sp)
        if veh is not None:
            break
    veh.set_simulate_physics(False)
    bp = bl.find("sensor.camera.rgb")
    for k, v in (("image_size_x", "1280"), ("image_size_y", "720"), ("fov", "90.0"), ("sensor_tick", "0.0"),
                 ("motion_blur_intensity", "0.0")):
        bp.set_attribute(k, v)
    cam = w.spawn_actor(bp, carla.Transform(carla.Location(x=1.5, y=0.0, z=1.7)), attach_to=veh,
                        attachment_type=carla.AttachmentType.Rigid)
    q = queue.Queue(); cam.listen(q.put)
    return veh, cam, q


def weather(sev):
    wt = COL.make_weather("clear" if sev == 0 else "fog", sev)
    wt.wind_intensity = 0.0
    return wt


def tf_of(fr):
    return carla.Transform(carla.Location(x=fr["ego_x"], y=fr["ego_y"], z=fr["ego_z"]),
                           carla.Rotation(pitch=fr["ego_pitch"], yaw=fr["ego_yaw"], roll=fr["ego_roll"]))


def run_batch(c, town, frames, out, sev):
    from PIL import Image
    out.mkdir(parents=True, exist_ok=False)
    w = sync(c, town)
    w.set_weather(weather(sev))
    veh, cam, q = rig(w)
    rows, t0 = [], time.time()
    try:
        veh.set_transform(tf_of(frames[0][1]))
        for _ in range(P1["warmup_ticks_first_pose"]):
            RN.grab(q, w.tick())
        for name, fr in frames:
            veh.set_transform(tf_of(fr))
            for _ in range(P1["settle_ticks"]):
                RN.grab(q, w.tick())
            img = RN.grab(q, w.tick())
            arr = RN.to_rgb(img)
            Image.fromarray(arr).save(out / f"{name}.png")
            ct = img.transform
            rows.append({"name": name, "frame": img.frame, "cam_x": ct.location.x, "cam_y": ct.location.y, "cam_z": ct.location.z,
                         "cam_pitch": ct.rotation.pitch, "cam_yaw": ct.rotation.yaw, "cam_roll": ct.rotation.roll,
                         "png_sha256": hashlib.sha256((out / f"{name}.png").read_bytes()).hexdigest()})
    finally:
        cam.stop(); cam.destroy(); veh.destroy(); RN.restore(w)
    pd.DataFrame(rows).to_csv(out / "frames_rendered.csv", index=False)
    meta = {"town": town, "severity": sev, "n": len(rows), "seconds": round(time.time() - t0, 1),
            "server_version": c.get_server_version(), "utc": datetime.now(timezone.utc).isoformat()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def cmd_render(a):
    fz = verify()
    rm = [r for r in fz["routes"] if r["route"] == a.route][0]
    route = pd.read_csv(OUT / "routes" / f"{a.route}_route.csv")
    if sha(OUT / "routes" / f"{a.route}_route.csv") != rm["route_csv_sha256"]:
        raise SystemExit("route csv changed")
    frames = [(f"{k:03d}", pose_frame(route.iloc[k])) for k in range(N_POSES)]
    meta = run_batch(client(a.port), rm["town"], frames, OUT / "renders" / a.route / f"fog{a.fog}" / f"session_{a.session}", a.fog)
    print(a.route, a.fog, a.session, meta["seconds"], "s", flush=True)


def cmd_bridge(a):
    verify()
    fr = pd.read_csv(REPO / "data/recordings/stop3_clear_0_drift_0p75_trial_1/frames.csv").set_index("sample_id")
    frames = [(f"{s:04d}", {k: float(fr.loc[s, k]) for k in ("ego_x", "ego_y", "ego_z", "ego_pitch", "ego_yaw", "ego_roll")})
              for s in range(51, 128, 4)]
    meta = run_batch(client(a.port), "Town10HD_Opt", frames, OUT / "bridge" / f"sev{a.sev}" / f"session_{a.session}", a.sev)
    print("bridge", a.sev, a.session, meta["seconds"], "s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "render", "bridge"])
    ap.add_argument("--route"); ap.add_argument("--fog", type=int); ap.add_argument("--sev", type=int)
    ap.add_argument("--session", type=int); ap.add_argument("--port", type=int, default=2000)
    a = ap.parse_args()
    {"freeze": cmd_freeze, "render": cmd_render, "bridge": cmd_bridge}[a.cmd](a)


if __name__ == "__main__":
    main()
