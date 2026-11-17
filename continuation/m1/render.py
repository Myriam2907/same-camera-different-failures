#!/usr/bin/env python3
"""M1 feasibility client (scdf-carla env). Never writes outside results_continuation/m1_feasibility/.

  f0         connect, versions, Town10HD_Opt, sync mode, render speed at a fixed pose
  poses      re-render saved development-route poses exactly as carla/collect_data.py does
             (same weather builder, vehicle, camera attributes, settle + capture tick), and record the
             camera transform, target-sign GT box and sign_in_view per frame
  inventory  STOP signs and eligible approach encounters + sign-free route candidates per base town
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import queue
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import carla  # installed client (repo carla/ has no __init__, so it cannot shadow this)

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results_continuation" / "m1_feasibility"
spec = importlib.util.spec_from_file_location("scdf_collect", REPO / "carla" / "collect_data.py")
COL = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(REPO))
spec.loader.exec_module(COL)


def client():
    c = carla.Client("127.0.0.1", 2000)
    c.set_timeout(120.0)
    return c


def sync_world(c, town):
    w = c.get_world()
    if not w.get_map().name.endswith(town):
        w = c.load_world(town)
    s = w.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = True, COL.FIXED_DELTA
    w.apply_settings(s)
    w.tick()
    return w


def restore(w):
    s = w.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = False, None
    w.apply_settings(s)


def spawn_rig(w, seg=False):
    bl = w.get_blueprint_library()
    vbp = bl.filter("vehicle.tesla.model3")[0]
    veh = None
    for sp in w.get_map().get_spawn_points():
        veh = w.try_spawn_actor(vbp, sp)
        if veh is not None:
            break
    veh.set_simulate_physics(False)
    cams, qs = [], []
    kinds = ["sensor.camera.rgb"] + (["sensor.camera.semantic_segmentation"] if seg else [])
    for kind in kinds:
        bp = bl.find(kind)
        for k, v in (("image_size_x", str(COL.IMAGE_W)), ("image_size_y", str(COL.IMAGE_H)), ("fov", str(COL.FOV)),
                     ("sensor_tick", "0.0")):
            bp.set_attribute(k, v)
        if bp.has_attribute("motion_blur_intensity"):
            bp.set_attribute("motion_blur_intensity", "0.0")
        cam = w.spawn_actor(bp, carla.Transform(carla.Location(x=1.5, y=0.0, z=1.7), carla.Rotation()),
                            attach_to=veh, attachment_type=carla.AttachmentType.Rigid)
        q = queue.Queue()
        cam.listen(q.put)
        cams.append(cam); qs.append(q)
    return veh, cams, qs


def grab(q, frame):
    while True:
        img = q.get(timeout=60)
        if img.frame == frame:
            return img


def capture(w, veh, qs, tf):
    veh.set_transform(tf)
    f = w.tick()
    for q in qs:
        grab(q, f)              # settle tick, discarded (as in collect_data.py)
    f = w.tick()
    return [grab(q, f) for q in qs]


def to_rgb(img):
    a = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)
    return a[:, :, :3][:, :, ::-1].copy()   # BGRA -> RGB


def pose_tf(r):
    return carla.Transform(carla.Location(x=float(r.ego_x), y=float(r.ego_y), z=float(r.ego_z)),
                           carla.Rotation(pitch=float(r.ego_pitch), yaw=float(r.ego_yaw), roll=float(r.ego_roll)))


# ------------------------------------------------------------------ f0
def cmd_f0(a):
    out = OUT / "f0"
    out.mkdir(parents=True, exist_ok=False)
    c = client()
    info = {"client_version": c.get_client_version(), "server_version": c.get_server_version(),
            "available_maps": sorted(c.get_available_maps()), "carla_module": carla.__file__}
    t0 = time.time()
    w = sync_world(c, "Town10HD_Opt")
    info["map_load_s"] = round(time.time() - t0, 2)
    info["map"] = w.get_map().name
    fr = pd.read_csv(REPO / "data/recordings/stop3_clear_0_drift_0p75_trial_1/frames.csv").set_index("sample_id")
    veh, cams, qs = spawn_rig(w, seg=True)
    try:
        w.set_weather(COL.make_weather("clear", 0))
        for _ in range(5):
            capture(w, veh, qs, pose_tf(fr.loc[100]))
        t0 = time.time()
        n = 60
        for i in range(n):
            imgs = capture(w, veh, qs, pose_tf(fr.loc[51 + i]))
        dt = time.time() - t0
        info.update({"poses_timed": n, "seconds": round(dt, 2), "poses_per_s_rgb+seg": round(n / dt, 2),
                     "ticks_per_s": round(2 * n / dt, 2)})
        from PIL import Image
        Image.fromarray(to_rgb(imgs[0])).save(out / "f0_sample_rgb.png")
        seg = np.frombuffer(imgs[1].raw_data, dtype=np.uint8).reshape(720, 1280, 4)[:, :, 2]
        info["seg_tags_present"] = sorted(int(t) for t in np.unique(seg))
        info["rgb_mean"] = float(to_rgb(imgs[0]).mean())
    finally:
        for cam in cams:
            cam.stop(); cam.destroy()
        veh.destroy()
        restore(w)
    (out / "f0_client.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "available_maps"}, indent=1))
    print("maps:", info["available_maps"])


# ------------------------------------------------------------------ poses
def cmd_poses(a):
    out = OUT / a.out
    out.mkdir(parents=True, exist_ok=False)
    from PIL import Image
    c = client()
    w = sync_world(c, "Town10HD_Opt")
    rec = a.recording
    fr = pd.read_csv(REPO / f"data/recordings/{rec}/frames.csv").set_index("sample_id")
    sids = [int(s) for s in a.sids.split(",")]
    stop = COL.find_target_stop(w)
    bb = COL.find_visible_sign_bbox(w, stop)
    K = COL.build_camera_matrix(COL.IMAGE_W, COL.IMAGE_H, COL.FOV)
    veh, cams, qs = spawn_rig(w)
    rows = []
    try:
        w.set_weather(COL.make_weather(a.weather, a.severity))
        w.tick()
        t0 = time.time()
        for sid in sids:
            r = fr.loc[sid]
            img = capture(w, veh, qs, pose_tf(r))[0]
            Image.fromarray(to_rgb(img)).save(out / f"{sid:04d}.png")
            ct = img.transform
            box = COL.project_sign_bbox_to_image(bb, img, K)
            vt = veh.get_transform()
            rows.append({"sample_id": sid, "frame": img.frame,
                         "veh_x": vt.location.x, "veh_y": vt.location.y, "veh_z": vt.location.z,
                         "veh_yaw": vt.rotation.yaw, "veh_pitch": vt.rotation.pitch, "veh_roll": vt.rotation.roll,
                         "cam_x": ct.location.x, "cam_y": ct.location.y, "cam_z": ct.location.z,
                         "cam_yaw": ct.rotation.yaw, "cam_pitch": ct.rotation.pitch, "cam_roll": ct.rotation.roll,
                         **({"box_x1": box[0], "box_y1": box[1], "box_x2": box[2], "box_y2": box[3]} if box else {})})
        dt = time.time() - t0
    finally:
        for cam in cams:
            cam.stop(); cam.destroy()
        veh.destroy()
        restore(w)
    pd.DataFrame(rows).to_csv(out / "frames_rendered.csv", index=False)
    meta = {"recording": rec, "weather": a.weather, "severity": a.severity, "sids": sids, "seconds": round(dt, 2),
            "server_version": c.get_server_version(), "stop_actor_id": stop.id,
            "sign_bbox": [bb.location.x, bb.location.y, bb.location.z, bb.extent.x, bb.extent.y, bb.extent.z]}
    (out / "render_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


# ------------------------------------------------------------------ inventory
def walk_back(m, wp, length, step=0.5):
    pts = [wp]
    cur = wp
    for _ in range(int(length / step)):
        prev = cur.previous(step)
        if not prev:
            break
        prev = [p for p in prev if p.road_id == cur.road_id and p.lane_id == cur.lane_id] or prev
        if len(prev) > 1 and not cur.is_junction:
            prev = sorted(prev, key=lambda p: abs((p.transform.rotation.yaw - cur.transform.rotation.yaw + 180) % 360 - 180))
        cur = prev[0]
        pts.append(cur)
    return pts[::-1]   # far -> near


def yaw_span(pts):
    y = np.unwrap(np.radians([p.transform.rotation.yaw for p in pts]))
    return float(np.degrees(y.max() - y.min()))


def marked(wp):
    t = lambda mk: mk is not None and "NONE" not in str(mk.type).upper()
    return t(wp.left_lane_marking) and t(wp.right_lane_marking)


def in_view(cam_tf, loc, K, max_d=80.0):
    w2c = np.array(cam_tf.get_inverse_matrix())
    p = w2c @ np.array([loc.x, loc.y, loc.z, 1.0])
    depth = p[0]
    if depth <= 0.5 or depth > max_d:
        return False, None
    u = K[0, 0] * p[1] / depth + K[0, 2]
    v = K[1, 1] * (-p[2]) / depth + K[1, 2]
    return (0 <= u < COL.IMAGE_W and 0 <= v < COL.IMAGE_H), (u, v, depth)


def cam_tf_at(wp):
    t = wp.transform
    veh = carla.Transform(carla.Location(t.location.x, t.location.y, t.location.z + 0.25), carla.Rotation(yaw=t.rotation.yaw))
    loc = veh.transform(carla.Location(x=1.5, y=0.0, z=1.7))
    return carla.Transform(loc, carla.Rotation(yaw=t.rotation.yaw))


def cmd_inventory(a):
    out = OUT / "f3"
    out.mkdir(parents=True, exist_ok=False)
    c = client()
    K = COL.build_camera_matrix(COL.IMAGE_W, COL.IMAGE_H, COL.FOV)
    towns = [t.split("/")[-1] for t in sorted(c.get_available_maps())]
    towns = [t for t in towns if t in a.towns.split(",")]
    sign_rows, free_rows = [], []
    for town in towns:
        t0 = time.time()
        w = sync_world(c, town)
        m = w.get_map()
        stops = [x for x in w.get_actors() if "traffic.stop" in x.type_id]
        bbs = w.get_level_bbs(carla.CityObjectLabel.TrafficSigns)
        stop_locs = [s.get_location() for s in stops]
        for s in stops:
            trig = COL.get_stop_trigger_world_location(s)
            wp = m.get_waypoint(trig, project_to_road=True, lane_type=carla.LaneType.Driving)
            bb = min(bbs, key=lambda b: b.location.distance(s.get_location())) if bbs else None
            bbd = bb.location.distance(s.get_location()) if bb else np.inf
            row = {"town": town, "stop_id": s.id, "x": round(s.get_location().x, 2), "y": round(s.get_location().y, 2),
                   "visual_bbox_dist_m": round(bbd, 2), "waypoint": wp is not None}
            if wp is not None:
                pts = walk_back(m, wp, 90.0)
                d = np.r_[0, np.cumsum([pts[i].transform.location.distance(pts[i + 1].transform.location) for i in range(len(pts) - 1)])]
                approach = d[-1] - d
                near60 = [p for p, dd in zip(pts, approach) if dd <= 60]
                near40 = [p for p, dd in zip(pts, approach) if dd <= 40]
                vis = {}
                for dist in (45, 25, 12):
                    k = int(np.argmin(np.abs(approach - dist)))
                    ok, _ = in_view(cam_tf_at(pts[k]), bb.location, K) if bb is not None and bbd <= 15 else (False, None)
                    vis[dist] = ok
                others = 0
                k45 = int(np.argmin(np.abs(approach - 45)))
                for o in stops:
                    if o.id == s.id:
                        continue
                    ob = min(bbs, key=lambda b: b.location.distance(o.get_location()))
                    ok, uvd = in_view(cam_tf_at(pts[k45]), ob.location, K, 70.0)
                    others += int(ok)
                row.update({"approach_len_m": round(float(d[-1]), 1), "junction_in_last_60m": any(p.is_junction for p in near60[:-2]),
                            "junction_in_last_40m": any(p.is_junction for p in near40[:-2]),
                            "yaw_span_last_60m": round(yaw_span(near60), 1), "yaw_span_last_40m": round(yaw_span(near40), 1),
                            "marked_frac_last_60m": round(float(np.mean([marked(p) for p in near60])), 2),
                            "lane_width_m": round(wp.lane_width, 2), "road_id": wp.road_id, "lane_id": wp.lane_id,
                            "visible_45m": vis[45], "visible_25m": vis[25], "visible_12m": vis[12],
                            "other_stop_signs_in_view_at_45m": others})
            sign_rows.append(row)
        # sign-free route candidates: straight, non-junction, marked >= 90 m with no STOP sign in view along it
        cands = 0
        for wp0 in m.generate_waypoints(30.0):
            if wp0.is_junction or wp0.lane_type != carla.LaneType.Driving:
                continue
            nxt, cur = [wp0], wp0
            for _ in range(180):
                n = cur.next(0.5)
                if not n:
                    break
                cur = n[0]
                if cur.is_junction:
                    break
                nxt.append(cur)
            if len(nxt) < 181 or yaw_span(nxt) > 10 or np.mean([marked(p) for p in nxt]) < 0.9:
                continue
            seen = any(in_view(cam_tf_at(p), sl, K, 80.0)[0] for p in nxt[::10] for sl in stop_locs)
            if not seen:
                cands += 1
                free_rows.append({"town": town, "road_id": wp0.road_id, "lane_id": wp0.lane_id,
                                  "x": round(wp0.transform.location.x, 1), "y": round(wp0.transform.location.y, 1)})
        print(f"{town}: {len(stops)} STOP actors, {len(bbs)} sign boxes, {cands} sign-free candidates, {time.time()-t0:.0f}s", flush=True)
        restore(w)
    s = pd.DataFrame(sign_rows)
    s.to_csv(out / "stop_signs_inventory.csv", index=False)
    pd.DataFrame(free_rows).to_csv(out / "signfree_candidates.csv", index=False)


def cmd_signdiag(a):
    """Why do STOP actors lack a matched visual sign? Match by trigger AND actor origin; render views."""
    out = OUT / "f3" / "sign_diagnostics"
    out.mkdir(parents=True, exist_ok=False)
    from PIL import Image
    c = client()
    rows = []
    for town in a.towns.split(","):
        w = sync_world(c, town)
        m = w.get_map()
        stops = [x for x in w.get_actors() if "traffic.stop" in x.type_id]
        bbs = w.get_level_bbs(carla.CityObjectLabel.TrafficSigns)
        veh, cams, qs = spawn_rig(w, seg=True)
        w.set_weather(COL.make_weather("clear", 0))
        try:
            for s in stops:
                trig = COL.get_stop_trigger_world_location(s)
                ext = s.trigger_volume.extent
                d_actor = [b.location.distance(s.get_location()) for b in bbs]
                d_trig = [b.location.distance(trig) for b in bbs]
                ia, it = int(np.argmin(d_actor)), int(np.argmin(d_trig))
                wp = m.get_waypoint(trig, project_to_road=True, lane_type=carla.LaneType.Driving)
                n_sign_px = np.nan
                if wp is not None:
                    back = wp.previous(15.0)
                    if back:
                        t = back[0].transform
                        tf = carla.Transform(carla.Location(t.location.x, t.location.y, t.location.z + 0.25), carla.Rotation(yaw=t.rotation.yaw))
                        rgb, seg = capture(w, veh, qs, tf)
                        tags = np.frombuffer(seg.raw_data, dtype=np.uint8).reshape(720, 1280, 4)[:, :, 2]
                        n_sign_px = int((tags == 8).sum())
                        if len([r for r in rows if r["town"] == town]) < 4:
                            Image.fromarray(to_rgb(rgb)).save(out / f"{town}_stop{s.id}_15m.png")
                rows.append({"town": town, "stop_id": s.id, "trigger_extent_xy": [round(ext.x, 2), round(ext.y, 2)],
                             "actor_to_trigger_m": round(s.get_location().distance(trig), 2),
                             "nearest_signbox_to_actor_m": round(d_actor[ia], 2), "nearest_signbox_to_trigger_m": round(d_trig[it], 2),
                             "nearest_box_extent": [round(bbs[it].extent.x, 2), round(bbs[it].extent.y, 2), round(bbs[it].extent.z, 2)],
                             "traffic_sign_pixels_at_15m": n_sign_px})
        finally:
            for cam in cams:
                cam.stop(); cam.destroy()
            veh.destroy()
            restore(w)
        print(town, "done", flush=True)
    pd.DataFrame(rows).to_csv(out / "sign_match_diagnostics.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["f0", "poses", "inventory", "signdiag"])
    ap.add_argument("--recording"); ap.add_argument("--weather", default="clear"); ap.add_argument("--severity", type=int, default=0)
    ap.add_argument("--sids"); ap.add_argument("--out")
    ap.add_argument("--towns", default="Town01,Town02,Town03,Town04,Town05,Town10HD_Opt")
    a = ap.parse_args()
    {"f0": cmd_f0, "poses": cmd_poses, "inventory": cmd_inventory, "signdiag": cmd_signdiag}[a.cmd](a)


if __name__ == "__main__":
    main()
