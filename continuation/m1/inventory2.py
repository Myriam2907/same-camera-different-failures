#!/usr/bin/env python3
"""M1 inventory 2 (scdf-carla env): independent lane routes and physical STOP signs per town.
Writes results_continuation/m1_inventory/{lanes,stops}/ (refuses to overwrite).

lanes: candidate = continuous non-junction driving-lane stretch of POSE_M + LOOK_M metres, both markings present on
       >= 95 % of points, lane width 2.8-4.0 m; tiers by heading span (<= 10 deg primary, <= 20 deg secondary).
       Independence: greedy selection; every selected route excludes all candidates with any point within
       EXCL_M of it (covers adjacent / opposite lanes). The development route area (Town10HD) is excluded.
stops: physical STOP sign = visual TrafficSigns box within 10 m of the STOP trigger AND > 200 TrafficSign pixels
       (semantic tag 8) rendered from 15 m before the trigger; independence = distinct junction id reached from the
       trigger waypoint (signs at one intersection count once).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import carla

from continuation.m1 import render as RN

COL = RN.COL
OUT = RN.REPO / "results_continuation" / "m1_inventory"
POSE_M, LOOK_M, STEP = 50.0, 45.0, 0.5
EXCL_M = 60.0
DEV_XY = (26.10, 75.15)   # stop3 sign (Town10HD)


def marked(wp):
    t = lambda mk: mk is not None and "NONE" not in str(mk.type).upper()
    return t(wp.left_lane_marking) and t(wp.right_lane_marking)


def yaw_span(pts):
    y = np.unwrap(np.radians([p.transform.rotation.yaw for p in pts]))
    return float(np.degrees(y.max() - y.min()))


def cmd_lanes(a):
    out = OUT / "lanes"
    out.mkdir(parents=True, exist_ok=False)
    c = RN.client()
    n_need = int((POSE_M + LOOK_M) / STEP)
    rows, sel_rows = [], []
    for town in a.towns.split(","):
        w = RN.sync_world(c, town)
        m = w.get_map()
        cands = []
        for wp0 in m.generate_waypoints(5.0):
            if wp0.is_junction or wp0.lane_type != carla.LaneType.Driving:
                continue
            pts, cur, ok = [wp0], wp0, True
            for _ in range(n_need):
                n = cur.next(STEP)
                if not n:
                    ok = False; break
                cur = n[0]
                if cur.is_junction:
                    ok = False; break
                pts.append(cur)
            if not ok:
                continue
            mk = float(np.mean([marked(p) for p in pts]))
            lw = wp0.lane_width
            ys = yaw_span(pts)
            xy = np.array([[p.transform.location.x, p.transform.location.y] for p in pts])
            if town.startswith("Town10HD") and np.hypot(*(xy - DEV_XY).T).min() < 120:
                continue
            if mk < 0.95 or not (2.8 <= lw <= 4.0) or ys > 20:
                continue
            types = sorted({str(p.right_lane_marking.type).split(".")[-1] for p in pts} | {str(p.left_lane_marking.type).split(".")[-1] for p in pts})
            cands.append({"town": town, "road_id": wp0.road_id, "lane_id": wp0.lane_id, "x": xy[0, 0], "y": xy[0, 1],
                          "yaw_span": ys, "lane_width": lw, "marked_frac": mk, "marking_types": "/".join(types), "xy": xy})
        for tier, lim in (("straight10", 10.0), ("curve20", 20.0)):
            pool = sorted([c_ for c_ in cands if c_["yaw_span"] <= lim], key=lambda d: (d["yaw_span"], d["road_id"], d["lane_id"], d["x"]))
            chosen = []
            for cnd in pool:
                if all(np.min(np.hypot(*(cnd["xy"][:, None, :] - ch["xy"][None, ::10, :]).transpose(2, 0, 1))) > EXCL_M for ch in chosen):
                    chosen.append(cnd)
            for ch in chosen:
                sel_rows.append({k: v for k, v in ch.items() if k != "xy"} | {"tier": tier})
            rows.append({"town": town, "tier": tier, "candidates": len(pool), "independent_routes": len(chosen),
                         "distinct_roads": len({ch["road_id"] for ch in chosen})})
        print(town, [r for r in rows if r["town"] == town], flush=True)
        RN.restore(w)
    pd.DataFrame(rows).to_csv(out / "lane_route_counts.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(out / "lane_routes_selected.csv", index=False)


def hero_rig(w):
    """RN.spawn_rig with the ego tagged role_name=hero (large-map tile streaming follows the hero)."""
    import queue
    bl = w.get_blueprint_library()
    vbp = bl.filter("vehicle.tesla.model3")[0]
    vbp.set_attribute("role_name", "hero")
    veh = None
    for sp in w.get_map().get_spawn_points():
        veh = w.try_spawn_actor(vbp, sp)
        if veh is not None:
            break
    veh.set_simulate_physics(False)
    cams, qs = [], []
    for kind in ("sensor.camera.rgb", "sensor.camera.semantic_segmentation"):
        bp = bl.find(kind)
        for k, v in (("image_size_x", "1280"), ("image_size_y", "720"), ("fov", "90.0"), ("sensor_tick", "0.0")):
            bp.set_attribute(k, v)
        cam = w.spawn_actor(bp, carla.Transform(carla.Location(x=1.5, z=1.7)), attach_to=veh,
                            attachment_type=carla.AttachmentType.Rigid)
        q = queue.Queue(); cam.listen(q.put); cams.append(cam); qs.append(q)
    return veh, cams, qs


def junction_of(m, wp, max_m=30.0):
    cur = wp
    for _ in range(int(max_m / 0.5)):
        if cur.is_junction:
            return cur.get_junction().id
        n = cur.next(0.5)
        if not n:
            return None
        cur = n[0]
    return None


def cmd_stops(a):
    out = OUT / "stops"
    out.mkdir(parents=True, exist_ok=False)
    from PIL import Image
    c = RN.client()
    rows = []
    for town in a.towns.split(","):
        w = RN.sync_world(c, town)
        m = w.get_map()
        stops = [x for x in w.get_actors() if "traffic.stop" in x.type_id]
        bbs = w.get_level_bbs(carla.CityObjectLabel.TrafficSigns)
        veh, cams, qs = hero_rig(w)
        w.set_weather(COL.make_weather("clear", 0))
        try:
            for s in stops:
                trig = COL.get_stop_trigger_world_location(s)
                d_trig = min((b.location.distance(trig) for b in bbs), default=np.inf)
                wp = m.get_waypoint(trig, project_to_road=True, lane_type=carla.LaneType.Driving)
                px, jid, sl = np.nan, None, None
                if wp is not None:
                    jid = junction_of(m, wp)
                    back = wp.previous(15.0)
                    if back:
                        t = back[0].transform
                        tf = carla.Transform(carla.Location(t.location.x, t.location.y, t.location.z + 0.25), carla.Rotation(yaw=t.rotation.yaw))
                        veh.set_transform(tf)
                        for _ in range(30):                     # let tiles stream and exposure settle
                            fr_ = w.tick()
                            for q_ in qs:
                                RN.grab(q_, fr_)
                        rgb, seg = RN.capture(w, veh, qs, tf)
                        tags = np.frombuffer(seg.raw_data, dtype=np.uint8).reshape(720, 1280, 4)[:, :, 2]
                        px = int((tags == 8).sum())
                        if d_trig <= 10 and px > 200:
                            Image.fromarray(RN.to_rgb(rgb)).save(out / f"{town}_stop{s.id}_15m.png")
                rows.append({"town": town, "stop_id": s.id, "x": round(trig.x, 2), "y": round(trig.y, 2),
                             "nearest_signbox_to_trigger_m": round(d_trig, 2), "sign_pixels_15m": px, "junction_id": jid,
                             "physical": bool(d_trig <= 10 and px > 200)})
        finally:
            for cam in cams:
                cam.stop(); cam.destroy()
            veh.destroy()
            RN.restore(w)
        t = [r for r in rows if r["town"] == town]
        ph = [r for r in t if r["physical"]]
        print(town, "STOP actors", len(t), "physical", len(ph), "independent junctions", len({r["junction_id"] for r in ph}), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(out / "stop_inventory_all_towns.csv", index=False)
    ph = d[d.physical]
    summ = ph.groupby("town").agg(physical_signs=("stop_id", "size"), independent_junctions=("junction_id", "nunique")).reset_index()
    summ.to_csv(out / "physical_stop_summary.csv", index=False)
    print(summ.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lanes", "stops"])
    ap.add_argument("--towns", required=True)
    a = ap.parse_args()
    {"lanes": cmd_lanes, "stops": cmd_stops}[a.cmd](a)


if __name__ == "__main__":
    main()
