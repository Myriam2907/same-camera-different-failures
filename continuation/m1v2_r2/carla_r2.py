"""r2 CARLA stages (env scdf-carla). Each call starts its own CARLA server on --port/--gpu and stops it.
  stop_gt : online identity survey + STOP GT for the r2 plan (frozen_r2/diag_plan.json). P3 reuses the r1 frozen D2
            routes/poses (identity survey only); ALT and LM get new GT by the r1 D2 procedure (walk back 70 m from the
            STOP trigger waypoint, ego sign box = nearest TrafficSigns level box to the actor, poses 8-60 m, 20 evenly
            spaced eligible poses). Actor identity is by TRIGGER location (fixes the r1 actor-vs-trigger metric).
            Output frozen_r2/stop/ (refuses to overwrite).
  render  : session A or B. STOP: RGB batches at each unit's fogs; fog-0 batches also save the semantic tag map of the same
            tick (seg in both sessions). LANE G1 screen: 20 poses x fog 0/60 per evaluation/reserve/calibration route
            (pixel only). Order P3, ALT, LM, lane. Resumable: .partial -> rename -> DONE.
Rig: frozen P1 render rig (LP.rig settings, settle 60) with role_name=hero so large-map tiles stream around the camera.
"""
import argparse
import queue
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_common as C  # noqa: E402
import carla  # noqa: E402
import carla_stage as CS  # noqa: E402  (frozen pilot helpers: corners, box2d)
from continuation.lane_eval import geometry as G  # noqa: E402
from continuation.m1 import lane_pilot as LP  # noqa: E402
from continuation.m1 import render as RN  # noqa: E402
from continuation.m1lane import pipeline as PL  # noqa: E402

COL = RN.COL
SG = C.FROZEN2 / "stop"
LARGE = {"Town12", "Town13", "Town15"}
STREAM_TICKS = 300


class _P:
    state = C.STATE2
    stale = C.OUT2 / "stale"


def client(port):
    c = carla.Client("127.0.0.1", port)
    c.set_timeout(1200.0)
    return c


def sync(c, town):
    w = c.get_world()
    if not w.get_map().name.endswith(town):
        w = c.load_world(town)
    s = w.get_settings(); s.synchronous_mode, s.fixed_delta_seconds = True, 0.05
    w.apply_settings(s); w.tick()
    return w


def hero_rig(w, seg=True):
    bl = w.get_blueprint_library()
    vb = bl.filter("vehicle.tesla.model3")[0]
    vb.set_attribute("role_name", "hero")
    veh = None
    for sp in w.get_map().get_spawn_points():
        veh = w.try_spawn_actor(vb, sp)
        if veh is not None:
            break
    veh.set_simulate_physics(False)
    cams, qs = [], []
    for kind in ["sensor.camera.rgb"] + (["sensor.camera.semantic_segmentation"] if seg else []):
        bp = bl.find(kind)
        for k, v in (("image_size_x", "1280"), ("image_size_y", "720"), ("fov", "90.0"), ("sensor_tick", "0.0")):
            bp.set_attribute(k, v)
        if kind.endswith("rgb"):
            bp.set_attribute("motion_blur_intensity", "0.0")
        cam = w.spawn_actor(bp, carla.Transform(carla.Location(x=1.5, y=0.0, z=1.7)), attach_to=veh, attachment_type=carla.AttachmentType.Rigid)
        q = queue.Queue(); cam.listen(q.put)
        cams.append(cam); qs.append(q)
    return veh, cams, qs


def teardown(w, veh, cams):
    for cam in cams:
        cam.stop(); cam.destroy()
    veh.destroy()
    RN.restore(w)


def stream_at(w, veh, qs, xyz, yaw, ticks):
    veh.set_transform(carla.Transform(carla.Location(x=xyz[0], y=xyz[1], z=xyz[2] + 0.25), carla.Rotation(yaw=yaw)))
    for _ in range(ticks):
        f = w.tick()
        for q in qs:
            RN.grab(q, f)


# ------------------------------------------------------------------ STOP GT
def gt_rows(w, m, u, s, route, bbs, ego):
    """r1 D2 GT procedure for a fixed route (kept identical)."""
    ec = CS.corners(ego)
    others = [b for b in bbs if b is not ego and b.location.distance(ego.location) < 80.0]
    keep, urows, orows = [], [], []
    for k, r in route.iterrows():
        w2c, cam = G.world_to_camera(LP.pose_frame(r))
        dist = float(np.linalg.norm(np.array([ego.location.x, ego.location.y, ego.location.z]) - cam))
        if not (C.STOP_RANGE_M[0] <= dist <= C.STOP_RANGE_M[1]):
            continue
        keep.append(k)
        b = CS.box2d(ec, w2c)
        rec = {"unit": u["unit"], "pose": len(keep) - 1, "route_idx": int(k), "distance_m": dist, "ego_projectable": int(b is not None)}
        if b is not None:
            x1, y1, x2, y2, dep = b
            inside = x2 > 0 and y2 > 0 and x1 < 1279 and y1 < 719
            rec.update({"gt_x1": max(x1, 0), "gt_y1": max(y1, 0), "gt_x2": min(x2, 1279), "gt_y2": min(y2, 719),
                        "touches_border": int(x1 <= 0 or y1 <= 0 or x2 >= 1279 or y2 >= 719), "in_view": int(inside)})
        rec["eligible"] = int(b is not None and rec.get("in_view", 0) == 1 and rec.get("touches_border", 1) == 0)
        urows.append(rec)
        for j, ob in enumerate(others):
            bo = CS.box2d(CS.corners(ob), w2c)
            if bo is None:
                continue
            x1, y1, x2, y2, dep = bo
            if x2 <= 0 or y2 <= 0 or x1 >= 1279 or y1 >= 719 or dep > 80:
                continue
            orows.append({"unit": u["unit"], "pose": len(keep) - 1, "sign_j": j, "x1": max(x1, 0), "y1": max(y1, 0),
                          "x2": min(x2, 1279), "y2": min(y2, 719), "depth_m": dep, "dist_to_ego_sign_m": ob.location.distance(ego.location)})
    el = [r_["pose"] for r_ in urows if r_["eligible"] == 1]
    sub = sorted(set(int(el[int(round(i))]) for i in np.linspace(0, len(el) - 1, C.D3_POSES))) if el else []
    for r_ in urows:
        r_["selected"] = int(r_["pose"] in sub)
    return keep, urows, orows, len(el), len(sub)


def box_yaw_offset(ego, route):
    """Angle between the sign box's thin (face-normal) axis and the approach heading at the stop line, deg (0 = facing along road)."""
    e = ego.extent
    yaw = ego.rotation.yaw + (0.0 if e.x <= e.y else 90.0)           # thin axis direction
    hd = float(route.iloc[0].yaw)
    d = abs(((yaw - hd) + 180.0) % 360.0 - 180.0)
    return float(min(d, 180.0 - d))


def cmd_stop_gt(a):
    plan = C.read_json(C.FROZEN2 / "diag_plan.json")
    if (SG / "stop_gt.csv").exists():
        C.log("r2 stop_gt already frozen"); return
    part = SG.with_name("stop.partial")
    if part.exists():
        part.rename(part.with_name(f"stop.partial.stale{int(time.time())}"))
    (part / "routes").mkdir(parents=True)
    units = plan["groups"]["P3"] + plan["groups"]["ALT"] + plan["groups"]["LM"]
    units = sorted(units, key=lambda u: (u["town"], u["unit"]))
    PL.server_start(_P, a.port, a.gpu, C.LOGS2 / f"carla_stop_gt_{a.port}.log")
    try:
        c = client(a.port)
        all_gt, all_other, meta, survey = [], [], [], []
        cur_town, w = None, None
        for u in units:
            try:
                t0 = time.time()
                w = sync(c, u["town"]); cur_town = u["town"]          # re-enter synchronous mode (teardown restores async)
                w.set_weather(LP.weather(0))
                m = w.get_map()
                veh, cams, qs = hero_rig(w, seg=False)
                try:
                    if u["group"] == "LM":
                        stream_at(w, veh, qs, u["approach_end_xyz"], u["approach_end_yaw"], STREAM_TICKS)
                    else:
                        x, y = u["stop_xy"]
                        wp0 = m.get_waypoint(carla.Location(x=x, y=y), project_to_road=True, lane_type=carla.LaneType.Driving)
                        stream_at(w, veh, qs, [wp0.transform.location.x, wp0.transform.location.y, wp0.transform.location.z],
                                  wp0.transform.rotation.yaw, 30)
                    stops = [s for s in w.get_actors() if "traffic.stop" in s.type_id]
                    trig = {s.id: COL.get_stop_trigger_world_location(s) for s in stops}
                    rec = {"unit": u["unit"], "group": u["group"], "town": u["town"], "junction_id": u["junction_id"], "stop_actors_in_world": len(stops)}
                    if u["group"] == "LM":
                        ax, ay = u["approach_end_xyz"][:2]
                        near = sorted(stops, key=lambda s: np.hypot(trig[s.id].x - ax, trig[s.id].y - ay))
                        s = near[0] if near else None
                        rec["trigger_to_approach_end_m"] = float(np.hypot(trig[s.id].x - ax, trig[s.id].y - ay)) if s else None
                    else:
                        x, y = u["stop_xy"]
                        s = min(stops, key=lambda s_: np.hypot(trig[s_.id].x - x, trig[s_.id].y - y))
                        rec["trigger_to_inventory_trigger_m"] = float(np.hypot(trig[s.id].x - x, trig[s.id].y - y))
                        rec["actor_to_inventory_trigger_m_r1_metric"] = float(np.hypot(s.get_location().x - x, s.get_location().y - y))
                        r1s = min(stops, key=lambda s_: np.hypot(s_.get_location().x - x, s_.get_location().y - y))
                        rec["r1_nearest_actor_is_same_actor"] = bool(r1s.id == s.id)
                        # every STOP actor of this junction (identity table)
                        for s_ in stops:
                            if np.hypot(trig[s_.id].x - x, trig[s_.id].y - y) < 60:
                                survey.append({"unit": u["unit"], "actor": s_.id, "actor_x": s_.get_location().x, "actor_y": s_.get_location().y,
                                               "trigger_x": trig[s_.id].x, "trigger_y": trig[s_.id].y,
                                               "trigger_to_unit_trigger_m": float(np.hypot(trig[s_.id].x - x, trig[s_.id].y - y)),
                                               "actor_to_trigger_m": float(np.hypot(s_.get_location().x - trig[s_.id].x, s_.get_location().y - trig[s_.id].y)),
                                               "matched": bool(s_.id == s.id)})
                    if s is None:
                        rec["error"] = "no STOP actor"; meta.append(rec); continue
                    tw = m.get_waypoint(trig[s.id], project_to_road=True, lane_type=carla.LaneType.Driving)
                    rec.update({"actor": s.id, "actor_to_trigger_m": float(np.hypot(s.get_location().x - trig[s.id].x, s.get_location().y - trig[s.id].y)),
                                "trigger_wp": [tw.road_id, tw.lane_id, bool(tw.is_junction)]})
                    # lane check: last pre-junction lane behind the trigger
                    lw = tw
                    for _ in range(40):
                        if not lw.is_junction:
                            break
                        pv = lw.previous(0.5)
                        if not pv:
                            break
                        lw = pv[0]
                    rec["trigger_lane_pre_junction"] = [lw.road_id, lw.lane_id]
                    if u["group"] == "LM":
                        rec["SG4b_lane"] = bool(lw.road_id == u["approach_road"] and lw.lane_id == u["approach_lane"])
                    bbs = w.get_level_bbs(carla.CityObjectLabel.TrafficSigns)
                    ego = min(bbs, key=lambda b: b.location.distance(s.get_location()))
                    rec["ego_bbox_to_actor_m"] = float(ego.location.distance(s.get_location()))
                    rec["ego_bbox_to_trigger_m"] = float(ego.location.distance(trig[s.id]))
                    rec["ego_bbox_extent"] = [ego.extent.x, ego.extent.y, ego.extent.z]
                    if u["group"] == "P3":
                        route = pd.read_csv(C.R1 / "frozen_r1/d2/routes" / f"{u['unit']}_route.csv")
                        # P3 lane check: the r1 route starts at the r1 trigger waypoint
                        r0 = m.get_waypoint(carla.Location(x=float(route.iloc[0].x), y=float(route.iloc[0].y), z=float(route.iloc[0].z)),
                                            project_to_road=True, lane_type=carla.LaneType.Driving)
                        rec["route_start_wp"] = [r0.road_id, r0.lane_id]
                        rec["SG4b_lane"] = bool(r0.road_id == tw.road_id and r0.lane_id == tw.lane_id)
                        rec["box_face_offset_deg"] = box_yaw_offset(ego, route)
                        g1 = pd.read_csv(C.R1 / "frozen_r1/d2/stop_gt.csv")
                        g1 = g1[g1.unit == u["unit"]]
                        # GT reproduction: recompute the r1 GT boxes for the same route with the (re)matched actor/box
                        _, urows, _, nel, nsel = gt_rows(w, m, u, s, route, bbs, ego)
                        R = pd.DataFrame(urows).merge(g1, on=["unit", "pose"], suffixes=("", "_r1"))
                        d = (R[["gt_x1", "gt_y1", "gt_x2", "gt_y2"]].to_numpy(float) - R[["gt_x1_r1", "gt_y1_r1", "gt_x2_r1", "gt_y2_r1"]].to_numpy(float))
                        rec["gt_reproduction_max_abs_px"] = float(np.nanmax(np.abs(d))) if len(R) else None
                        rec["eligible_poses"], rec["selected_poses"] = int(g1.eligible.sum()), int(g1.d2_selected.sum())
                    else:
                        wpl = RN.walk_back(m, tw, 70.0)
                        route = pd.DataFrame([{"idx": i, "x": p.transform.location.x, "y": p.transform.location.y, "z": p.transform.location.z,
                                               "pitch": p.transform.rotation.pitch, "yaw": p.transform.rotation.yaw,
                                               "roll": p.transform.rotation.roll, "is_junction": int(p.is_junction)} for i, p in enumerate(wpl)])
                        rec["box_face_offset_deg"] = box_yaw_offset(ego, route)
                        keep, urows, orows, nel, nsel = gt_rows(w, m, u, s, route, bbs, ego)
                        route.loc[keep].reset_index(drop=True).to_csv(part / "routes" / f"{u['unit']}_route.csv", index=False)
                        all_gt += urows; all_other += orows
                        rec.update({"poses": len(keep), "eligible_poses": nel, "selected_poses": nsel,
                                    "approach_junction_free_m_online": float(sum(1 for p in wpl if not p.is_junction) * 0.5)})
                finally:
                    teardown(w, veh, cams)
                rec["seconds"] = round(time.time() - t0, 1)
                meta.append(rec)
                C.log(u["unit"], {k: v for k, v in rec.items() if k in ("actor", "trigger_to_inventory_trigger_m", "trigger_to_approach_end_m",
                                                                         "ego_bbox_to_actor_m", "eligible_poses", "selected_poses", "SG4b_lane")})
            except Exception as e:  # noqa: BLE001
                meta.append({"unit": u["unit"], "group": u["group"], "town": u["town"], "error": f"{type(e).__name__}: {e}"})
                C.log(u["unit"], "ERROR", e)
                cur_town = None
        pd.DataFrame(all_gt).to_csv(part / "stop_gt.csv", index=False)
        pd.DataFrame(all_other).to_csv(part / "stop_other_signs.csv", index=False)
        pd.DataFrame(survey).to_csv(part / "identity_survey_town05_07.csv", index=False)
        C.write_json(part / "stop_units_online.json", {"utc": C.now(), "units": meta, "stop_gt_sha256": C.sha(part / "stop_gt.csv")})
        part.rename(SG)
    finally:
        PL.server_stop(_P, a.port)


# ------------------------------------------------------------------ render
def jobs():
    plan = C.read_json(C.FROZEN2 / "diag_plan.json")
    meta = {u["unit"]: u for u in C.read_json(SG / "stop_units_online.json")["units"]}
    g2 = pd.read_csv(SG / "stop_gt.csv") if (SG / "stop_gt.csv").stat().st_size > 5 else pd.DataFrame(columns=["unit"])
    g1 = pd.read_csv(C.R1 / "frozen_r1/d2/stop_gt.csv")
    out = []
    for u in plan["groups"]["P3"] + plan["groups"]["ALT"] + plan["groups"]["LM"]:
        mu = meta.get(u["unit"], {})
        if "error" in mu:
            continue
        if u["group"] == "P3":
            route = pd.read_csv(C.R1 / "frozen_r1/d2/routes" / f"{u['unit']}_route.csv")
            sel = g1[(g1.unit == u["unit"]) & (g1.d2_selected == 1)].pose.tolist()
        else:
            rp = SG / "routes" / f"{u['unit']}_route.csv"
            if not rp.exists():
                continue
            route = pd.read_csv(rp)
            sel = g2[(g2.unit == u["unit"]) & (g2.selected == 1)].pose.tolist()
        if not sel:
            continue
        frames = [(f"{p:03d}", LP.pose_frame(route.iloc[p])) for p in sel]
        for fog in u["fogs"]:
            out.append(("stop", u["group"], u["town"], u["unit"], fog, frames))
    # lane G1 stability screen (pixel only): evaluation + reserve + calibration routes, 20 poses, fog 0/60
    ld = C.OUT2 / "lane_design"
    sel_l = pd.read_csv(ld / "selection.csv")
    g1p = C.read_json(ld / "summary.json")["g1_poses"]
    for r in sel_l[sel_l.role.isin(["evaluation", "reserve", "calibration"])].itertuples():
        route = pd.read_csv(ld / "routes" / f"{r.route}_route.csv")
        frames = [(f"{k:03d}", LP.pose_frame(route.iloc[k])) for k in g1p]
        for fog in (0, 60):
            out.append(("lane_g1", "LANE", r.town, r.route, fog, frames))
    gord = {"P3": 0, "ALT": 1, "LM": 2, "LANE": 3}
    return sorted(out, key=lambda j: (gord[j[1]], j[2], j[3], j[4]))


def run_batch2(c, town, frames, out, fog, with_seg):
    """LP.run_batch (P1: warm-up 60, settle 60, ClearNoon + fog) with the hero rig; large maps stream 300 ticks first."""
    from PIL import Image
    import hashlib
    out.mkdir(parents=True, exist_ok=False)
    w = sync(c, town)
    w.set_weather(LP.weather(fog))
    veh, cams, qs = hero_rig(w, seg=with_seg)
    rows, t0 = [], time.time()
    try:
        veh.set_transform(LP.tf_of(frames[0][1]))
        for _ in range(LP.P1["warmup_ticks_first_pose"] + (STREAM_TICKS if town in LARGE else 0)):
            f = w.tick()
            for q in qs:
                RN.grab(q, f)
        for name, fr in frames:
            veh.set_transform(LP.tf_of(fr))
            for _ in range(LP.P1["settle_ticks"]):
                f = w.tick()
                for q in qs:
                    RN.grab(q, f)
            f = w.tick()
            ims = [RN.grab(q, f) for q in qs]
            Image.fromarray(RN.to_rgb(ims[0])).save(out / f"{name}.png")
            if with_seg:
                tags = np.frombuffer(ims[1].raw_data, np.uint8).reshape(720, 1280, 4)[:, :, 2]
                Image.fromarray(tags).save(out / f"{name}_seg.png")
            ct = ims[0].transform
            rows.append({"name": name, "frame": ims[0].frame, "cam_x": ct.location.x, "cam_y": ct.location.y, "cam_z": ct.location.z,
                         "cam_pitch": ct.rotation.pitch, "cam_yaw": ct.rotation.yaw, "cam_roll": ct.rotation.roll,
                         "png_sha256": hashlib.sha256((out / f"{name}.png").read_bytes()).hexdigest()})
    finally:
        teardown(w, veh, cams)
    pd.DataFrame(rows).to_csv(out / "frames_rendered.csv", index=False)
    return time.time() - t0


def cmd_render(a):
    todo = [j for j in jobs() if not C.done(C.batch_dir(j[0], j[3], j[4], a.session))]
    C.log(f"session {a.session}: {len(todo)} batches to render on gpu {a.gpu}")
    if not todo:
        return
    PL.server_start(_P, a.port, a.gpu, C.LOGS2 / f"carla_render_{a.session}_{a.port}.log")
    try:
        c = client(a.port)
        for kind, group, town, unit, fog, frames in todo:
            d = C.batch_dir(kind, unit, fog, a.session)
            d.parent.mkdir(parents=True, exist_ok=True)
            part = d.with_name(d.name + ".partial")
            if part.exists():
                part.rename(part.with_name(part.name + f".stale{int(time.time())}"))
            sec = run_batch2(c, town, frames, part, fog, with_seg=(kind == "stop" and fog == 0))
            part.rename(d)
            C.write_json(d / "DONE", {"utc": C.now(), "gpu": a.gpu, "session": a.session, "seconds": round(sec, 1), "frames": len(frames)})
            C.log(f"done {unit} fog{fog} session {a.session}: {len(frames)} frames, {sec:.0f} s")
    finally:
        PL.server_stop(_P, a.port)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stop_gt", "render"])
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--session", choices=["A", "B"])
    a = ap.parse_args()
    cmd_stop_gt(a) if a.cmd == "stop_gt" else cmd_render(a)
