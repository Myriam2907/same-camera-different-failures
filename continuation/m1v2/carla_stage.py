"""M1 v2 pilot CARLA stages (env scdf-carla). Each call starts its own CARLA server on --port/--gpu and stops it.
  stop_gt  : freeze STOP approach routes + projected GT (ego sign and ego-irrelevant signs). No rendering.
  render   : render all batches of one session (A or B); resumable (batch dirs written as .partial, renamed, DONE marker).
Usage: python carla_stage.py {stop_gt,render} --gpu N --port P [--session A|B]
"""
import argparse
import queue
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.home() / "Do_with_collected_data/scdf"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import carla  # noqa: E402

import m1v2_common as CM  # noqa: E402
from continuation.lane_eval import geometry as G  # noqa: E402
from continuation.m1 import lane_pilot as LP  # noqa: E402
from continuation.m1 import render as RN  # noqa: E402
from continuation.m1lane import pipeline as PL  # noqa: E402

COL = RN.COL


class _P:
    state = CM.OUT / "state"
    stale = CM.OUT / "stale"


def server(port, gpu, tag):
    log = CM.LOGS / f"carla_{tag}_{port}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    PL.server_start(_P, port, gpu, log)


def corners(bb):
    tf = carla.Transform(bb.location, bb.rotation)
    out = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                v = tf.transform(carla.Location(x=sx * bb.extent.x, y=sy * bb.extent.y, z=sz * bb.extent.z))
                out.append([v.x, v.y, v.z])
    return np.array(out)


def box2d(xyz, w2c):
    u, v, d = G.project(xyz, w2c)
    if not np.all(np.isfinite(u)) or np.nanmin(d) < 0.5:
        return None
    return float(u.min()), float(v.min()), float(u.max()), float(v.max()), float(np.nanmean(d))


def cmd_stop_gt(a):
    proto = CM.read_json(CM.FROZEN / "protocol_pilot.json")
    if (CM.FROZEN / "stop_gt.csv").exists():
        CM.log("stop_gt already frozen"); return
    server(a.port, a.gpu, "stop_gt")
    try:
        c = LP.client(a.port)
        gt_rows, other_rows = [], []
        for u in proto["stop_units"]:
            w = LP.sync(c, u["town"])
            m = w.get_map()
            stops = [x for x in w.get_actors() if "traffic.stop" in x.type_id]
            s = min(stops, key=lambda x: np.hypot(x.get_location().x - u["stop_xy"][0], x.get_location().y - u["stop_xy"][1]))
            match_m = float(np.hypot(s.get_location().x - u["stop_xy"][0], s.get_location().y - u["stop_xy"][1]))
            bbs = w.get_level_bbs(carla.CityObjectLabel.TrafficSigns)
            ego = min(bbs, key=lambda b: b.location.distance(s.get_location()))
            ego_d = ego.location.distance(s.get_location())
            trig = COL.get_stop_trigger_world_location(s)
            wp = m.get_waypoint(trig, project_to_road=True, lane_type=carla.LaneType.Driving)
            pts = RN.walk_back(m, wp, 70.0)                         # far -> near
            rows = []
            for i, p in enumerate(pts):
                t = p.transform
                rows.append({"idx": i, "x": t.location.x, "y": t.location.y, "z": t.location.z, "pitch": t.rotation.pitch,
                             "yaw": t.rotation.yaw, "roll": t.rotation.roll, "is_junction": int(p.is_junction)})
            route = pd.DataFrame(rows)
            ec = corners(ego)
            others = [b for b in bbs if b is not ego and b.location.distance(ego.location) < 80.0]
            keep = []
            for k, r in route.iterrows():
                w2c, cam = G.world_to_camera(LP.pose_frame(r))
                dist = float(np.linalg.norm(np.array([ego.location.x, ego.location.y, ego.location.z]) - cam))
                if not (CM.STOP_RANGE_M[0] <= dist <= CM.STOP_RANGE_M[1]):
                    continue
                keep.append(k)
                b = box2d(ec, w2c)
                rec = {"unit": u["unit"], "pose": len(keep) - 1, "route_idx": int(k), "distance_m": dist, "ego_projectable": int(b is not None)}
                if b is not None:
                    x1, y1, x2, y2, dep = b
                    inside = x2 > 0 and y2 > 0 and x1 < 1279 and y1 < 719
                    rec.update({"gt_x1": max(x1, 0), "gt_y1": max(y1, 0), "gt_x2": min(x2, 1279), "gt_y2": min(y2, 719),
                                "touches_border": int(x1 <= 0 or y1 <= 0 or x2 >= 1279 or y2 >= 719), "in_view": int(inside)})
                rec["eligible"] = int(b is not None and rec.get("in_view", 0) == 1 and rec.get("touches_border", 1) == 0)
                gt_rows.append(rec)
                for j, ob in enumerate(others):
                    bo = box2d(corners(ob), w2c)
                    if bo is None:
                        continue
                    x1, y1, x2, y2, dep = bo
                    if x2 <= 0 or y2 <= 0 or x1 >= 1279 or y1 >= 719 or dep > 80:
                        continue
                    other_rows.append({"unit": u["unit"], "pose": len(keep) - 1, "sign_j": j, "x1": max(x1, 0), "y1": max(y1, 0),
                                       "x2": min(x2, 1279), "y2": min(y2, 719), "depth_m": dep,
                                       "dist_to_ego_sign_m": ob.location.distance(ego.location)})
            sr = route.loc[keep].reset_index(drop=True)
            sr.to_csv(CM.FROZEN / "routes" / f"{u['unit']}_route.csv", index=False)
            u.update({"stop_actor_match_m": match_m, "ego_bbox_to_actor_m": float(ego_d), "poses": len(sr),
                      "approach_junction_free_m_online": float(sum(1 for p in pts if not p.is_junction) * 0.5)})
            RN.restore(w)
            CM.log(u["unit"], "poses", len(sr), "eligible", sum(r["eligible"] for r in gt_rows if r["unit"] == u["unit"]))
        pd.DataFrame(gt_rows).to_csv(CM.FROZEN / "stop_gt.csv", index=False)
        pd.DataFrame(other_rows).to_csv(CM.FROZEN / "stop_other_signs.csv", index=False)
        CM.write_json(CM.FROZEN / "stop_units_online.json", {"utc": CM.now(), "units": proto["stop_units"],
                                                             "stop_gt_sha256": CM.sha(CM.FROZEN / "stop_gt.csv")})
    finally:
        PL.server_stop(_P, a.port)


def seg_batch(c, town, frames, out):
    from PIL import Image
    out.mkdir(parents=True, exist_ok=False)
    w = LP.sync(c, town)
    w.set_weather(LP.weather(0))
    veh, cam, q = LP.rig(w)
    bp = w.get_blueprint_library().find("sensor.camera.semantic_segmentation")
    for k, v in (("image_size_x", "1280"), ("image_size_y", "720"), ("fov", "90.0"), ("sensor_tick", "0.0")):
        bp.set_attribute(k, v)
    seg = w.spawn_actor(bp, carla.Transform(carla.Location(x=1.5, y=0.0, z=1.7)), attach_to=veh, attachment_type=carla.AttachmentType.Rigid)
    sq = queue.Queue(); seg.listen(sq.put)
    try:
        veh.set_transform(LP.tf_of(frames[0][1]))
        for _ in range(10):
            f = w.tick(); RN.grab(q, f); RN.grab(sq, f)
        for name, fr in frames:
            veh.set_transform(LP.tf_of(fr))
            for _ in range(3):
                f = w.tick(); RN.grab(q, f); RN.grab(sq, f)
            f = w.tick(); RN.grab(q, f); im = RN.grab(sq, f)
            arr = np.frombuffer(im.raw_data, np.uint8).reshape(im.height, im.width, 4)[:, :, 2]   # red channel = semantic tag
            Image.fromarray(arr).save(out / f"{name}.png")
    finally:
        seg.stop(); seg.destroy(); cam.stop(); cam.destroy(); veh.destroy(); RN.restore(w)


def cmd_render(a):
    proto = CM.read_json(CM.FROZEN / "protocol_pilot.json")
    jobs = []
    for u in proto["lane_units"]:
        route = pd.read_csv(CM.FROZEN / "routes" / f"{u['unit']}_route.csv")
        frames = [(f"{k:03d}", LP.pose_frame(route.iloc[k])) for k in CM.LANE_POSES]
        for fog in CM.LANE_FOGS[a.session]:
            jobs.append(("lane", u, fog, frames))
    for u in proto["stop_units"]:
        route = pd.read_csv(CM.FROZEN / "routes" / f"{u['unit']}_route.csv")
        frames = [(f"{k:03d}", LP.pose_frame(route.iloc[k])) for k in range(len(route))]
        for fog in CM.STOP_FOGS[a.session]:
            jobs.append(("stop", u, fog, frames))
        if a.session == "A":
            jobs.append(("seg", u, 0, frames))
    todo = [j for j in jobs if not CM.done(CM.batch_dir(j[0], j[1]["unit"], j[2], a.session))]
    CM.log(f"session {a.session}: {len(todo)}/{len(jobs)} batches to render on gpu {a.gpu}")
    if not todo:
        return
    server(a.port, a.gpu, f"render_{a.session}")
    try:
        c = LP.client(a.port)
        for kind, u, fog, frames in todo:
            d = CM.batch_dir(kind, u["unit"], fog, a.session)
            part = d.with_name(d.name + ".partial")
            if part.exists():
                part.rename(part.with_name(part.name + f".stale{int(time.time())}"))
            t0 = time.time()
            if kind == "seg":
                seg_batch(c, u["town"], frames, part)
            else:
                LP.run_batch(c, u["town"], frames, part, fog)
            part.rename(d)
            CM.write_json(d / "DONE", {"utc": CM.now(), "gpu": a.gpu, "session": a.session, "seconds": round(time.time() - t0, 1),
                                       "frames": len(frames)})
            CM.log(f"done {kind} {u['unit']} fog{fog} session {a.session}: {len(frames)} frames, {time.time() - t0:.0f} s")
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
