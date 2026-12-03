"""r1 CARLA stages (env scdf-carla). Each call starts its own CARLA server on --port/--gpu and stops it.
  stop_gt : D2 encounters - same online procedure as the pilot stop_gt stage (continuation/m1v2/carla_stage.py), outputs
            under frozen_r1/d2/ (refuses to overwrite); then the 20-pose subset per encounter (index linspace over eligible).
  render  : session A or B; D1 offset-pose lane batches (A only, fog 0) and D2 STOP batches (fog 0/60, + seg in A).
            Resumable: batch written as .partial, renamed, DONE marker.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.home() / "Do_with_collected_data/scdf"))
sys.path.insert(0, str(Path.home() / "Do_with_collected_data/scdf/continuation/m1v2"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import carla  # noqa: E402

import r1_common as C  # noqa: E402
import carla_stage as CS  # noqa: E402  (frozen pilot helpers: corners, box2d, seg_batch)
from continuation.lane_eval import geometry as G  # noqa: E402
from continuation.m1 import lane_pilot as LP  # noqa: E402
from continuation.m1 import render as RN  # noqa: E402
from continuation.m1lane import pipeline as PL  # noqa: E402

COL = RN.COL
D2 = C.FROZEN / "d2"


class _P:
    state = C.OUT / "state"
    stale = C.OUT / "stale"


def server(port, gpu, tag):
    lf = C.LOGS / f"carla_{tag}_{port}.log"
    lf.parent.mkdir(parents=True, exist_ok=True)
    PL.server_start(_P, port, gpu, lf)


def cmd_stop_gt(a):
    proto = C.read_json(C.FROZEN / "protocol_r1.json")
    if (D2 / "stop_gt.csv").exists():
        C.log("D2 stop_gt already frozen"); return
    part = D2.with_name("d2.partial")
    if part.exists():
        part.rename(part.with_name(f"d2.partial.stale{int(time.time())}"))
    (part / "routes").mkdir(parents=True)
    units = proto["diagnostics"]["D2_stop_pixel_screen"]["encounters"]
    server(a.port, a.gpu, "stop_gt")
    try:
        c = LP.client(a.port)
        gt_rows, other_rows, meta = [], [], []
        for u in units:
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
            pts = RN.walk_back(m, wp, 70.0)
            route = pd.DataFrame([{"idx": i, "x": p.transform.location.x, "y": p.transform.location.y, "z": p.transform.location.z,
                                   "pitch": p.transform.rotation.pitch, "yaw": p.transform.rotation.yaw,
                                   "roll": p.transform.rotation.roll, "is_junction": int(p.is_junction)} for i, p in enumerate(pts)])
            ec = CS.corners(ego)
            others = [b for b in bbs if b is not ego and b.location.distance(ego.location) < 80.0]
            keep, urows = [], []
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
                    other_rows.append({"unit": u["unit"], "pose": len(keep) - 1, "sign_j": j, "x1": max(x1, 0), "y1": max(y1, 0),
                                       "x2": min(x2, 1279), "y2": min(y2, 719), "depth_m": dep,
                                       "dist_to_ego_sign_m": ob.location.distance(ego.location)})
            route.loc[keep].reset_index(drop=True).to_csv(part / "routes" / f"{u['unit']}_route.csv", index=False)
            el = [r_["pose"] for r_ in urows if r_["eligible"] == 1]
            sub = sorted(set(int(el[int(round(i))]) for i in np.linspace(0, len(el) - 1, C.D2_POSES))) if el else []
            for r_ in urows:
                r_["d2_selected"] = int(r_["pose"] in sub)
            gt_rows += urows
            meta.append({**u, "stop_actor_match_m": match_m, "ego_bbox_to_actor_m": float(ego_d), "poses": len(keep),
                         "eligible_poses": len(el), "selected_poses": len(sub),
                         "approach_junction_free_m_online": float(sum(1 for p in pts if not p.is_junction) * 0.5)})
            RN.restore(w)
            C.log(u["unit"], "poses", len(keep), "eligible", len(el), "selected", len(sub), f"match {match_m:.2f} m ego_box {ego_d:.2f} m")
        pd.DataFrame(gt_rows).to_csv(part / "stop_gt.csv", index=False)
        pd.DataFrame(other_rows).to_csv(part / "stop_other_signs.csv", index=False)
        C.write_json(part / "stop_units_online.json", {"utc": C.now(), "units": meta, "stop_gt_sha256": C.sha(part / "stop_gt.csv")})
        part.rename(D2)
    finally:
        PL.server_stop(_P, a.port)


def jobs_for(session):
    jobs = []
    if session == "A":
        fr = pd.read_csv(C.FROZEN / "d1_frames.csv")
        P = C.read_json(C.ORIG_FROZEN / "protocol_pilot.json")
        town = {u["unit"]: u["town"] for u in P["lane_units"]}
        for unit, g in fr.groupby("unit", sort=True):
            frames = [(f"{int(r.pose):03d}", {k: float(getattr(r, k)) for k in ("ego_x", "ego_y", "ego_z", "ego_pitch", "ego_yaw", "ego_roll")})
                      for r in g.sort_values("pose").itertuples()]
            jobs.append(("lane_offset", unit, town[unit], 0, frames))
    if (D2 / "stop_gt.csv").exists():
        gt = pd.read_csv(D2 / "stop_gt.csv")
        meta = C.read_json(D2 / "stop_units_online.json")["units"]
        for u in meta:
            route = pd.read_csv(D2 / "routes" / f"{u['unit']}_route.csv")
            sel = gt[(gt.unit == u["unit"]) & (gt.d2_selected == 1)].pose.tolist()
            if not sel:
                continue
            frames = [(f"{p:03d}", LP.pose_frame(route.iloc[p])) for p in sel]
            for fog in C.D2_FOGS:
                jobs.append(("stop", u["unit"], u["town"], fog, frames))
            if session == "A":
                jobs.append(("seg", u["unit"], u["town"], 0, frames))
    return jobs


def cmd_render(a):
    jobs = jobs_for(a.session)
    todo = [j for j in jobs if not C.done(C.batch_dir(j[0], j[1], j[3], a.session))]
    C.log(f"session {a.session}: {len(todo)}/{len(jobs)} batches to render on gpu {a.gpu}")
    if not todo:
        return
    server(a.port, a.gpu, f"render_{a.session}")
    try:
        c = LP.client(a.port)
        for kind, unit, town, fog, frames in todo:
            d = C.batch_dir(kind, unit, fog, a.session)
            d.parent.mkdir(parents=True, exist_ok=True)
            part = d.with_name(d.name + ".partial")
            if part.exists():
                part.rename(part.with_name(part.name + f".stale{int(time.time())}"))
            t0 = time.time()
            if kind == "seg":
                CS.seg_batch(c, town, frames, part)
            else:
                LP.run_batch(c, town, frames, part, fog)
            part.rename(d)
            C.write_json(d / "DONE", {"utc": C.now(), "gpu": a.gpu, "session": a.session, "seconds": round(time.time() - t0, 1),
                                      "frames": len(frames)})
            C.log(f"done {kind} {unit} fog{fog} session {a.session}: {len(frames)} frames, {time.time() - t0:.0f} s")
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
