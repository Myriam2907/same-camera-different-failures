"""r2 large-map STOP feasibility probe (CARLA, one GPU). Usage: python probe_r2.py --gpu G --port P --towns Town15,Town12,Town13

Per town (fresh world load): load time, number of traffic.stop actors and TrafficSigns level boxes, then for up to
N_SAMPLE seeded-random STOP actors: place a hero-tagged camera vehicle 20 m before the trigger on its lane, tick until
streamed, and record nearest TrafficSigns box to the trigger, TrafficSign seg pixels, and save RGB + seg crops for
visual inspection. Pixel-only; no detector is run. Output: OUT2/probe/<town>/..., OUT2/probe/probe_<town>.json
"""
import argparse
import queue
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_common as C  # noqa: E402
import carla  # noqa: E402
from continuation.m1 import render as RN  # noqa: E402
from continuation.m1 import lane_pilot as LP  # noqa: E402
from continuation.m1lane import pipeline as PL  # noqa: E402

N_SAMPLE = 6


class _P:
    state = C.STATE2
    stale = C.OUT2 / "stale"


def hero_rig(w):
    """LP.rig (frozen render rig) + role_name=hero so large-map tiles stream around the camera, + seg camera."""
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
    for kind in ("sensor.camera.rgb", "sensor.camera.semantic_segmentation"):
        bp = bl.find(kind)
        for k, v in (("image_size_x", "1280"), ("image_size_y", "720"), ("fov", "90.0"), ("sensor_tick", "0.0")):
            bp.set_attribute(k, v)
        if kind.endswith("rgb"):
            bp.set_attribute("motion_blur_intensity", "0.0")
        cam = w.spawn_actor(bp, carla.Transform(carla.Location(x=1.5, y=0.0, z=1.7)), attach_to=veh, attachment_type=carla.AttachmentType.Rigid)
        q = queue.Queue(); cam.listen(q.put)
        cams.append(cam); qs.append(q)
    return veh, cams, qs


def main(a):
    from PIL import Image
    PL.server_start(_P, a.port, a.gpu, C.LOGS2 / f"carla_probe_{a.port}.log")
    try:
        c = carla.Client("127.0.0.1", a.port)
        c.set_timeout(1200.0)
        for town in a.towns.split(","):
            res_f = C.OUT2 / "probe" / f"probe_{town}.json"
            if res_f.exists():
                C.log("probe exists", town); continue
            od = C.OUT2 / "probe" / town
            od.mkdir(parents=True, exist_ok=True)
            res = {"town": town, "utc": C.now()}
            try:
                t0 = time.time()
                w = c.load_world(town)
                res["load_s"] = round(time.time() - t0, 1)
                t0 = time.time(); m = w.get_map(); res["get_map_s"] = round(time.time() - t0, 1)
                s = w.get_settings(); s.synchronous_mode, s.fixed_delta_seconds = True, 0.05; w.apply_settings(s); w.tick()
                w.set_weather(LP.weather(0))
                stops = [x for x in w.get_actors() if "traffic.stop" in x.type_id]
                res["stop_actors"] = len(stops)
                res["signs_level_bbs_initial"] = len(w.get_level_bbs(carla.CityObjectLabel.TrafficSigns))
                res["landmarks_206"] = len(m.get_all_landmarks_of_type("206"))
                veh, cams, qs = hero_rig(w)
                rng = np.random.default_rng(C.SEED)
                pick = [stops[i] for i in sorted(rng.choice(len(stops), size=min(N_SAMPLE, len(stops)), replace=False))] if stops else []
                samples = []
                try:
                    for st in pick:
                        trig = RN.COL.get_stop_trigger_world_location(st)
                        wp = m.get_waypoint(trig, project_to_road=True, lane_type=carla.LaneType.Driving)
                        rec = {"stop_actor": st.id, "actor_xyz": [st.get_location().x, st.get_location().y, st.get_location().z],
                               "trigger_xyz": [trig.x, trig.y, trig.z], "wp": None}
                        back = wp.previous(20.0) if wp is not None else None
                        if not back:
                            samples.append(rec); continue
                        t = back[0].transform
                        rec["wp"] = [back[0].road_id, back[0].lane_id, bool(back[0].is_junction)]
                        tf = carla.Transform(carla.Location(t.location.x, t.location.y, t.location.z + 0.25), carla.Rotation(yaw=t.rotation.yaw))
                        veh.set_transform(tf)
                        trace = []
                        for k in range(1, 301):
                            f = w.tick()
                            ims = [RN.grab(q, f) for q in qs]
                            if k in (30, 60, 120, 200, 300):
                                bbs = w.get_level_bbs(carla.CityObjectLabel.TrafficSigns)
                                dmin = min((b.location.distance(trig) for b in bbs), default=float("inf"))
                                tags = np.frombuffer(ims[1].raw_data, np.uint8).reshape(720, 1280, 4)[:, :, 2]
                                trace.append({"tick": k, "level_bbs": len(bbs), "nearest_sign_box_to_trigger_m": round(dmin, 2),
                                              "sign_px": int((tags == 8).sum())})
                        rec["trace"] = trace
                        Image.fromarray(RN.to_rgb(ims[0])).save(od / f"stop{st.id}_20m.png")
                        Image.fromarray(tags).save(od / f"stop{st.id}_20m_seg.png")
                        samples.append(rec)
                        C.log(town, st.id, trace[-1])
                finally:
                    for cam in cams:
                        cam.stop(); cam.destroy()
                    veh.destroy()
                    RN.restore(w)
                res["samples"] = samples
                res["ok"] = True
            except Exception as e:  # noqa: BLE001
                res["ok"] = False; res["error"] = f"{type(e).__name__}: {e}"
                C.log(town, "probe error", res["error"])
            C.write_json(res_f, res)
            C.log(town, {k: v for k, v in res.items() if k != "samples"})
    finally:
        PL.server_stop(_P, a.port)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--towns", required=True)
    main(ap.parse_args())
