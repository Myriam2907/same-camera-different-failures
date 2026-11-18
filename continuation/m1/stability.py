#!/usr/bin/env python3
"""F1 follow-up: controlled rendering-stability tests (scdf-carla env). Writes results_continuation/m1_stability/.

  render  --cond C --session K : one fresh-session render of the pose list under condition C, Clear and Fog90,
                                 pass 1 forward and pass 2 reverse (different exposure history)
  series  --exposure E         : one pose after a teleport from a different pose, captured EVERY tick for 120 ticks
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import carla

from continuation.m1 import render as RN   # spawn/capture helpers, collector module (COL)

COL = RN.COL
REPO = RN.REPO
OUT = REPO / "results_continuation" / "m1_stability"
SIDS = list(range(51, 102, 5))
REC = "stop3_clear_0_drift_0p75_trial_1"
CONDS = {
    "C0_orig":           {"exposure": "histogram", "settle": 1,  "wind": 10.0, "postprocess": True},
    "C1_settle20":       {"exposure": "histogram", "settle": 20, "wind": 10.0, "postprocess": True},
    "C2_settle60":       {"exposure": "histogram", "settle": 60, "wind": 10.0, "postprocess": True},
    "C3_settle60_wind0": {"exposure": "histogram", "settle": 60, "wind": 0.0,  "postprocess": True},
    "C4_manual":         {"exposure": "manual",    "settle": 1,  "wind": 10.0, "postprocess": True},
    "C5_manual_wind0":   {"exposure": "manual",    "settle": 1,  "wind": 0.0,  "postprocess": True},
    "C6_s60_wind0_ppoff": {"exposure": "histogram", "settle": 60, "wind": 0.0, "postprocess": False},
}


def rig(w, cond):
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
    if cond["exposure"] == "manual":   # exactly carla/collect_data_manualexp.py
        for k, v in (("exposure_mode", "manual"), ("iso", "100"), ("shutter_speed", "200"), ("gamma", "2.2"),
                     ("exposure_compensation", "0")):
            bp.set_attribute(k, v)
    if not cond["postprocess"]:
        bp.set_attribute("enable_postprocess_effects", "False")
    cam = w.spawn_actor(bp, carla.Transform(carla.Location(x=1.5, z=1.7)), attach_to=veh,
                        attachment_type=carla.AttachmentType.Rigid)
    import queue
    q = queue.Queue()
    cam.listen(q.put)
    return veh, cam, q


def weather(sev, wind):
    w = COL.make_weather("clear" if sev == 0 else "fog", sev)
    w.wind_intensity = wind
    return w


def shot(w, veh, q, tf, settle):
    veh.set_transform(tf)
    for _ in range(settle):
        RN.grab(q, w.tick())
    return RN.grab(q, w.tick())


def cmd_render(a):
    cond = CONDS[a.cond]
    out = OUT / "renders" / a.cond / f"session_{a.session}"
    out.mkdir(parents=True, exist_ok=False)
    from PIL import Image
    c = RN.client()
    w = RN.sync_world(c, "Town10HD_Opt")
    fr = pd.read_csv(REPO / f"data/recordings/{REC}/frames.csv").set_index("sample_id")
    veh, cam, q = rig(w, cond)
    t0 = time.time()
    try:
        for sev in (0, 90):
            w.set_weather(weather(sev, cond["wind"]))
            w.tick()
            for p, order in ((1, SIDS), (2, SIDS[::-1])):
                d = out / f"sev{sev}_pass{p}"
                d.mkdir()
                for sid in order:
                    img = shot(w, veh, q, RN.pose_tf(fr.loc[sid]), cond["settle"])
                    Image.fromarray(RN.to_rgb(img)).save(d / f"{sid:04d}.png")
    finally:
        cam.stop(); cam.destroy(); veh.destroy(); RN.restore(w)
    (out / "meta.json").write_text(json.dumps({"cond": a.cond, **cond, "session": a.session, "sids": SIDS,
                                               "seconds": round(time.time() - t0, 1),
                                               "server_version": c.get_server_version()}, indent=1))
    print(a.cond, a.session, round(time.time() - t0, 1), "s")


def cmd_series(a):
    out = OUT / "series" / a.exposure
    out.mkdir(parents=True, exist_ok=False)
    cond = {"exposure": a.exposure, "postprocess": True}
    c = RN.client()
    w = RN.sync_world(c, "Town10HD_Opt")
    fr = pd.read_csv(REPO / f"data/recordings/{REC}/frames.csv").set_index("sample_id")
    veh, cam, q = rig(w, cond)
    rows = []
    try:
        for sev in (0, 90):
            w.set_weather(weather(sev, 10.0))
            veh.set_transform(RN.pose_tf(fr.loc[140]))         # a different view first
            for _ in range(60):
                RN.grab(q, w.tick())
            veh.set_transform(RN.pose_tf(fr.loc[81]))
            frames = []
            for t in range(120):
                img = RN.grab(q, w.tick())
                frames.append(RN.to_rgb(img).astype(np.int16))
            last = frames[-1]
            for t, f in enumerate(frames):
                rows.append({"severity": sev, "tick": t, "mean_intensity": float(f.mean()),
                             "mean_abs_to_last": float(np.abs(f - last).mean()),
                             "mean_abs_to_prev": float(np.abs(f - frames[t - 1]).mean()) if t else np.nan})
    finally:
        cam.stop(); cam.destroy(); veh.destroy(); RN.restore(w)
    pd.DataFrame(rows).to_csv(out / "series.csv", index=False)
    print("series", a.exposure, "done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["render", "series"])
    ap.add_argument("--cond"); ap.add_argument("--session", type=int); ap.add_argument("--exposure", default="histogram")
    a = ap.parse_args()
    {"render": cmd_render, "series": cmd_series}[a.cmd](a)


if __name__ == "__main__":
    main()
