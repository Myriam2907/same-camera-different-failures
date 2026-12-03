"""Small isolated Town07 render-instability diagnostic (plan §8 design input). Uses the frozen M1 render functions
(continuation/m1/lane_pilot.py: client, sync, weather, rig, tf_of, pose_frame; P1 settings, wind 0) and reads the
frozen route CSVs only. Own CARLA server on port 2040; outputs results_continuation/m1v2_design/town07_diag/.
  T3  cross-session: 2 fresh sessions x {E12_Town07, E08_Town06 control} x fog {0, 60} x 6 poses, exact run_batch
  T1  tick dependence (session A, E12 fog 0): pose captured after 60/120/240/480 settle ticks (cumulative, no sleep)
  T2  wall-clock dependence (session A, E12 fog 0): settle 60 -> capture; then +1 tick (control) vs 3 s pause then +1 tick
Usage: python town07_diag.py <gpu_index>
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.home() / "Do_with_collected_data/scdf"
sys.path.insert(0, str(REPO))
from continuation.m1 import lane_pilot as LP  # noqa: E402
from continuation.m1 import render as RN  # noqa: E402
from continuation.m1lane import pipeline as PL  # noqa: E402  (server_start/stop; frozen, unmodified)

OUT = REPO / "results_continuation/m1v2_design/town07_diag"
ROUTES = REPO / "results_continuation/m1_lane/frozen/routes"
PORT = 2040
POSES = [0, 20, 40, 60, 80, 98]


def frames_of(route):
    r = pd.read_csv(ROUTES / f"{route}_route.csv")
    return [(f"{k:03d}", LP.pose_frame(r.iloc[k])) for k in POSES]


class _P:            # minimal Paths stand-in for server_start/stop state files (isolated location)
    state = OUT / "state"
    stale = OUT / "stale"


def session(gpu, tag, jobs):
    log = OUT / "logs" / f"carla_{tag}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    PL.server_start(_P, PORT, gpu, log)
    try:
        c = LP.client(PORT)
        for job in jobs:
            job(c)
    finally:
        PL.server_stop(_P, PORT)


def t3_job(route, town, fog, tag):
    def job(c):
        LP.run_batch(c, town, frames_of(route), OUT / "T3" / tag / route / f"fog{fog:02d}", fog)
    return job


def t12_job(tag):
    def job(c):
        from PIL import Image
        out = OUT / "T12" / tag
        out.mkdir(parents=True, exist_ok=False)
        w = LP.sync(c, "Town07")
        w.set_weather(LP.weather(0))
        veh, cam, q = LP.rig(w)
        rows = []
        try:
            for name, fr in frames_of("E12_Town07")[:3]:
                veh.set_transform(LP.tf_of(fr))
                done = 0
                for target in (60, 120, 240, 480):                       # T1
                    while done < target:
                        RN.grab(q, w.tick()); done += 1
                    img = RN.grab(q, w.tick()); done += 1
                    Image.fromarray(RN.to_rgb(img)).save(out / f"{name}_T1_settle{target}.png")
                    rows.append({"pose": name, "test": "T1", "settle": target, "frame": img.frame})
                img = RN.grab(q, w.tick())                                # T2 control: +1 tick, no pause
                Image.fromarray(RN.to_rgb(img)).save(out / f"{name}_T2_control.png")
                rows.append({"pose": name, "test": "T2_control", "frame": img.frame})
                ref = RN.grab(q, w.tick())
                Image.fromarray(RN.to_rgb(ref)).save(out / f"{name}_T2_ref.png")
                time.sleep(3.0)                                           # wall-clock pause, no ticks
                img = RN.grab(q, w.tick())
                Image.fromarray(RN.to_rgb(img)).save(out / f"{name}_T2_after_pause.png")
                rows.append({"pose": name, "test": "T2_pause", "frame": img.frame})
        finally:
            cam.stop(); cam.destroy(); veh.destroy(); RN.restore(w)
        pd.DataFrame(rows).to_csv(out / "frames.csv", index=False)
    return job


def main(gpu):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for tag in ("sessA", "sessB"):
        jobs = [t3_job(r, tw, f, tag) for r, tw in (("E12_Town07", "Town07"), ("E08_Town06", "Town06")) for f in (0, 60)]
        if tag == "sessA":
            jobs.append(t12_job(tag))
        session(gpu, tag, jobs)
    (OUT / "meta.json").write_text(json.dumps({"gpu": gpu, "seconds": round(time.time() - t0, 1), "poses": POSES,
                                               "settings": "M1 P1 (lane_pilot.P1): settle 60, warmup 60, wind 0, fixed_delta 0.05"}, indent=1))
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main(int(sys.argv[1]))
