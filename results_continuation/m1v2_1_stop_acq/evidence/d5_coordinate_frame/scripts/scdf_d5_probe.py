"""D-5 CARLA API coordinate-frame probe (read-only w.r.t. the project; writes only to OUTDIR).
Mirrors stop_acq_v21a reinit + carla_r2.run_batch2 placement/tick sequence (fog 0, rgb only, no PNGs saved) and records,
per pose: image.transform (what frames_rendered.csv stores), camera.get_transform() and vehicle.get_transform() (API frame),
the commanded vehicle transform, and the planned camera position from the frozen route (same code as the check)."""
import sys, json, time, traceback
sys.path.insert(0, "."); sys.path.insert(0, "continuation/m1v2_r2")
import numpy as np, pandas as pd
from pathlib import Path
import carla
import carla_r2 as CR
from continuation.m1 import lane_pilot as LP
from continuation.lane_eval import geometry as G
from continuation.m1lane import pipeline as PL
RN = CR.RN
OUT = Path(sys.argv[1]); PORT = int(sys.argv[2]); GPU = int(sys.argv[3]); UNITS = sys.argv[4].split(",")
OUT.mkdir(parents=True, exist_ok=True)
F = pd.read_csv("results_continuation/m1v2_1_stop_acq/frozen/acq_frames.csv")

class P:
    state = OUT / "state"

def reinit(c, town):  # identical to stop_acq_v21a.reinit
    w = c.get_world(); s = w.get_settings(); s.synchronous_mode, s.fixed_delta_seconds = True, 0.05
    w.apply_settings(s)
    return c.load_world(town, reset_settings=False)

def L(t): return [t.location.x, t.location.y, t.location.z, t.rotation.pitch, t.rotation.yaw, t.rotation.roll]

PL.server_start(P, PORT, GPU, OUT / f"carla_{PORT}.log")
c = CR.client(PORT); c.set_timeout(1200.0)
rows = []
try:
    for unit in UNITS:
        town = unit.split("_")[1]; t0 = time.time()
        g = F[F.unit == unit].sort_values("pose")
        route = pd.read_csv(g.route_csv.iloc[0])
        frames = [(f"{int(p):03d}", LP.pose_frame(route.iloc[int(p)])) for p in g.pose]
        reinit(c, town)
        w = CR.sync(c, town); w.set_weather(LP.weather(0))
        veh, cams, qs = CR.hero_rig(w, seg=False)
        spawn = L(veh.get_transform())
        try:
            veh.set_transform(LP.tf_of(frames[0][1]))
            for _ in range(LP.P1["warmup_ticks_first_pose"] + (CR.STREAM_TICKS if town in CR.LARGE else 0)):
                f = w.tick(); [RN.grab(q, f) for q in qs]
            for name, fr in frames:
                tf = LP.tf_of(fr); veh.set_transform(tf)
                for _ in range(LP.P1["settle_ticks"]):
                    f = w.tick(); [RN.grab(q, f) for q in qs]
                f = w.tick(); im = RN.grab(qs[0], f)
                want = G.world_to_camera(fr)[1]
                rows.append({"unit": unit, "town": town, "name": name, "frame": im.frame, "spawn_xyz": spawn[:3],
                             **{f"img_{k}": v for k, v in zip("x y z pitch yaw roll".split(), L(im.transform))},
                             **{f"camapi_{k}": v for k, v in zip("x y z pitch yaw roll".split(), L(cams[0].get_transform()))},
                             **{f"vehapi_{k}": v for k, v in zip("x y z pitch yaw roll".split(), L(veh.get_transform()))},
                             **{f"cmd_{k}": v for k, v in zip("x y z pitch yaw roll".split(), L(tf))},
                             "want_x": want[0], "want_y": want[1], "want_z": want[2]})
        finally:
            CR.teardown(w, veh, cams)
        pd.DataFrame(rows).to_csv(OUT / "probe_frames.csv", index=False)
        print(time.strftime("%H:%M:%S"), unit, "done", round(time.time() - t0, 1), "s", flush=True)
except Exception:
    traceback.print_exc(); raise
finally:
    PL.server_stop(P, PORT)
    (OUT / "PROBE_DONE").write_text(json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "units_done": sorted(set(r["unit"] for r in rows))}))
