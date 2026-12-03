"""M1 v2.1a L-B diagnostic (approved 2026-11-20): does a fresh world load before EVERY batch make session A/B renders
pixel-reproducible (L-G3 pixel metric) even when session A interleaves extra fog batches like worker A1 did?

Read-only on all frozen/original outputs. Writes only results_continuation/m1v2_1a_lane_reload_diag/.
  worker --session A --gpu 0 : per route fog 0, 30, 60  (fog 30 = interleaved distractor, mimics A1's extra fogs)
  worker --session B --gpu 1 : per route fog 0, 60
  Before each batch: client.load_world(town) (fresh episode), then the frozen carla_r2.run_batch2 unchanged (its sync()
  sees the town already loaded and does not reload again). Snapshot elapsed_seconds/frame recorded after reload & at end.
  check : CPU comparison (L-G3 pixel metric, road/sky regions, signed luminance, vs original v2.1 renders).
No model inference. Project GPU locks + idle wait (v21_common.acquire_gpu); never touches other users' processes.
"""
import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.home() / "Do_with_collected_data/scdf/continuation/m1v2_1"))
import v21_common as V  # noqa: E402

OUT = V.REPO / "results_continuation/m1v2_1a_lane_reload_diag"
ORIG = V.LANE_OUT / "renders"
ROUTES = [("I032_Town04_mild_curve", "Town04"),      # control: original pair had d_elapsed = 0 and passed
          ("I035_Town04_mild_curve", "Town04"),      # failed; road-luminance shift too
          ("I045_Town04_curve", "Town04"),           # failed; sky-dominated
          ("I098_Town05_strong_curve", "Town05")]    # failed; Town05
FOGS = {"A": [0, 30, 60], "B": [0, 60]}
PORTS = {"A": 2470, "B": 2480}


def bdir(route, fog, s):
    return OUT / "renders" / route / f"fog{fog:02d}" / f"session_{s}"


def status(s, stage, detail):
    V.write_json(OUT / "state" / f"status_{s}.json", {"utc": V.now(), "session": s, "stage": stage, "detail": detail, "pid": os.getpid()})


def cmd_worker(a):
    import carla_r2 as CR
    from continuation.m1 import lane_pilot as LP
    from continuation.m1lane import pipeline as PL

    class P:
        state = OUT / "state"
    (OUT / "state").mkdir(parents=True, exist_ok=True); (OUT / "logs").mkdir(parents=True, exist_ok=True)
    jobs = sorted([(t, r, f) for r, t in ROUTES for f in FOGS[a.session]])
    todo = [j for j in jobs if not V.done(bdir(j[1], j[2], a.session))]
    if not todo:
        status(a.session, "done", "nothing left"); return
    lk = V.acquire_gpu(a.gpu, f"lane-diag-{a.session}", lambda st, de: status(a.session, st, de))
    V.log(f"diag {a.session}: gpu {a.gpu} locked+idle; {len(todo)} batches; other GPU apps:\n{V.gpu_apps()}")
    port = PORTS[a.session]
    try:
        PL.server_start(P, port, a.gpu, OUT / "logs" / f"carla_{a.session}_{port}.log")
        c = CR.client(port)
        for i, (town, route, fog) in enumerate(todo):
            rt = pd.read_csv(V.C2.OUT2 / "lane_design/routes" / f"{route}_route.csv")
            frames = [(f"{k:03d}", LP.pose_frame(rt.iloc[k])) for k in V.C2.C1.LANE_POSES]
            d = bdir(route, fog, a.session); d.parent.mkdir(parents=True, exist_ok=True)
            part = d.with_name(d.name + ".partial")
            if part.exists():
                part.rename(part.with_name(part.name + f".stale{int(time.time())}"))
            status(a.session, "rendering", f"{route} fog{fog} ({i + 1}/{len(todo)}) gpu {a.gpu}")
            w = c.load_world(town)                                   # <- the only change vs v2.1: fresh world per batch
            s0 = w.get_snapshot().timestamp
            sec = CR.run_batch2(c, town, frames, part, fog, with_seg=False)
            s1 = c.get_world().get_snapshot().timestamp
            part.rename(d)
            V.write_json(d / "DONE", {"utc": V.now(), "gpu": a.gpu, "session": a.session, "seconds": round(sec, 1), "frames": len(frames),
                                      "after_reload": {"frame": s0.frame, "elapsed_seconds": s0.elapsed_seconds},
                                      "after_batch": {"frame": s1.frame, "elapsed_seconds": s1.elapsed_seconds}})
            V.log(f"diag done {route} fog{fog} {a.session}: {sec:.0f} s; elapsed after reload {s0.elapsed_seconds:.3f}")
        status(a.session, "done", f"{len(todo)} batches rendered")
    except Exception as e:  # noqa: BLE001
        traceback.print_exc(); status(a.session, "FAILED", f"{type(e).__name__}: {e}"); raise
    finally:
        PL.server_stop(P, port); lk.close()


def grey(p):
    from PIL import Image
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0 @ np.array([0.299, 0.587, 0.114])


def cmp(da, db):
    full, road, sky, sgn = [], [], [], []
    same = 0
    for p in sorted(da.glob("[0-9][0-9][0-9].png")):
        a, b = grey(p), grey(db / p.name)
        d = a - b
        full.append(np.abs(d).mean()); road.append(np.abs(d[360:]).mean()); sky.append(np.abs(d[:240]).mean()); sgn.append(d[360:].mean())
        same += int(p.read_bytes() == (db / p.name).read_bytes())
    q = lambda v: float(np.quantile(v, 0.95))  # noqa: E731
    return {"n": len(full), "p95_full_LG3": q(full), "LG3_pass": q(full) <= 1e-3, "p95_road_rows360": q(road), "max_road_rows360": float(np.max(road)),
            "p95_sky_rows0_240": q(sky), "mean_signed_road": float(np.mean(sgn)), "byte_identical_frames": same}


def cmd_check(a):
    rows, el = [], []
    for route, town in ROUTES:
        for fog in (0, 60):
            na, nb = bdir(route, fog, "A"), bdir(route, fog, "B")
            pairs = {"new_A_vs_new_B": (na, nb), "new_A_vs_orig_A": (na, ORIG / route / f"fog{fog:02d}/session_A"),
                     "new_B_vs_orig_B": (nb, ORIG / route / f"fog{fog:02d}/session_B"), "orig_A_vs_orig_B": (ORIG / route / f"fog{fog:02d}/session_A", ORIG / route / f"fog{fog:02d}/session_B")}
            for nm, (x, y) in pairs.items():
                if V.done(x) and V.done(y):
                    rows.append({"route": route, "fog": fog, "pair": nm, **cmp(x, y)})
        for s in "AB":
            for fog in FOGS[s]:
                if V.done(bdir(route, fog, s)):
                    m = V.read_json(bdir(route, fog, s) / "DONE")
                    el.append({"route": route, "session": s, "fog": fog, "elapsed_after_reload": m["after_reload"]["elapsed_seconds"],
                               "frame_after_reload": m["after_reload"]["frame"], "elapsed_after_batch": m["after_batch"]["elapsed_seconds"], "seconds": m["seconds"]})
    D, E = pd.DataFrame(rows), pd.DataFrame(el)
    an = OUT / "analysis"; an.mkdir(parents=True, exist_ok=True)
    D.to_csv(an / "diag_pixel_comparisons.csv", index=False); E.to_csv(an / "diag_elapsed.csv", index=False)
    nn = D[D.pair == "new_A_vs_new_B"]
    res = {"utc": V.now(), "pairs_new_A_vs_new_B": int(len(nn)), "LG3_pass_new": int(nn.LG3_pass.sum()),
           "all_new_pairs_pass": bool(len(nn) == 8 and nn.LG3_pass.all()),
           "elapsed_after_reload_range": [float(E.elapsed_after_reload.min()), float(E.elapsed_after_reload.max())] if len(E) else None,
           "note": "diagnostic only; original v2.1 acquisition and frozen protocol untouched; no inference"}
    V.write_json(an / "diag_summary.json", res)
    pd.set_option("display.width", 250)
    print(D.round(6).to_string(index=False)); print(E.to_string(index=False)); print(res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["worker", "check"])
    ap.add_argument("--session", choices=["A", "B"])
    ap.add_argument("--gpu", type=int)
    a = ap.parse_args()
    {"worker": cmd_worker, "check": cmd_check}[a.cmd](a)
