"""M1 v2.1a-Lane re-acquisition (amendment results_continuation/m1v2_1a_lane/protocol/M1V2_1A_LANE_AMENDMENT.json,
approved 2026-11-20). Identical to continuation/m1v2_1/lane_v21.py (same 28 routes, 7 fogs, session B repeat at fog 0/60,
same worker layout A1 / B->A2, same frozen carla_r2.run_batch2 render, same L-G2 / L-G3-pixel code and thresholds) except:

  * world re-initialisation before EVERY batch (amendment A1/A2):
        current world -> synchronous, fixed_delta 0.05        (so no async wall-clock sim time accrues during the load)
        client.load_world(town, reset_settings=False)          (new episode, inherits synchronous settings)
        assert synchronous_mode and fixed_delta == 0.05, record snapshot (frame, elapsed_seconds)
    then carla_r2.run_batch2 unchanged (its sync() finds the town loaded and does not reload).
  * S-INIT gate (amendment A3): before ANY batch renders, the elapsed sim time after re-init must equal the reference
    E_ref (set by the first probe re-init of the run, state/init_reference.json) within 0.10 s. Probe: 2 re-inits per
    worker server before rendering. A violation stops the worker before the batch renders (never excluded silently).
  * outputs only under results_continuation/m1v2_1a_lane; v2.1 renders are read-only and never read by the checks.

  preflight : CPU. amendment + code sha256 vs frozen_sha256.json; r2 protocol/code sha (V.verify_frozen); v2.1 route
              manifest byte-identical to the frozen v2.1 one; v2.1 preservation manifest present.
  worker    : GPU. --worker A1 (gpu 0) / --worker B (gpu 1, then fresh server A2). Project GPU lock + idle wait.
  check     : CPU. L-G2, L-G3 pixel (p95 mean |dGrey| <= 1e-3 at fog 0/60, A vs B), S-INIT summary, duplicate check,
              provisional L-G6 / stopping-rule evaluation (label-flip part of L-G3 needs inference: NOT run here).
No model inference anywhere in this module.
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.home() / "Do_with_collected_data/scdf/continuation/m1v2_1"))
import v21_common as V  # noqa: E402

FOGS = [0, 15, 30, 45, 60, 75, 90]
REPEAT = [0, 60]
OUT = V.REPO / "results_continuation/m1v2_1a_lane"
PROTDIR = OUT / "protocol"
FROZEN = OUT / "frozen"
STATE = OUT / "state"
V21 = V.LANE_OUT                                   # original v2.1 acquisition (read-only, preserved, excluded)
PORTS = {"A1": 2570, "B": 2580, "A2": 2590}
DT = 0.05
INIT_TOL_S = 0.10
N_PROBE = 2
CLIENT_TIMEOUT_S = 600.0
CODE_FILES = ["lane_v21a.py", "run_lane_v21a.sh"]
AMEND = "M1V2_1A_LANE_AMENDMENT.json"


def bdir(route, fog, session):
    return OUT / "renders" / route / f"fog{fog:02d}" / f"session_{session}"


# ------------------------------------------------------------------ preflight
def cmd_preflight(a):
    here = Path(__file__).resolve().parent
    fz = V.read_json(PROTDIR / "frozen_sha256.json")
    am = V.read_json(PROTDIR / AMEND)
    v21m = V21 / "frozen" / "route_manifest.csv"
    checks = {
        "amendment_sha_ok": V.sha(PROTDIR / AMEND) == fz[AMEND],
        "amendment_status_frozen": am.get("status") == "FROZEN",
        "code_sha_ok": {f: V.sha(here / f) == am["code_sha256"][f] for f in CODE_FILES},
        "r2_protocol_and_code": V.verify_frozen(),
        "v21_manifest_sha_ok": V.sha(v21m) == am["inputs"]["v21_route_manifest_sha256"],
        "v21_preflight_manifest_sha_ok": V.read_json(V21 / "frozen/preflight.json")["manifest_sha256"] == am["inputs"]["v21_route_manifest_sha256"],
        "v21_preservation_manifest_present": (OUT / "evidence/v21_preservation_manifest.json").exists(),
        "lane_protocol_sha_ok": V.sha(V.PROT / "M1V2_1_LANE_PROTOCOL.json") == am["inputs"]["lane_protocol_sha256"],
    }
    M = pd.read_csv(v21m)
    checks.update({"routes": int(len(M)), "n_confirmatory": int((M.analysis_role == "confirmatory").sum()),
                   "n_descriptive": int((M.analysis_role == "descriptive").sum()), "n_calibration": int((M.analysis_role == "calibration").sum())})
    ok = (checks["amendment_sha_ok"] and checks["amendment_status_frozen"] and all(checks["code_sha_ok"].values())
          and checks["r2_protocol_and_code"]["ok"] and checks["v21_manifest_sha_ok"] and checks["v21_preflight_manifest_sha_ok"]
          and checks["v21_preservation_manifest_present"] and checks["lane_protocol_sha_ok"]
          and checks["routes"] == 28 and checks["n_confirmatory"] == 22 and checks["n_descriptive"] == 4 and checks["n_calibration"] == 2)
    FROZEN.mkdir(parents=True, exist_ok=True); STATE.mkdir(parents=True, exist_ok=True)
    mp = FROZEN / "route_manifest.csv"
    if ok and not mp.exists():
        mp.write_bytes(v21m.read_bytes())
    if mp.exists():
        checks["manifest_copy_identical"] = V.sha(mp) == am["inputs"]["v21_route_manifest_sha256"]
        ok = ok and checks["manifest_copy_identical"]
    V.write_json(STATE / f"preflight_{int(time.time())}.json", {"utc": V.now(), "ok": ok, "checks": checks})
    V.log("preflight", "OK" if ok else "FAILED", checks)
    sys.exit(0 if ok else 2)


# ------------------------------------------------------------------ worker
def jobs_for(server):
    M = pd.read_csv(FROZEN / "route_manifest.csv")
    out = []
    for r in M.itertuples():
        if server in ("A1", "B"):
            for fog in REPEAT:
                out.append((r.route, r.town, fog, "A" if server == "A1" else "B"))
        if (server == "A1" and r.half == 1) or (server == "A2" and r.half == 2):
            for fog in FOGS:
                if fog not in REPEAT:
                    out.append((r.route, r.town, fog, "A"))
    return sorted(out, key=lambda j: (j[1], j[0], j[2]))


def status(server, stage, detail, extra=None):
    STATE.mkdir(parents=True, exist_ok=True)
    V.write_json(STATE / f"status_{server}.json", {"utc": V.now(), "server": server, "stage": stage, "detail": detail, "pid": os.getpid(), **(extra or {})})
    allst = {p.stem.replace("status_", ""): V.read_json(p) for p in sorted(STATE.glob("status_*.json"))}
    n_done = sum(1 for _ in (OUT / "renders").glob("*/fog*/session_*/DONE")) if (OUT / "renders").exists() else 0
    V.write_json(OUT / "STATUS.json", {"utc": V.now(), "stage": "rendering", "batches_done": n_done, "batches_total": 252, "workers": allst})


def reinit(c, town):
    """Amendment A1/A2: synchronous fresh episode. Returns (world, snapshot record)."""
    w = c.get_world()
    s = w.get_settings(); s.synchronous_mode, s.fixed_delta_seconds = True, DT
    w.apply_settings(s)
    w = c.load_world(town, reset_settings=False)
    st = w.get_settings()
    snap = w.get_snapshot().timestamp
    rec = {"town": town, "frame": int(snap.frame), "elapsed_seconds": float(snap.elapsed_seconds),
           "synchronous_mode": bool(st.synchronous_mode), "fixed_delta_seconds": st.fixed_delta_seconds,
           "map": w.get_map().name}
    if not (st.synchronous_mode and st.fixed_delta_seconds is not None and abs(st.fixed_delta_seconds - DT) < 1e-9 and w.get_map().name.endswith(town)):
        raise RuntimeError(f"S-INIT: world not synchronous/dt {DT}/{town} after reload: {rec}")
    return w, rec


def init_gate(rec, server, where):
    """S-INIT: elapsed after re-init within INIT_TOL_S of the run reference (first probe re-init writes it, O_EXCL)."""
    ref_p = STATE / "init_reference.json"
    try:
        fd = os.open(ref_p, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        with os.fdopen(fd, "w") as fh:
            json.dump({"utc": V.now(), "server": server, "where": where, **rec}, fh, indent=1)
    except FileExistsError:
        pass
    ref = V.read_json(ref_p)
    d = abs(rec["elapsed_seconds"] - ref["elapsed_seconds"])
    ok = d <= INIT_TOL_S + 1e-9
    with open(STATE / "init_log.csv", "a") as fh:
        if fh.tell() == 0:
            fh.write("utc,server,where,town,frame,elapsed_seconds,ref_elapsed_seconds,abs_diff_s,ok\n")
        fh.write(f"{V.now()},{server},{where},{rec['town']},{rec['frame']},{rec['elapsed_seconds']:.6f},{ref['elapsed_seconds']:.6f},{d:.6f},{ok}\n")
    if not ok:
        raise RuntimeError(f"S-INIT FAIL at {where} ({server}): elapsed {rec['elapsed_seconds']:.4f} vs ref {ref['elapsed_seconds']:.4f} "
                           f"(|d| {d:.4f} > {INIT_TOL_S} s); stopping before rendering")
    return d


class InitGateError(RuntimeError):
    pass


def render_server(server, gpu):
    import carla_r2 as CR
    from continuation.m1 import lane_pilot as LP
    from continuation.m1lane import pipeline as PL

    class P:
        state = STATE
    todo = [j for j in jobs_for(server) if not V.done(bdir(j[0], j[2], j[3]))]
    V.log(f"server {server}: {len(todo)} of {len(jobs_for(server))} batches to render on gpu {gpu}")
    if not todo:
        status(server, "done", "nothing left"); return
    port = PORTS[server]
    routes = {}

    def start():
        PL.server_start(P, port, gpu, OUT / "logs" / f"carla_{server}_{port}.log")
        c = CR.client(port); c.set_timeout(CLIENT_TIMEOUT_S)
        return c
    c = start()
    try:
        # S-INIT probe: N_PROBE re-inits of the first town before any rendering on this server
        for k in range(N_PROBE):
            _, rec = reinit(c, todo[0][1])
            try:
                d = init_gate(rec, server, f"probe{k + 1}")
            except RuntimeError as e:
                raise InitGateError(str(e)) from None
            V.log(f"S-INIT probe {k + 1} {server}: {rec} |d| {d:.4f}")
        for i, (route, town, fog, sess) in enumerate(todo):
            if route not in routes:
                routes[route] = pd.read_csv(V.C2.OUT2 / "lane_design/routes" / f"{route}_route.csv")
            frames = [(f"{k:03d}", LP.pose_frame(routes[route].iloc[k])) for k in V.C2.C1.LANE_POSES]
            d = bdir(route, fog, sess)
            if V.done(d):
                continue
            d.parent.mkdir(parents=True, exist_ok=True)
            status(server, "rendering", f"{route} fog{fog} session {sess} ({i + 1}/{len(todo)}) on gpu {gpu}")
            for attempt in (1, 2):
                part = d.with_name(d.name + ".partial")
                if part.exists():
                    part.rename(part.with_name(part.name + f".stale{int(time.time())}"))
                try:
                    _, rec = reinit(c, town)
                    try:
                        dd = init_gate(rec, server, f"{route}/fog{fog}/{sess}/attempt{attempt}")
                    except RuntimeError as e:
                        raise InitGateError(str(e)) from None
                    sec = CR.run_batch2(c, town, frames, part, fog, with_seg=False)
                    s1 = c.get_world().get_snapshot().timestamp
                    break
                except InitGateError:
                    raise                                   # never retried: a gate failure stops the worker
                except Exception as e:  # noqa: BLE001
                    V.log(f"ERROR {route} fog{fog} session {sess} attempt {attempt}: {type(e).__name__}: {e}")
                    traceback.print_exc()
                    if attempt == 2:
                        raise
                    PL.server_stop(P, port); c = start()
            part.rename(d)
            V.write_json(d / "DONE", {"utc": V.now(), "gpu": gpu, "server": server, "session": sess, "seconds": round(sec, 1),
                                      "frames": len(frames), "attempt": attempt, "after_reinit": rec, "init_abs_diff_s": dd,
                                      "after_batch": {"frame": int(s1.frame), "elapsed_seconds": float(s1.elapsed_seconds)}})
            V.log(f"done {route} fog{fog} session {sess} [{server}]: {len(frames)} frames, {sec:.0f} s, elapsed after re-init {rec['elapsed_seconds']:.4f}")
    finally:
        PL.server_stop(P, port)


def cmd_worker(a):
    STATE.mkdir(parents=True, exist_ok=True); (OUT / "logs").mkdir(parents=True, exist_ok=True)
    servers = ["A1"] if a.worker == "A1" else ["B", "A2"]
    lk = V.acquire_gpu(a.gpu, f"lane21a-{a.worker}", lambda st, de: status(servers[0], st, de))
    V.log(f"worker {a.worker}: gpu {a.gpu} locked and idle; other apps on GPUs:\n{V.gpu_apps()}")
    try:
        for s in servers:
            render_server(s, a.gpu)
            status(s, "done", f"all batches of server {s} rendered")
    except Exception as e:  # noqa: BLE001
        status(servers[0], "FAILED", f"{type(e).__name__}: {e}")
        raise
    finally:
        lk.close()


# ------------------------------------------------------------------ checks (CPU, v2.1a outputs only)
def grey(p):
    from PIL import Image
    x = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
    return x @ np.array([0.299, 0.587, 0.114])


def cmd_check(a):
    from continuation.lane_eval import geometry as G
    from continuation.m1 import lane_pilot as LP
    M = pd.read_csv(FROZEN / "route_manifest.csv")
    comp, pix, init = [], [], []
    for r in M.itertuples():
        route = pd.read_csv(V.C2.OUT2 / "lane_design/routes" / f"{r.route}_route.csv")
        want = {f"{k:03d}": G.world_to_camera(LP.pose_frame(route.iloc[k]))[1] for k in V.C2.C1.LANE_POSES}
        for fog in FOGS:
            for sess in (["A", "B"] if fog in REPEAT else ["A"]):
                d = bdir(r.route, fog, sess)
                rec = {"route": r.route, "fog": fog, "session": sess, "done": V.done(d)}
                if rec["done"]:
                    fr = pd.read_csv(d / "frames_rendered.csv")
                    pngs = sorted(p.stem for p in d.glob("[0-9][0-9][0-9].png"))
                    dev = [float(np.linalg.norm(np.array([x.cam_x, x.cam_y, x.cam_z]) - want[f"{int(x.name):03d}"])) for x in fr.itertuples()]
                    rec.update({"frames": len(fr), "pngs": len(pngs), "max_cam_dev_m": max(dev) if dev else None,
                                "ok": bool(len(fr) == 50 and len(pngs) == 50 and max(dev) < 0.01)})
                    m = V.read_json(d / "DONE")
                    init.append({"route": r.route, "town": r.town, "fog": fog, "session": sess, "server": m["server"], "attempt": m["attempt"],
                                 "elapsed_after_reinit": m["after_reinit"]["elapsed_seconds"], "frame_after_reinit": m["after_reinit"]["frame"],
                                 "init_abs_diff_s": m["init_abs_diff_s"], "first_render_frame_offset": int(fr.frame.min()) - m["after_reinit"]["frame"]})
                comp.append(rec)
        for fog in REPEAT:
            da, db = bdir(r.route, fog, "A"), bdir(r.route, fog, "B")
            if V.done(da) and V.done(db):
                v, road, sky = [], [], []
                for p in sorted(da.glob("[0-9][0-9][0-9].png")):
                    dg = grey(p) - grey(db / p.name)
                    v.append(float(np.abs(dg).mean())); road.append(float(np.abs(dg[360:]).mean())); sky.append(float(np.abs(dg[:240]).mean()))
                pix.append({"route": r.route, "town": r.town, "analysis_role": r.analysis_role, "fog": fog,
                            "p95_mean_abs_dgrey": float(np.quantile(v, 0.95)), "pass": bool(np.quantile(v, 0.95) <= 1e-3),
                            "p95_road_rows360": float(np.quantile(road, 0.95)), "p95_sky_rows0_240": float(np.quantile(sky, 0.95))})
    Cm, Px, In = pd.DataFrame(comp), pd.DataFrame(pix), pd.DataFrame(init)
    an = OUT / "analysis"; an.mkdir(parents=True, exist_ok=True)
    Cm.to_csv(an / "LG2_completeness.csv", index=False); Px.to_csv(an / "LG3_pixel.csv", index=False); In.to_csv(an / "SINIT_batches.csv", index=False)
    # duplicates / stray dirs: every session dir must be one of the 252 planned batches; .partial*/stale dirs are listed
    planned = {str(bdir(r.route, f, s).relative_to(OUT)) for r in M.itertuples() for f in FOGS for s in (["A", "B"] if f in REPEAT else ["A"])}
    found = {str(p.parent.relative_to(OUT)) for p in (OUT / "renders").glob("*/fog*/session_*/DONE")}
    stray = sorted(str(p.relative_to(OUT)) for p in (OUT / "renders").glob("*/fog*/session_*") if p.name not in ("session_A", "session_B"))
    route_pass = Px.groupby("route")["pass"].all() if len(Px) else pd.Series(dtype=bool)
    fail_routes = sorted(route_pass[~route_pass].index)
    prim = M[M.analysis_role == "confirmatory"]
    prim_ok = prim[prim.route.isin(route_pass[route_pass].index)]
    res = {"utc": V.now(), "batches_done": int(Cm.done.sum()), "batches_total": len(Cm),
           "LG2_pass": bool(Cm.done.all() and Cm.ok.fillna(False).all()), "LG2_failures": Cm[Cm.done & ~Cm.ok.fillna(False)].to_dict("records"),
           "duplicates_or_unplanned": sorted(found - planned), "missing": sorted(planned - found), "stale_partial_dirs": stray,
           "SINIT": {"batches": int(len(In)), "max_abs_diff_s": float(In.init_abs_diff_s.max()) if len(In) else None,
                     "elapsed_range": [float(In.elapsed_after_reinit.min()), float(In.elapsed_after_reinit.max())] if len(In) else None,
                     "first_render_frame_offset_unique": sorted(In.first_render_frame_offset.unique().tolist()) if len(In) else None,
                     "pass": bool(len(In) == 252 and In.init_abs_diff_s.max() <= INIT_TOL_S + 1e-9)},
           "LG3_pixel_pairs": int(len(Px)), "LG3_pixel_pairs_pass": int(Px["pass"].sum()) if len(Px) else 0,
           "LG3_pixel_routes_failing": fail_routes,
           "LG3_pixel_fail_share": float(len(fail_routes) / len(route_pass)) if len(route_pass) else None,
           "stopping_rule_gt25pct_fail_triggered_pixel_only": bool(len(route_pass) and len(fail_routes) / len(route_pass) > 0.25),
           "LG6_provisional_pixel_only": {"primary_routes_remaining": int(len(prim_ok)), "towns": int(prim_ok.town.nunique()),
                                          "met": bool(len(prim_ok) >= 12 and prim_ok.town.nunique() >= 4)},
           "note": "PROVISIONAL: L-G3 also requires per-model label flips <= 1 % of eligible cells and <= 5 % of failure cells "
                   "(needs inference on session A/B fog 0/60; not run, awaiting approval). L-G4/L-G5 need inference as well."}
    V.write_json(an / "acquisition_checks.json", res)
    V.log(res)
    sys.exit(0 if (res["LG2_pass"] and not res["duplicates_or_unplanned"] and not res["missing"] and res["SINIT"]["pass"]) else 3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["preflight", "worker", "check"])
    ap.add_argument("--worker", choices=["A1", "B"])
    ap.add_argument("--gpu", type=int)
    a = ap.parse_args()
    {"preflight": cmd_preflight, "worker": cmd_worker, "check": cmd_check}[a.cmd](a)
