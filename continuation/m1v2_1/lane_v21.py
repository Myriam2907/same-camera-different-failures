"""M1 v2.1-Lane acquisition (frozen protocol results_continuation/m1v2_r2/protocols/M1V2_1_LANE_PROTOCOL.json).

  preflight : CPU. Verifies protocol + r2 code sha256, the lane route manifest (selection.csv sha vs the frozen r2 diag
              plan, route CSV sha256), the 37/37 G1 results, and the 22 primary / 4 descriptive / 2 calibration split.
              Writes LANE_OUT/frozen/route_manifest.csv + preflight.json once; on resume re-verifies byte-identity.
  worker    : GPU. --worker A1 (gpu 0): session A fog 0/60 for all 28 routes + session A other fogs for route half 1.
              --worker B (gpu 1): session B fog 0/60 for all routes, then a fresh server (A2) renders session A other fogs
              for route half 2. Session-A/B pairs at fog 0/60 are therefore always different servers on different GPUs.
              Each worker takes an exclusive project GPU lock, waits for the GPU to be idle (3 checks), never touches
              other users' processes. Batch-level resume: DONE marker; a leftover .partial is renamed .stale<ts>, never
              deleted. One retry per batch with a server restart; a second failure stops the worker (L-G2 stop rule).
  check     : CPU. L-G2 completeness (every batch, 50 frames, camera pose < 1 cm of the frozen pose) and the pixel part of
              L-G3 (session A vs B, fog 0/60, p95 of mean |dGrey| <= 1e-3). Label-flip part of L-G3 needs inference (not run).
Batch = route x fog x session, 50 poses (C1.LANE_POSES, 1 m spacing), frozen P1 rig + role_name=hero (carla_r2.run_batch2).
"""
import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v21_common as V  # noqa: E402

FOGS = [0, 15, 30, 45, 60, 75, 90]
REPEAT = [0, 60]
OUT = V.LANE_OUT
FROZEN = OUT / "frozen"
STATE = OUT / "state"
PORTS = {"A1": 2270, "B": 2280, "A2": 2290}


def bdir(route, fog, session):
    return OUT / "renders" / route / f"fog{fog:02d}" / f"session_{session}"


# ------------------------------------------------------------------ preflight
def build_manifest():
    C = V.C2
    prot = V.read_json(V.PROT / "M1V2_1_LANE_PROTOCOL.json")
    plan = V.read_json(C.FROZEN2 / "diag_plan.json")
    ld = C.OUT2 / "lane_design"
    ev = prot["routes"]["evaluation"]; cal = prot["routes"]["calibration"]; prim = set(prot["routes"]["primary_analysis_routes"])
    g1 = pd.read_csv(C.AN2 / "lane_g1_routes.csv")
    rows = []
    for r in ev + cal:
        role = "calibration" if r in cal else ("confirmatory" if r["route"] in prim else "descriptive")
        p = ld / "routes" / f"{r['route']}_route.csv"
        rows.append({"route": r["route"], "analysis_role": role, "tier": r["tier"], "town": r["town"],
                     "inband_far_cells_21_30": r.get("inband_far_cells_21_30"), "route_csv_sha256": V.sha(p),
                     "route_rows": int(len(pd.read_csv(p)))})
    M = pd.DataFrame(rows).sort_values(["town", "route"]).reset_index(drop=True)
    M["half"] = [1 if i < len(M) / 2 else 2 for i in range(len(M))]
    checks = {
        "protocol_and_code_sha": V.verify_frozen(),
        "selection_sha_matches_diag_plan": V.sha(ld / "selection.csv") == plan["inputs"]["lane_selection"],
        "lane_summary_sha_matches_diag_plan": V.sha(ld / "summary.json") == plan["inputs"]["lane_summary"],
        "g1_all_37_pass": bool(len(g1) == 37 and (g1.G1 == "PASS").all()),
        "g1_p95_max": float(g1[["p95_fog0", "p95_fog60"]].max().max()),
        "n_confirmatory": int((M.analysis_role == "confirmatory").sum()),
        "n_descriptive": int((M.analysis_role == "descriptive").sum()),
        "n_calibration": int((M.analysis_role == "calibration").sum()),
        "descriptive_routes": list(M[M.analysis_role == "descriptive"].route),
        "confirmatory_inband_ge10": bool((M[M.analysis_role == "confirmatory"].inband_far_cells_21_30 >= 10).all()),
        "descriptive_inband_lt10": bool((M[M.analysis_role == "descriptive"].inband_far_cells_21_30 < 10).all()),
        "route_rows_cover_poses": bool((M.route_rows > max(V.C2.C1.LANE_POSES)).all()),
        "renders_planned": int(len(M) * 50 * (len(FOGS) + len(REPEAT))),
    }
    ok = (checks["protocol_and_code_sha"]["ok"] and checks["selection_sha_matches_diag_plan"] and checks["lane_summary_sha_matches_diag_plan"]
          and checks["g1_all_37_pass"] and checks["n_confirmatory"] == 22 and checks["n_descriptive"] == 4 and checks["n_calibration"] == 2
          and checks["confirmatory_inband_ge10"] and checks["descriptive_inband_lt10"] and checks["route_rows_cover_poses"]
          and checks["renders_planned"] == prot["budget"]["renders"])
    return M, checks, ok


def cmd_preflight(a):
    M, checks, ok = build_manifest()
    FROZEN.mkdir(parents=True, exist_ok=True)
    mp = FROZEN / "route_manifest.csv"
    if mp.exists():
        old = pd.read_csv(mp)
        same = old[["route", "analysis_role", "route_csv_sha256", "half"]].equals(M[["route", "analysis_role", "route_csv_sha256", "half"]])
        checks["manifest_unchanged_since_first_preflight"] = bool(same)
        ok = ok and same
        V.write_json(STATE / f"preflight_resume_{int(time.time())}.json", {"utc": V.now(), "ok": ok, "checks": checks})
    elif not ok:
        STATE.mkdir(parents=True, exist_ok=True)
        V.write_json(STATE / f"preflight_failed_{int(time.time())}.json", {"utc": V.now(), "checks": checks})
    else:
        M.to_csv(mp, index=False)
        V.write_json(FROZEN / "preflight.json", {"utc": V.now(), "ok": ok, "checks": checks,
                                                 "manifest_sha256": V.sha(mp), "protocol_sha256": V.sha(V.PROT / "M1V2_1_LANE_PROTOCOL.json")})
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
    rec = {"utc": V.now(), "server": server, "stage": stage, "detail": detail, "pid": os.getpid(), **(extra or {})}
    V.write_json(STATE / f"status_{server}.json", rec)
    allst = {p.stem.replace("status_", ""): V.read_json(p) for p in sorted(STATE.glob("status_*.json"))}
    n_done = sum(1 for _ in (OUT / "renders").glob("*/fog*/session_*/DONE")) if (OUT / "renders").exists() else 0
    V.write_json(OUT / "STATUS.json", {"utc": V.now(), "batches_done": n_done, "batches_total": 252, "workers": allst})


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
        return CR.client(port)
    c = start()
    try:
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
                    sec = CR.run_batch2(c, town, frames, part, fog, with_seg=False)
                    break
                except Exception as e:  # noqa: BLE001
                    V.log(f"ERROR {route} fog{fog} session {sess} attempt {attempt}: {type(e).__name__}: {e}")
                    traceback.print_exc()
                    if attempt == 2:
                        raise
                    PL.server_stop(P, port); c = start()
            part.rename(d)
            V.write_json(d / "DONE", {"utc": V.now(), "gpu": gpu, "server": server, "session": sess, "seconds": round(sec, 1),
                                      "frames": len(frames), "attempt": attempt})
            V.log(f"done {route} fog{fog} session {sess} [{server}]: {len(frames)} frames, {sec:.0f} s")
    finally:
        PL.server_stop(P, port)


def cmd_worker(a):
    STATE.mkdir(parents=True, exist_ok=True)
    servers = ["A1"] if a.worker == "A1" else ["B", "A2"]
    lk = V.acquire_gpu(a.gpu, f"lane-{a.worker}", lambda st, de: status(servers[0], st, de))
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


# ------------------------------------------------------------------ checks (CPU)
def grey(p):
    from PIL import Image
    x = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
    return x @ np.array([0.299, 0.587, 0.114])


def cmd_check(a):
    from continuation.lane_eval import geometry as G
    from continuation.m1 import lane_pilot as LP
    M = pd.read_csv(FROZEN / "route_manifest.csv")
    comp, pix = [], []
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
                comp.append(rec)
        for fog in REPEAT:
            da, db = bdir(r.route, fog, "A"), bdir(r.route, fog, "B")
            if V.done(da) and V.done(db):
                v = [float(np.abs(grey(p) - grey(db / p.name)).mean()) for p in sorted(da.glob("[0-9][0-9][0-9].png"))]
                pix.append({"route": r.route, "analysis_role": r.analysis_role, "fog": fog, "p95_mean_abs_dgrey": float(np.quantile(v, 0.95)),
                            "pass": bool(np.quantile(v, 0.95) <= 1e-3)})
    Cm, Px = pd.DataFrame(comp), pd.DataFrame(pix)
    an = OUT / "analysis"; an.mkdir(parents=True, exist_ok=True)
    Cm.to_csv(an / "LG2_completeness.csv", index=False); Px.to_csv(an / "LG3_pixel.csv", index=False)
    res = {"utc": V.now(), "batches_done": int(Cm.done.sum()), "batches_total": len(Cm),
           "LG2_pass": bool(Cm.done.all() and Cm.ok.fillna(False).all()), "LG2_failures": Cm[Cm.done & ~Cm.ok.fillna(False)].to_dict("records"),
           "LG3_pixel_routes_failing": sorted(set(Px[~Px["pass"]].route)) if len(Px) else [],
           "LG3_pixel_fail_share": float(Px.groupby("route")["pass"].all().eq(False).mean()) if len(Px) else None,
           "note": "L-G3 label-flip part and L-G4/L-G5 require model inference, which is not part of this approved acquisition run"}
    V.write_json(an / "acquisition_checks.json", res)
    V.log(res)
    sys.exit(0 if res["LG2_pass"] else 3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["preflight", "worker", "check"])
    ap.add_argument("--worker", choices=["A1", "B"])
    ap.add_argument("--gpu", type=int)
    a = ap.parse_args()
    {"preflight": cmd_preflight, "worker": cmd_worker, "check": cmd_check}[a.cmd](a)
