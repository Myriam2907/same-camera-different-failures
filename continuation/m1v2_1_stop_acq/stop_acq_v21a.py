"""M1 v2.1-STOP detector-stage ACQUISITION (approved 2026-11-21) with render amendment v2.1a-S (approved 2026-11-21:
"Reload every batch"). Frozen protocol results_continuation/m1v2_r2/protocols/M1V2_1_STOP_PROTOCOL.json:
  encounters : ONLY the frozen 16-encounter list (results_continuation/m1v2_1_stop_screen/frozen/encounter_list.json,
               sha256 checked against encounter_list_sha256.json)
  poses      : 30 evenly spaced over the eligible 8-60 m poses of each encounter's frozen GT (same linspace rule as the
               frozen r1/r2 GT procedure carla_r2.gt_rows, with 30 instead of the screening 20)
  fogs       : session A 0/15/30/45/60/75/90; session B repeat 0/60
  render     : frozen carla_r2.run_batch2 (P1, hero rig, ClearNoon + fog, large-map streaming) unchanged, preceded by the
               amendment re-initialisation before EVERY batch (as Lane v2.1a): world -> synchronous dt 0.05,
               client.load_world(town, reset_settings=False); S-INIT gate: elapsed sim time after re-init within 0.10 s of
               the per-town reference (first probe re-init of that town in this run); violation stops the worker.
No detector is run in this module. Outputs only under results_continuation/m1v2_1_stop_acq.

  preflight : CPU. Encounter-list / protocol / r2-code sha; builds frozen/acq_frames.csv + acq_other_signs.csv ONCE.
  worker    : GPU. --worker A1 (gpu 0: fog 0/60 session A for all units + other fogs of half 1) /
              --worker B (gpu 1: fog 0/60 session B, then fresh server A2: other fogs of half 2).
  check     : CPU. completeness, camera pose (< 1 cm), S-INIT summary, SG1 pixel A-vs-B (informational).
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

C = V.C2
FOGS = [0, 15, 30, 45, 60, 75, 90]
REPEAT = [0, 60]
N_POSES = 30
OUT = V.REPO / "results_continuation/m1v2_1_stop_acq"
PROTDIR = OUT / "protocol"
FROZEN = OUT / "frozen"
STATE = OUT / "state"
SCREEN = V.STOP_OUT
R1D2 = V.REPO / "results_continuation/m1v2_r1/frozen_r1/d2"
PORTS = {"A1": 2670, "B": 2680, "A2": 2690}
DT = 0.05
INIT_TOL_S = 0.10
N_PROBE = 2
CLIENT_TIMEOUT_S = 900.0
CODE_FILES = ["stop_acq_v21a.py", "run_stop_acq.sh"]
AMEND = "M1V2_1A_STOP_ACQ_AMENDMENT.json"


def bdir(unit, fog, session):
    return OUT / "renders" / unit / f"fog{fog:02d}" / f"session_{session}"


# ------------------------------------------------------------------ preflight
def sources(unit):
    """(route csv, gt df [pose, distance_m, gt box, eligible], other-signs df) from the frozen GT of this encounter."""
    v21 = SCREEN / "frozen/gt" / unit
    if (v21 / "DONE").exists():
        return v21 / "route.csv", pd.read_csv(v21 / "stop_gt.csv"), pd.read_csv(v21 / "stop_other_signs.csv"), "v2.1 screen GT"
    if unit.startswith("D2_"):
        g = pd.read_csv(R1D2 / "stop_gt.csv"); o = pd.read_csv(R1D2 / "stop_other_signs.csv")
        return R1D2 / "routes" / f"{unit}_route.csv", g[g.unit == unit], o[o.unit == unit], "r1 D2 GT (P3)"
    g = pd.read_csv(C.FROZEN2 / "stop/stop_gt.csv"); o = pd.read_csv(C.FROZEN2 / "stop/stop_other_signs.csv")
    return C.FROZEN2 / "stop/routes" / f"{unit}_route.csv", g[g.unit == unit], o[o.unit == unit], "r2 GT"


def cmd_preflight(a):
    here = Path(__file__).resolve().parent
    fz = V.read_json(PROTDIR / "frozen_sha256.json")
    am = V.read_json(PROTDIR / AMEND)
    el = SCREEN / "frozen/encounter_list.json"
    E = V.read_json(el)
    checks = {"amendment_sha_ok": V.sha(PROTDIR / AMEND) == fz[AMEND], "amendment_status_frozen": am.get("status") == "FROZEN",
              "code_sha_ok": {f: V.sha(here / f) == am["code_sha256"][f] for f in CODE_FILES},
              "encounter_list_sha_ok": V.sha(el) == V.read_json(SCREEN / "frozen/encounter_list_sha256.json")["encounter_list.json"]
              == am["inputs"]["encounter_list_sha256"],
              "stop_protocol_sha_ok": V.sha(V.PROT / "M1V2_1_STOP_PROTOCOL.json") == am["inputs"]["stop_protocol_sha256"],
              "r2_protocol_and_code": V.verify_frozen(), "n_encounters": len(E["encounters"]),
              "stop_reason": E["stop_reason"]}
    ok = (checks["amendment_sha_ok"] and checks["amendment_status_frozen"] and all(checks["code_sha_ok"].values())
          and checks["encounter_list_sha_ok"] and checks["stop_protocol_sha_ok"] and checks["r2_protocol_and_code"]["ok"]
          and checks["n_encounters"] == 16)
    FROZEN.mkdir(parents=True, exist_ok=True); STATE.mkdir(parents=True, exist_ok=True)
    fp, op = FROZEN / "acq_frames.csv", FROZEN / "acq_other_signs.csv"
    if ok and not fp.exists():
        fr, ot, per = [], [], {}
        for half_i, e in enumerate(sorted(E["encounters"], key=lambda e: (e["town"], e["unit"]))):
            rp, g, o, src = sources(e["unit"])
            g = g.sort_values("pose")
            elig = g[(g.eligible == 1) & g.distance_m.between(*C.STOP_RANGE_M)].pose.astype(int).tolist()
            sub = sorted(set(int(elig[int(round(i))]) for i in np.linspace(0, len(elig) - 1, N_POSES))) if elig else []
            s = g[g.pose.isin(sub)].copy()
            s.insert(0, "town", e["town"]); s.insert(1, "class", e["class"]); s.insert(2, "group", e["group"])
            s["half"] = 1 + (half_i % 2); s["gt_source"] = src; s["route_csv"] = str(rp.relative_to(V.REPO)); s["route_csv_sha256"] = V.sha(rp)
            fr.append(s.drop(columns=[c for c in ("selected", "d2_selected") if c in s]))
            ot.append(o[o.pose.isin(sub)])
            per[e["unit"]] = {"eligible_poses": len(elig), "acq_poses": len(sub), "source": src}
        pd.concat(fr).to_csv(fp, index=False); pd.concat(ot).to_csv(op, index=False)
        V.write_json(FROZEN / "acq_frames_meta.json", {"utc": V.now(), "rule": f"{N_POSES} evenly spaced (np.linspace, rounded, unique) over "
                     "eligible 8-60 m poses of the frozen GT; built before any acquisition render", "per_encounter": per,
                     "sha256": {"acq_frames.csv": V.sha(fp), "acq_other_signs.csv": V.sha(op)}})
    if fp.exists():
        meta = V.read_json(FROZEN / "acq_frames_meta.json")
        checks["acq_frames_unchanged"] = V.sha(fp) == meta["sha256"]["acq_frames.csv"] and V.sha(op) == meta["sha256"]["acq_other_signs.csv"]
        F = pd.read_csv(fp)
        checks["acq_frames_units"] = int(F.unit.nunique()); checks["acq_frames_rows"] = int(len(F))
        ok = ok and checks["acq_frames_unchanged"] and checks["acq_frames_units"] == 16
    V.write_json(STATE / f"preflight_{int(time.time())}.json", {"utc": V.now(), "ok": ok, "checks": checks})
    V.log("preflight", "OK" if ok else "FAILED", checks)
    sys.exit(0 if ok else 2)


# ------------------------------------------------------------------ worker
def jobs_for(server):
    F = pd.read_csv(FROZEN / "acq_frames.csv")
    U = F.groupby("unit").agg(town=("town", "first"), half=("half", "first")).reset_index()
    out = []
    for r in U.itertuples():
        if server in ("A1", "B"):
            for fog in REPEAT:
                out.append((r.unit, r.town, fog, "A" if server == "A1" else "B"))
        if (server == "A1" and r.half == 1) or (server == "A2" and r.half == 2):
            out += [(r.unit, r.town, fog, "A") for fog in FOGS if fog not in REPEAT]
    return sorted(out, key=lambda j: (j[1], j[0], j[2]))


def total_batches():
    return len(jobs_for("A1")) + len(jobs_for("B")) + len(jobs_for("A2"))


def status(server, stage, detail, extra=None):
    STATE.mkdir(parents=True, exist_ok=True)
    V.write_json(STATE / f"status_{server}.json", {"utc": V.now(), "server": server, "stage": stage, "detail": detail, "pid": os.getpid(), **(extra or {})})
    allst = {p.stem.replace("status_", ""): V.read_json(p) for p in sorted(STATE.glob("status_*.json"))}
    n_done = sum(1 for _ in (OUT / "renders").glob("*/fog*/session_*/DONE")) if (OUT / "renders").exists() else 0
    V.write_json(OUT / "STATUS.json", {"utc": V.now(), "stage": "rendering", "batches_done": n_done, "batches_total": total_batches(), "workers": allst})


def reinit(c, town):
    w = c.get_world()
    s = w.get_settings(); s.synchronous_mode, s.fixed_delta_seconds = True, DT
    w.apply_settings(s)
    w = c.load_world(town, reset_settings=False)
    st = w.get_settings()
    snap = w.get_snapshot().timestamp
    rec = {"town": town, "frame": int(snap.frame), "elapsed_seconds": float(snap.elapsed_seconds),
           "synchronous_mode": bool(st.synchronous_mode), "fixed_delta_seconds": st.fixed_delta_seconds, "map": w.get_map().name}
    if not (st.synchronous_mode and st.fixed_delta_seconds is not None and abs(st.fixed_delta_seconds - DT) < 1e-9 and w.get_map().name.endswith(town)):
        raise RuntimeError(f"S-INIT: world not synchronous/dt {DT}/{town} after reload: {rec}")
    return w, rec


class InitGateError(RuntimeError):
    pass


def init_gate(rec, server, where):
    """S-INIT: elapsed after re-init within INIT_TOL_S of the per-town run reference (first probe of the town, O_EXCL)."""
    ref_p = STATE / f"init_reference_{rec['town']}.json"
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
        raise InitGateError(f"S-INIT FAIL at {where} ({server}): elapsed {rec['elapsed_seconds']:.4f} vs ref {ref['elapsed_seconds']:.4f} "
                            f"(|d| {d:.4f} > {INIT_TOL_S} s); stopping before rendering")
    return d


def frames_of(F, unit):
    from continuation.m1 import lane_pilot as LP
    g = F[F.unit == unit].sort_values("pose")
    route = pd.read_csv(V.REPO / g.route_csv.iloc[0])
    return [(f"{int(p):03d}", LP.pose_frame(route.iloc[int(p)])) for p in g.pose]


def render_server(server, gpu):
    import carla_r2 as CR
    from continuation.m1lane import pipeline as PL

    class P:
        state = STATE
    F = pd.read_csv(FROZEN / "acq_frames.csv")
    todo = [j for j in jobs_for(server) if not V.done(bdir(j[0], j[2], j[3]))]
    V.log(f"server {server}: {len(todo)} of {len(jobs_for(server))} batches to render on gpu {gpu}")
    if not todo:
        status(server, "done", "nothing left"); return
    port = PORTS[server]

    def start():
        PL.server_start(P, port, gpu, OUT / "logs" / f"carla_{server}_{port}.log")
        c = CR.client(port); c.set_timeout(CLIENT_TIMEOUT_S)
        return c
    c = start()
    try:
        probed = set()
        for i, (unit, town, fog, sess) in enumerate(todo):
            d = bdir(unit, fog, sess)
            if V.done(d):
                continue
            if town not in probed:                         # S-INIT probe: N_PROBE re-inits per town and server before rendering
                for k in range(N_PROBE):
                    _, rec = reinit(c, town)
                    dd = init_gate(rec, server, f"probe{k + 1}")
                    V.log(f"S-INIT probe {k + 1} {server} {town}: {rec} |d| {dd:.4f}")
                probed.add(town)
            frames = frames_of(F, unit)
            d.parent.mkdir(parents=True, exist_ok=True)
            status(server, "rendering", f"{unit} fog{fog} session {sess} ({i + 1}/{len(todo)}) on gpu {gpu}")
            for attempt in (1, 2):
                part = d.with_name(d.name + ".partial")
                if part.exists():
                    part.rename(part.with_name(part.name + f".stale{int(time.time())}"))
                try:
                    _, rec = reinit(c, town)
                    dd = init_gate(rec, server, f"{unit}/fog{fog}/{sess}/attempt{attempt}")
                    sec = CR.run_batch2(c, town, frames, part, fog, with_seg=(fog == 0))
                    s1 = c.get_world().get_snapshot().timestamp
                    break
                except InitGateError:
                    raise
                except Exception as e:  # noqa: BLE001
                    V.log(f"ERROR {unit} fog{fog} session {sess} attempt {attempt}: {type(e).__name__}: {e}")
                    traceback.print_exc()
                    if attempt == 2:
                        raise
                    PL.server_stop(P, port); c = start(); probed.discard(town)
            part.rename(d)
            V.write_json(d / "DONE", {"utc": V.now(), "gpu": gpu, "server": server, "session": sess, "seconds": round(sec, 1),
                                      "frames": len(frames), "attempt": attempt, "after_reinit": rec, "init_abs_diff_s": dd,
                                      "after_batch": {"frame": int(s1.frame), "elapsed_seconds": float(s1.elapsed_seconds)}})
            V.log(f"done {unit} fog{fog} session {sess} [{server}]: {len(frames)} frames, {sec:.0f} s, elapsed after re-init {rec['elapsed_seconds']:.4f}")
    finally:
        PL.server_stop(P, port)


def cmd_worker(a):
    STATE.mkdir(parents=True, exist_ok=True); (OUT / "logs").mkdir(parents=True, exist_ok=True)
    servers = ["A1"] if a.worker == "A1" else ["B", "A2"]
    lk = V.acquire_gpu(a.gpu, f"stopacq-{a.worker}", lambda st, de: status(servers[0], st, de))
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


def roi(r):
    cx, cy = (r.gt_x1 + r.gt_x2) / 2, (r.gt_y1 + r.gt_y2) / 2
    w, h = max(2 * (r.gt_x2 - r.gt_x1), 32), max(2 * (r.gt_y2 - r.gt_y1), 32)
    return (int(max(0, np.floor(cx - w / 2))), int(max(0, np.floor(cy - h / 2))), int(min(1280, np.ceil(cx + w / 2))), int(min(720, np.ceil(cy + h / 2))))


def cmd_check(a):
    from continuation.lane_eval import geometry as G
    from continuation.m1 import lane_pilot as LP
    F = pd.read_csv(FROZEN / "acq_frames.csv")
    comp, pix, init = [], [], []
    for unit, g in F.groupby("unit"):
        route = pd.read_csv(V.REPO / g.route_csv.iloc[0])
        want = {f"{int(p):03d}": G.world_to_camera(LP.pose_frame(route.iloc[int(p)]))[1] for p in g.pose}
        for fog in FOGS:
            for sess in (["A", "B"] if fog in REPEAT else ["A"]):
                d = bdir(unit, fog, sess)
                rec = {"unit": unit, "fog": fog, "session": sess, "done": V.done(d)}
                if rec["done"]:
                    fr = pd.read_csv(d / "frames_rendered.csv", dtype={"name": str})
                    pngs = sorted(p.stem for p in d.glob("[0-9][0-9][0-9].png"))
                    dev = [float(np.linalg.norm(np.array([x.cam_x, x.cam_y, x.cam_z]) - want[x.name])) for x in fr.itertuples()]
                    rec.update({"frames": len(fr), "pngs": len(pngs), "expected": len(g), "max_cam_dev_m": max(dev) if dev else None,
                                "ok": bool(len(fr) == len(g) and len(pngs) == len(g) and dev and max(dev) < 0.01)})
                    m = V.read_json(d / "DONE")
                    init.append({"unit": unit, "fog": fog, "session": sess, "server": m["server"], "attempt": m["attempt"],
                                 "elapsed_after_reinit": m["after_reinit"]["elapsed_seconds"], "init_abs_diff_s": m["init_abs_diff_s"],
                                 "first_render_frame_offset": int(fr.frame.min()) - m["after_reinit"]["frame"]})
                comp.append(rec)
        for fog in REPEAT:
            da, db = bdir(unit, fog, "A"), bdir(unit, fog, "B")
            if V.done(da) and V.done(db):
                for r in g.itertuples():
                    pa = da / f"{int(r.pose):03d}.png"
                    dg = np.abs(grey(pa) - grey(db / pa.name)); x1, y1, x2, y2 = roi(r)
                    pix.append({"unit": unit, "fog": fog, "pose": int(r.pose), "global": float(dg.mean()), "roi": float(dg[y1:y2, x1:x2].mean())})
    Cm, Px, In = pd.DataFrame(comp), pd.DataFrame(pix), pd.DataFrame(init)
    an = OUT / "analysis"; an.mkdir(parents=True, exist_ok=True)
    Cm.to_csv(an / "completeness.csv", index=False); Px.to_csv(an / "sg1_pixel_pairs.csv", index=False); In.to_csv(an / "SINIT_batches.csv", index=False)
    q = Px.groupby(["unit", "fog"])[["global", "roi"]].quantile(0.95).reset_index() if len(Px) else pd.DataFrame()
    res = {"utc": V.now(), "batches_done": int(Cm.done.sum()), "batches_total": len(Cm),
           "complete_pass": bool(Cm.done.all() and Cm.ok.fillna(False).all()), "failures": Cm[Cm.done & ~Cm.ok.fillna(False)].to_dict("records"),
           "SINIT": {"batches": int(len(In)), "max_abs_diff_s": float(In.init_abs_diff_s.max()) if len(In) else None,
                     "elapsed_by_town": {}, "pass": bool(len(In) == len(Cm) and len(In) and In.init_abs_diff_s.max() <= INIT_TOL_S + 1e-9)},
           "SG1_informational_p95": q.round(6).to_dict("records"),
           "note": "SG1 here is informational (screening already applied); SG2 (label flips) is evaluated blind in the detector stage"}
    V.write_json(an / "acquisition_checks.json", res)
    V.log({k: v for k, v in res.items() if k != "SG1_informational_p95"})
    sys.exit(0 if (res["complete_pass"] and res["SINIT"]["pass"]) else 3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["preflight", "worker", "check"])
    ap.add_argument("--worker", choices=["A1", "B"])
    ap.add_argument("--gpu", type=int)
    a = ap.parse_args()
    {"preflight": cmd_preflight, "worker": cmd_worker, "check": cmd_check}[a.cmd](a)
