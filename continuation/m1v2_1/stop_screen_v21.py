"""M1 v2.1-STOP screening stage ONLY (frozen protocol results_continuation/m1v2_r2/protocols/M1V2_1_STOP_PROTOCOL.json,
"expansion"). Pixel / segmentation / geometry only - no detector is run, no detector output exists in this stage.

  preflight : CPU. Verifies protocol + r2 code sha256; re-runs the plan_r2.py seeded large-map selection and checks it
              reproduces the frozen r2 LM sample exactly; writes the expansion order ONCE (frozen/expansion_order.csv):
              Town12 and Town13 independent junctions after the r2 sample, each in its frozen seeded order, interleaved
              Town12, Town13, Town12, ... (Town15 has no candidates left). Written before any expansion render.
  drive     : CPU driver (runs the GPU steps as subprocesses). Round 0 = fog-60 re-screen of the 9 r2 large-map
              encounters (r2 GT, fresh sessions A/B). Rounds 1.. = next candidates in the frozen order:
              online GT (r2 LM procedure, unchanged) -> fog 0 (+seg) and fog 60 in sessions A (gpu 0) and B (gpu 1).
              After each round all gates are evaluated with the r2 gate code/thresholds and the stopping rule is applied:
              walk the frozen order; stop when 16 encounters count or 40 new candidates have been attempted. Round size
              = min(cap left, ceil(need / 0.6)) (0.6 = frozen r2 LM pass rate). Candidates rendered in the last round
              beyond the stopping point are recorded as BEYOND_STOP and never counted.
              Finally writes frozen/encounter_list.json (+ sha256) - the list the detector stage would use (not run).
  gt / render : GPU subprocesses (exclusive project GPU lock + idle wait; never touch other users' processes).
Resume: rerun drive; GT units and batches with DONE are skipped; .partial dirs are renamed .stale<ts>, never deleted.
"""
import argparse
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v21_common as V  # noqa: E402

C = V.C2
OUT = V.STOP_OUT
FROZEN = OUT / "frozen"
STATE = OUT / "state"
GTD = FROZEN / "gt"
TARGET, CAP, RATE = 16, 40, 0.6
PORTS = {"gt": 2370, "A": 2380, "B": 2390}
PY = sys.executable
ME = Path(__file__).resolve()


def bdir(unit, fog, session):
    return OUT / "renders" / "stop" / unit / f"fog{fog:02d}" / f"session_{session}"


def r2_bdir(unit, fog, session):
    return C.RENDERS2 / "stop" / unit / f"fog{fog:02d}" / f"session_{session}"


def any_bdir(kind, unit, fog, session):          # used to redirect the frozen r2 gate code (read-only on r2)
    d = bdir(unit, fog, session)
    return d if V.done(d) else r2_bdir(unit, fog, session)


def status(stage, detail, **kw):
    V.write_json(OUT / "STATUS.json", {"utc": V.now(), "stage": stage, "detail": detail, "pid": os.getpid(), **kw})
    V.log("STATUS", stage, detail)


# ------------------------------------------------------------------ preflight
def seeded_lm():
    """Exact re-run of plan_r2.py LM selection (same seed, same rng consumption order)."""
    import plan_r2 as PR
    rng = np.random.default_rng(C.SEED)
    out = {}
    for town, n in PR.LM_N.items():
        D = pd.read_csv(C.OUT2 / "stop_inventory" / f"{town}_approaches.csv")
        ok = D[(D.approach_junction_free_m >= 40) & (D.yaw_span_approach <= 30) & D.lane_width.between(2.5, 4.0)]
        best = PR.order(ok, tie="landmark_id").groupby("junction_id", sort=False).head(1)
        jids = sorted(best.junction_id.unique())
        perm = [jids[i] for i in rng.permutation(len(jids))]
        chosen = []
        for j in perm:
            r = best[best.junction_id == j].iloc[0]
            if all(np.hypot(r.junction_x - c.junction_x, r.junction_y - c.junction_y) >= PR.LM_SEP_M for c in chosen):
                chosen.append(r)
        out[town] = (n, chosen)
    return out


def unit_of(town, r):
    return {"unit": f"LM_{town}_j{int(r.junction_id)}", "group": "LM", "town": town, "junction_id": int(r.junction_id),
            "landmark_id": int(r.landmark_id), "approach_road": int(r.approach_road), "approach_lane": int(r.approach_lane),
            "approach_end_xyz": [float(r.approach_end_x), float(r.approach_end_y), float(r.approach_end_z)],
            "approach_end_yaw": float(r.approach_end_yaw), "offline_free_approach_m": float(r.approach_junction_free_m),
            "marked_frac": float(r.marked_frac_approach), "yaw_span": float(r.yaw_span_approach), "gt_source": "v2.1 screen online",
            "fogs": [0, 60]}


def cmd_preflight(a):
    fz = V.verify_frozen()
    prot = V.read_json(V.PROT / "M1V2_1_STOP_PROTOCOL.json")
    plan = C.read_json(C.FROZEN2 / "diag_plan.json")
    sel = seeded_lm()
    r2_lm = [u["unit"] for u in plan["groups"]["LM"]]
    re_lm = []
    for town, (n, chosen) in sel.items():
        re_lm += [unit_of(town, r)["unit"] for r in chosen[: (n or len(chosen))]]
    rest = {t: [unit_of(t, r) for r in ch[(n or len(ch)):]] for t, (n, ch) in sel.items()}
    order = []
    for i in range(max(len(v) for v in rest.values())):
        for t in ("Town12", "Town13"):
            if i < len(rest[t]):
                order.append(rest[t][i])
    for t in rest:
        if t not in ("Town12", "Town13"):
            assert not rest[t], f"unexpected leftover candidates in {t}"
    E = pd.read_csv(C.AN2 / "stop_r2_encounters.csv")
    cnt = E[E.counts_as_encounter]
    checks = {"protocol_and_code_sha": fz, "seeded_selection_reproduces_r2_lm": re_lm == r2_lm,
              "pool_sizes": {t: len(ch) for t, (n, ch) in sel.items()},
              "pool_matches_diag_plan": all(len(ch) == plan["lm_pool"][t]["independent_candidates_150m"] for t, (n, ch) in sel.items()),
              "rescreen_units_match_protocol": sorted(cnt[cnt.group == "LM"].unit) == sorted(prot["expansion"]["r2_lm_fog60_rescreen"]["units"]),
              "r2_counting": int(len(cnt)), "r2_counting_by_group": cnt.group.value_counts().to_dict(),
              "expansion_order_len": len(order), "target": TARGET, "cap": CAP}
    ok = fz["ok"] and checks["seeded_selection_reproduces_r2_lm"] and checks["pool_matches_diag_plan"] and checks["rescreen_units_match_protocol"]
    FROZEN.mkdir(parents=True, exist_ok=True)
    op = FROZEN / "expansion_order.csv"
    O = pd.DataFrame([{"rank": i + 1, **{k: (v if not isinstance(v, list) else str(v)) for k, v in u.items()}} for i, u in enumerate(order)])
    if op.exists():
        same = pd.read_csv(op)[["rank", "unit"]].equals(O[["rank", "unit"]])
        checks["expansion_order_unchanged"] = bool(same); ok = ok and same
    else:
        if not ok:
            V.write_json(STATE / "preflight_failed.json", {"utc": V.now(), "checks": checks}); V.log("preflight FAILED", checks); sys.exit(2)
        O.to_csv(op, index=False)
        V.write_json(FROZEN / "expansion_order_meta.json", {"utc": V.now(), "sha256": V.sha(op),
            "rule": "Town12/Town13 independent junctions (>=150 m, plan_r2.py seeded greedy order, seed 20261121) after the r2 sample; "
                    "interleaved Town12, Town13, ...; Town15 exhausted in r2. Fixed before any expansion render.",
            "checks": checks})
        V.write_json(FROZEN / "units.json", {"units": order})
    V.write_json(STATE / f"preflight_{int(time.time())}.json", {"utc": V.now(), "ok": ok, "checks": checks})
    V.log("preflight", "OK" if ok else "FAILED", checks)
    sys.exit(0 if ok else 2)


# ------------------------------------------------------------------ GPU: GT for expansion candidates
def gt_one(c, u):
    """r2 LM online GT procedure (carla_r2.cmd_stop_gt, LM branch), identical steps, for one unit."""
    import carla
    import carla_r2 as CR
    from continuation.m1 import lane_pilot as LP
    from continuation.m1 import render as RN
    t0 = time.time()
    w = CR.sync(c, u["town"])
    w.set_weather(LP.weather(0))
    m = w.get_map()
    veh, cams, qs = CR.hero_rig(w, seg=False)
    try:
        CR.stream_at(w, veh, qs, u["approach_end_xyz"], u["approach_end_yaw"], CR.STREAM_TICKS)
        stops = [s for s in w.get_actors() if "traffic.stop" in s.type_id]
        trig = {s.id: CR.COL.get_stop_trigger_world_location(s) for s in stops}
        rec = {"unit": u["unit"], "group": "LM", "town": u["town"], "junction_id": u["junction_id"], "stop_actors_in_world": len(stops)}
        ax, ay = u["approach_end_xyz"][:2]
        near = sorted(stops, key=lambda s: np.hypot(trig[s.id].x - ax, trig[s.id].y - ay))
        s = near[0] if near else None
        if s is None:
            rec["error"] = "no STOP actor"; return rec, None, [], []
        rec["trigger_to_approach_end_m"] = float(np.hypot(trig[s.id].x - ax, trig[s.id].y - ay))
        tw = m.get_waypoint(trig[s.id], project_to_road=True, lane_type=carla.LaneType.Driving)
        rec.update({"actor": s.id, "actor_to_trigger_m": float(np.hypot(s.get_location().x - trig[s.id].x, s.get_location().y - trig[s.id].y)),
                    "trigger_wp": [tw.road_id, tw.lane_id, bool(tw.is_junction)]})
        lw = tw
        for _ in range(40):
            if not lw.is_junction:
                break
            pv = lw.previous(0.5)
            if not pv:
                break
            lw = pv[0]
        rec["trigger_lane_pre_junction"] = [lw.road_id, lw.lane_id]
        rec["SG4b_lane"] = bool(lw.road_id == u["approach_road"] and lw.lane_id == u["approach_lane"])
        bbs = w.get_level_bbs(carla.CityObjectLabel.TrafficSigns)
        ego = min(bbs, key=lambda b: b.location.distance(s.get_location()))
        rec["ego_bbox_to_actor_m"] = float(ego.location.distance(s.get_location()))
        rec["ego_bbox_to_trigger_m"] = float(ego.location.distance(trig[s.id]))
        rec["ego_bbox_extent"] = [ego.extent.x, ego.extent.y, ego.extent.z]
        wpl = RN.walk_back(m, tw, 70.0)
        route = pd.DataFrame([{"idx": i, "x": p.transform.location.x, "y": p.transform.location.y, "z": p.transform.location.z,
                               "pitch": p.transform.rotation.pitch, "yaw": p.transform.rotation.yaw,
                               "roll": p.transform.rotation.roll, "is_junction": int(p.is_junction)} for i, p in enumerate(wpl)])
        rec["box_face_offset_deg"] = CR.box_yaw_offset(ego, route)
        keep, urows, orows, nel, nsel = CR.gt_rows(w, m, u, s, route, bbs, ego)
        rec.update({"poses": len(keep), "eligible_poses": nel, "selected_poses": nsel,
                    "approach_junction_free_m_online": float(sum(1 for p in wpl if not p.is_junction) * 0.5)})
        return rec, route.loc[keep].reset_index(drop=True), urows, orows
    finally:
        CR.teardown(w, veh, cams)
        rec_t = round(time.time() - t0, 1)
        V.log(u["unit"], "GT seconds", rec_t)


def cmd_gt(a):
    import carla_r2 as CR
    from continuation.m1lane import pipeline as PL

    class P:
        state = STATE
    units = [u for u in V.read_json(FROZEN / "units.json")["units"] if u["unit"] in a.units.split(",")]
    todo = [u for u in units if not (GTD / u["unit"] / "DONE").exists()]
    if not todo:
        return
    lk = V.acquire_gpu(a.gpu, "stop-gt", lambda st, de: status(st, de))
    try:
        PL.server_start(P, PORTS["gt"], a.gpu, OUT / "logs" / f"carla_gt_{PORTS['gt']}.log")
        c = CR.client(PORTS["gt"])
        for u in sorted(todo, key=lambda u: (u["town"], u["unit"])):
            d = GTD / u["unit"]; part = d.with_name(d.name + ".partial")
            if part.exists():
                part.rename(part.with_name(part.name + f".stale{int(time.time())}"))
            part.mkdir(parents=True)
            status("gt", f"{u['unit']} on gpu {a.gpu}")
            try:
                rec, route, urows, orows = gt_one(c, u)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                rec, route, urows, orows = {"unit": u["unit"], "group": "LM", "town": u["town"], "error": f"{type(e).__name__}: {e}"}, None, [], []
                PL.server_stop(P, PORTS["gt"]); PL.server_start(P, PORTS["gt"], a.gpu, OUT / "logs" / f"carla_gt_{PORTS['gt']}.log")
                c = CR.client(PORTS["gt"])
            if route is not None:
                route.to_csv(part / "route.csv", index=False)
            pd.DataFrame(urows).to_csv(part / "stop_gt.csv", index=False)
            pd.DataFrame(orows).to_csv(part / "stop_other_signs.csv", index=False)
            V.write_json(part / "meta.json", rec)
            part.rename(d)
            V.write_json(d / "DONE", {"utc": V.now(), "gpu": a.gpu})
            V.log(u["unit"], {k: rec.get(k) for k in ("error", "trigger_to_approach_end_m", "ego_bbox_to_actor_m", "eligible_poses", "selected_poses", "SG4b_lane")})
    finally:
        PL.server_stop(P, PORTS["gt"]); lk.close()


# ------------------------------------------------------------------ GPU: renders
def unit_frames(unit):
    """(route, selected pose ids) - r2 frozen GT for r2 units, v2.1 GT for expansion units."""
    from continuation.m1 import lane_pilot as LP
    if (GTD / unit / "DONE").exists():
        g = pd.read_csv(GTD / unit / "stop_gt.csv") if (GTD / unit / "stop_gt.csv").stat().st_size > 5 else pd.DataFrame(columns=["selected"])
        rp = GTD / unit / "route.csv"
    else:
        g2 = pd.read_csv(C.FROZEN2 / "stop" / "stop_gt.csv")
        g = g2[g2.unit == unit]; rp = C.FROZEN2 / "stop" / "routes" / f"{unit}_route.csv"
    if not rp.exists():
        return [], g
    route = pd.read_csv(rp)
    sel = g[g.selected == 1].pose.tolist() if len(g) else []
    return [(f"{p:03d}", LP.pose_frame(route.iloc[p])) for p in sel], g


def cmd_render(a):
    import carla_r2 as CR
    from continuation.m1lane import pipeline as PL

    class P:
        state = STATE
    units = {u["unit"]: u for u in V.read_json(FROZEN / "units.json")["units"]}
    r2u = {u["unit"]: u for u in C.read_json(C.FROZEN2 / "diag_plan.json")["groups"]["LM"]}
    jobs = []
    for spec in a.jobs.split(","):
        unit, fog = spec.split(":")
        town = (units.get(unit) or r2u[unit])["town"]
        jobs.append((town, unit, int(fog)))
    todo = [j for j in sorted(jobs) if not V.done(bdir(j[1], j[2], a.session)) and not (bdir(j[1], j[2], a.session).parent / f"FAILED_{a.session}").exists()]
    if not todo:
        return
    lk = V.acquire_gpu(a.gpu, f"stop-{a.session}", lambda st, de: status(st, de))
    port = PORTS[a.session]
    try:
        PL.server_start(P, port, a.gpu, OUT / "logs" / f"carla_render_{a.session}_{port}.log")
        c = CR.client(port)
        for i, (town, unit, fog) in enumerate(todo):
            frames, _ = unit_frames(unit)
            d = bdir(unit, fog, a.session); d.parent.mkdir(parents=True, exist_ok=True)
            if not frames:
                continue
            status("rendering", f"session {a.session} gpu {a.gpu}: {unit} fog{fog} ({i + 1}/{len(todo)})")
            for attempt in (1, 2):
                part = d.with_name(d.name + ".partial")
                if part.exists():
                    part.rename(part.with_name(part.name + f".stale{int(time.time())}"))
                try:
                    sec = CR.run_batch2(c, town, frames, part, fog, with_seg=(fog == 0))
                    part.rename(d)
                    V.write_json(d / "DONE", {"utc": V.now(), "gpu": a.gpu, "session": a.session, "seconds": round(sec, 1), "frames": len(frames), "attempt": attempt})
                    V.log(f"done {unit} fog{fog} session {a.session}: {len(frames)} frames, {sec:.0f} s")
                    break
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    V.log(f"ERROR {unit} fog{fog} session {a.session} attempt {attempt}: {type(e).__name__}: {e}")
                    PL.server_stop(P, port); PL.server_start(P, port, a.gpu, OUT / "logs" / f"carla_render_{a.session}_{port}.log")
                    c = CR.client(port)
                    if attempt == 2:
                        V.write_json(d.parent / f"FAILED_{a.session}", {"utc": V.now(), "error": f"{type(e).__name__}: {e}"})
    finally:
        PL.server_stop(P, port); lk.close()


# ------------------------------------------------------------------ CPU: gates (r2 gate code + thresholds, unchanged)
def evaluate(unit, meta, g, fogs):
    import analyze_r2_stop as A
    A.C.batch_dir = any_bdir                       # read v2.1 renders where they exist, else r2 renders (read-only)
    rec = {"unit": unit, "fogs": fogs}
    for fog in fogs:
        for s in "AB":
            if (bdir(unit, fog, s).parent / f"FAILED_{s}").exists():
                rec.update({"class": "EXCLUDED_ONLINE_ERROR", "error": f"render failed fog {fog} session {s}"}); return rec
    if "error" in meta:
        rec.update({"class": "EXCLUDED_ONLINE_ERROR", "error": meta["error"]}); return rec
    g = g[g.selected == 1] if len(g) else g
    if len(g) == 0:
        rec["class"] = "EXCLUDED_NO_ELIGIBLE_POSES"; return rec
    px, sg = A.per_pose(unit, g, fogs)
    if px is None:
        rec["class"] = "PENDING"; return rec
    q = px.groupby("fog")[["global", "roi"]].quantile(0.95)
    rec["SG1g_p95_by_fog"] = q["global"].round(6).to_dict(); rec["SG1r_p95_by_fog"] = q["roi"].round(6).to_dict()
    rec["SG1g"], rec["SG1r"] = bool((q["global"] <= 1e-3).all()), bool((q["roi"] <= 1e-3).all())
    rec["SG1s_share_poses"] = float((sg.seg_equal_roi >= 0.995).mean()); rec["SG1s"] = rec["SG1s_share_poses"] >= 0.95
    rec["coverage_median"], rec["coverage_gt0"] = float(sg.coverage.median()), float((sg.coverage > 0).mean())
    rec["ego_bbox_to_actor_m"] = meta.get("ego_bbox_to_actor_m")
    rec["SG3"] = bool(rec["coverage_median"] >= 0.2 and rec["coverage_gt0"] >= 0.9 and (meta.get("ego_bbox_to_actor_m") or 99) <= 5)
    rec["trigger_to_approach_end_m"] = meta.get("trigger_to_approach_end_m")
    rec["SG4a_identity"] = bool((meta.get("trigger_to_approach_end_m") or 99) <= 25 and meta.get("SG4b_lane", False))
    rec["SG4b_lane"] = bool(meta.get("SG4b_lane", False))
    near = sg[sg.distance_m <= 30]
    near = near if len(near) else sg.nsmallest(3, "distance_m")
    rec["red_frac_near_median"] = float(near.red_frac_sign.median()); rec["SG4c_face"] = bool(rec["red_frac_near_median"] >= 0.20)
    rec["align_median"] = float(sg["align"].median()); rec["SG4d_align"] = bool(rec["align_median"] >= 0.5)
    vis = (sg.sign_px_box >= 20) & (sg.box_h_px >= 8)
    rec["visible_share"] = float(vis.mean()); rec["SG5_visibility"] = bool(rec["visible_share"] >= 0.8)
    sg4 = rec["SG4a_identity"] and rec["SG4b_lane"] and rec["SG4c_face"] and rec["SG4d_align"]
    core = rec["SG1r"] and rec["SG1s"] and rec["SG3"] and sg4 and rec["SG5_visibility"]
    rec["class"] = "PRIMARY_CANDIDATE" if (core and rec["SG1g"]) else "ROI_ONLY_CANDIDATE" if core else "EXCLUDED"
    rec["failed"] = [k for k in ("SG1g", "SG1r", "SG1s", "SG3", "SG4a_identity", "SG4b_lane", "SG4c_face", "SG4d_align", "SG5_visibility") if not rec[k]]
    try:
        A.crop_sheet(unit, g, OUT / "analysis" / "qa_sheets" / f"{unit}.png")
    except Exception as e:  # noqa: BLE001
        rec["qa_sheet_error"] = str(e)
    return rec


def gt_of(unit):
    if (GTD / unit / "DONE").exists():
        meta = V.read_json(GTD / unit / "meta.json")
        p = GTD / unit / "stop_gt.csv"
        g = pd.read_csv(p) if p.stat().st_size > 5 else pd.DataFrame(columns=["selected"])
        return meta, g
    meta = {u["unit"]: u for u in C.read_json(C.FROZEN2 / "stop" / "stop_units_online.json")["units"]}[unit]
    g2 = pd.read_csv(C.FROZEN2 / "stop" / "stop_gt.csv")
    return meta, g2[g2.unit == unit]


# ------------------------------------------------------------------ driver
# ------------------------------------------------------------------ incident I-1 (2026-11-20): bounded retry for technical hangs
# Operational only. A GPU subprocess whose in-progress .partial dir (created by THIS subprocess) shows no progress for
# HANG_S is killed, its CARLA server is stopped (pidfile + port, our own processes only) and the step is re-run (resume
# skips DONE work). A GT unit / render batch that hangs or aborts MAX_TECH_ATTEMPTS times is closed through the SAME
# paths the frozen code already uses for caught online errors (GT meta "error" / FAILED_<session> marker), i.e. it is
# classified EXCLUDED_ONLINE_ERROR. No gate, threshold, candidate order, round size or stopping rule is changed.
HANG_S = 900                 # observed GT 66-226 s/unit; a render .partial gains a PNG every few seconds after streaming
MAX_TECH_ATTEMPTS = 2        # per GT unit / per render batch
MAX_STEP_RESTARTS = 4        # per step per round; beyond this the driver stops for review
TECH_P = STATE / "incident1_technical_attempts.json"


def _tech(key, step, detail):
    att = V.read_json(TECH_P) if TECH_P.exists() else {}
    att.setdefault(key, []).append({"utc": V.now(), "step": step, "detail": detail})
    V.write_json(TECH_P, att)
    V.log("INCIDENT-I1", key, step, detail)
    return len(att[key])


def _stop_server(port):
    from continuation.m1lane import pipeline as PL

    class P:
        state = STATE
    PL.server_stop(P, port)


def _newest(paths, since):
    ps = [p for p in paths if p.exists() and p.stat().st_mtime >= since - 1]
    return max(ps, key=lambda p: p.stat().st_mtime) if ps else None


def _run_watched(specs):
    """specs: {key: (argv, logfile, partial_glob_fn)} run in parallel; returns {key: (rc, hung, partial_or_None)}."""
    import signal
    t0, procs, res = time.time(), {}, {}
    for k, (argv, logf, _) in specs.items():
        fh = open(logf, "a")
        procs[k] = (subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True), fh)
    while procs:
        time.sleep(30)
        for k in list(procs):
            p, fh = procs[k]
            cur = _newest(specs[k][2](), t0)
            if p.poll() is not None:
                res[k] = (p.returncode, False, cur); fh.close(); del procs[k]
            elif cur is not None and time.time() - cur.stat().st_mtime > HANG_S:
                V.log("INCIDENT-I1 watchdog:", k, "no progress in", cur, "for >", HANG_S, "s; killing subprocess group", p.pid)
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait(); res[k] = (p.returncode, True, cur); fh.close(); del procs[k]
    return res


def _gt_partials():
    return list(GTD.glob("*.partial"))


def _render_partials(s):
    return lambda: list((OUT / "renders" / "stop").glob(f"*/fog*/session_{s}.partial"))


def _close_gt_unit(unit, n):
    """Close a GT unit as a technical exclusion via the existing error path (meta 'error' -> EXCLUDED_ONLINE_ERROR)."""
    d = GTD / unit
    if d.exists():
        return
    town = {u["unit"]: u for u in V.read_json(FROZEN / "units.json")["units"]}[unit]["town"]
    part = d.with_name(d.name + ".partial")
    if part.exists():
        part.rename(part.with_name(part.name + f".stale{int(time.time())}"))
    part.mkdir(parents=True)
    pd.DataFrame([]).to_csv(part / "stop_gt.csv", index=False)
    pd.DataFrame([]).to_csv(part / "stop_other_signs.csv", index=False)
    V.write_json(part / "meta.json", {"unit": unit, "group": "LM", "town": town, "technical_exclusion": True,
                                      "error": f"TechnicalHang: GT hung/aborted {n}x (incident I-1 bounded retry)"})
    part.rename(d)
    V.write_json(d / "DONE", {"utc": V.now(), "incident": "I-1", "technical_exclusion": True})


def run_round(name, gt_units, jobs):
    """GT (gpu 0) then sessions A (gpu 0) and B (gpu 1) in parallel, as subprocesses (incident I-1 watchdog)."""
    lg = OUT / "logs"
    if gt_units:
        status("round", f"{name}: online GT for {len(gt_units)} candidates")
        argv = [PY, "-I", str(ME), "gt", "--gpu", "0", "--units", ",".join(gt_units)]
        for _ in range(MAX_STEP_RESTARTS + 1):
            if all((GTD / u / "DONE").exists() for u in gt_units):
                break
            rc, hung, part = _run_watched({"gt": (argv, lg / "gt.log", _gt_partials)})["gt"]
            if rc == 0 and not hung:
                continue
            _stop_server(PORTS["gt"])
            if part is None:
                raise SystemExit(f"GT step failed rc={rc} with no unit in progress")
            unit = part.name[: -len(".partial")]
            n = _tech(unit, "gt", "hang (no progress > HANG_S)" if hung else f"subprocess abort rc={rc}")
            status("round", f"{name}: incident I-1 technical failure {n}/{MAX_TECH_ATTEMPTS} on GT {unit}; retrying")
            if n >= MAX_TECH_ATTEMPTS:
                _close_gt_unit(unit, n)
        if not all((GTD / u / "DONE").exists() for u in gt_units):
            raise SystemExit("GT step: incident I-1 restart bound reached")
    spec = ",".join(f"{u}:{f}" for u, f in jobs)
    status("round", f"{name}: rendering {len(jobs)} batches per session (A gpu 0, B gpu 1)")
    specs = {s: ([PY, "-I", str(ME), "render", "--session", s, "--gpu", str(gpu), "--jobs", spec], lg / f"render_{s}.log", _render_partials(s))
             for s, gpu in (("A", 0), ("B", 1))}
    for _ in range(MAX_STEP_RESTARTS + 1):
        res = _run_watched(specs)
        bad = {s: v for s, v in res.items() if v[0] != 0 or v[1]}
        if not bad:
            return
        for s, (rc, hung, part) in bad.items():
            _stop_server(PORTS[s])
            if part is None:
                raise SystemExit(f"render step failed session {s} rc={rc} with no batch in progress")
            key = f"{part.parent.parent.name}:{part.parent.name}:session_{s}"
            n = _tech(key, "render", "hang (no progress > HANG_S)" if hung else f"subprocess abort rc={rc}")
            if n >= MAX_TECH_ATTEMPTS:
                V.write_json(part.parent / f"FAILED_{s}", {"utc": V.now(), "incident": "I-1", "technical_exclusion": True,
                                                           "error": f"TechnicalHang: render hung/aborted {n}x (incident I-1 bounded retry)"})
        specs = {s: specs[s] for s in bad}
    raise SystemExit("render step: incident I-1 restart bound reached")


def tech_summary(R):
    exp = R[R.group == "LM_expansion"]
    exp_att = exp[exp.get("screen_status", pd.Series(dtype=str)) == "ATTEMPT"] if len(exp) else exp
    tech = R[R["class"] == "EXCLUDED_ONLINE_ERROR"]
    sci = R[R["class"].isin(["EXCLUDED", "EXCLUDED_NO_ELIGIBLE_POSES"])]
    return {"technical_exclusions": tech.unit.tolist(), "n_technical_exclusions": int(len(tech)),
            "scientific_exclusions": sci.unit.tolist(), "n_scientific_exclusions": int(len(sci)),
            "n_expansion_attempts": int(len(exp_att)),
            "technical_failure_rate_expansion": float((exp_att["class"] == "EXCLUDED_ONLINE_ERROR").mean()) if len(exp_att) else None,
            "incident_I1_technical_attempts": V.read_json(TECH_P) if TECH_P.exists() else {},
            "incident_I1_note": "EXCLUDED_ONLINE_ERROR = technical (CARLA/sensor) failure, not a gate outcome; it still counts as an "
                                "expansion attempt toward the cap exactly as in the frozen code"}


def cmd_drive(a):
    (OUT / "logs").mkdir(parents=True, exist_ok=True); STATE.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis" / "qa_sheets").mkdir(parents=True, exist_ok=True)
    prot = V.read_json(V.PROT / "M1V2_1_STOP_PROTOCOL.json")
    E = pd.read_csv(C.AN2 / "stop_r2_encounters.csv")
    base = E[E.counts_as_encounter]
    small = base[base.group != "LM"]
    resc = list(prot["expansion"]["r2_lm_fog60_rescreen"]["units"])
    order = V.read_json(FROZEN / "units.json")["units"]
    st_p = STATE / "rounds.json"
    st = V.read_json(st_p) if st_p.exists() else {"rounds": []}
    # round 0: fog-60 re-screen
    if not st["rounds"]:
        st["rounds"].append({"k": 0, "kind": "fog60_rescreen", "units": resc}); V.write_json(st_p, st)
    run_round("round 0 (fog-60 re-screen)", [], [(u, 60) for u in resc])
    rows = []
    for u in resc:
        meta, g = gt_of(u)
        rows.append({"group": "LM_r2_rescreen", "order_rank": None, **evaluate(u, meta, g, [0, 60])})
    # incident I-1b (2026-11-20): on resume, finish every already-recorded expansion round (frozen units, frozen order;
    # DONE work skipped) BEFORE evaluating it - otherwise an interrupted round is evaluated as PENDING / KeyError.
    for r in st["rounds"][1:]:
        run_round(f"round {r['k']} (resume, expansion, {len(r['units'])} candidates)", r["units"],
                  [(u, f) for u in r["units"] for f in (0, 60)])
    while True:
        attempted = [u for r in st["rounds"][1:] for u in r["units"]]
        exp_rows = []
        for i, u in enumerate(attempted):
            meta, g = gt_of(u)
            exp_rows.append({"group": "LM_expansion", "order_rank": i + 1, **evaluate(u, meta, g, [0, 60])})
        n0 = len(small) + sum(r["class"] in ("PRIMARY_CANDIDATE", "ROI_ONLY_CANDIDATE") for r in rows)
        counted, n_att, stop = n0, 0, None
        for r in exp_rows:
            if counted >= TARGET or n_att >= CAP:
                r["screen_status"] = "BEYOND_STOP"; continue
            n_att += 1
            r["screen_status"] = "ATTEMPT"
            if r["class"] in ("PRIMARY_CANDIDATE", "ROI_ONLY_CANDIDATE"):
                counted += 1
        if counted >= TARGET:
            stop = "target_reached"
        elif n_att >= CAP or len(attempted) >= len(order):
            stop = "cap_reached" if n_att >= CAP else "pool_exhausted"
        if stop:
            break
        need = TARGET - counted
        size = min(CAP - n_att, math.ceil(need / RATE), len(order) - len(attempted))
        nxt = [u["unit"] for u in order[len(attempted): len(attempted) + size]]
        k = len(st["rounds"])
        st["rounds"].append({"k": k, "kind": "expansion", "units": nxt, "need_before": need, "utc": V.now()}); V.write_json(st_p, st)
        run_round(f"round {k} (expansion, {len(nxt)} candidates, need {need})", nxt, [(u, f) for u in nxt for f in (0, 60)])
    # outputs
    R = pd.DataFrame(rows + exp_rows)
    if (R["class"] == "PENDING").any():
        raise SystemExit(f"PENDING encounters after rendering: {list(R[R['class'] == 'PENDING'].unit)}")
    R["counts_as_encounter"] = R["class"].isin(["PRIMARY_CANDIDATE", "ROI_ONLY_CANDIDATE"]) & (R.get("screen_status", "ATTEMPT").fillna("ATTEMPT") != "BEYOND_STOP")
    R["exclusion_type"] = np.where(R["class"] == "EXCLUDED_ONLINE_ERROR", "technical",
                                   np.where(R["class"].isin(["EXCLUDED", "EXCLUDED_NO_ELIGIBLE_POSES"]), "scientific", ""))
    an = OUT / "analysis"
    R.to_json(an / "screen_encounters.json", orient="records", indent=1)
    R.drop(columns=[c for c in R.columns if c.endswith("_by_fog")]).to_csv(an / "screen_encounters.csv", index=False)
    final = [{"unit": r.unit, "group": r.group, "town": r.town, "class": r["class"]} for _, r in E[E.counts_as_encounter & (E.group != "LM")].iterrows()]
    for _, r in R[R.counts_as_encounter].iterrows():
        town = r.unit.split("_")[1]
        final.append({"unit": r.unit, "group": r.group, "town": town, "class": r["class"]})
    res = {"utc": V.now(), "stop_reason": stop, "n_encounters": len(final), "n_primary": sum(f["class"] == "PRIMARY_CANDIDATE" for f in final),
           "n_towns": len({f["town"] for f in final}), "expansion_attempts": n_att, "rescreen": R[R.group == "LM_r2_rescreen"][["unit", "class"]].to_dict("records"),
           "confirmatory_possible": len(final) >= 10 and len({f["town"] for f in final}) >= 2, "encounters": final,
           "note": "screening only; no detector has been run. SG2 is applied blind during detector acquisition (not approved)."}
    res.update(tech_summary(R))
    ep = FROZEN / "encounter_list.json"
    if ep.exists():
        res["previous_list_sha256"] = V.sha(ep)
        V.write_json(an / f"encounter_list_recomputed_{int(time.time())}.json", res)
    else:
        V.write_json(ep, res)
        V.write_json(FROZEN / "encounter_list_sha256.json", {"encounter_list.json": V.sha(ep), "utc": V.now()})
    status("COMPLETED", f"{stop}: {len(final)} encounters ({res['n_primary']} PRIMARY) in {res['n_towns']} towns; {n_att} expansion attempts",
           n_encounters=len(final), expansion_attempts=n_att)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["preflight", "drive", "gt", "render"])
    ap.add_argument("--gpu", type=int)
    ap.add_argument("--session", choices=["A", "B"])
    ap.add_argument("--units", default="")
    ap.add_argument("--jobs", default="")
    a = ap.parse_args()
    {"preflight": cmd_preflight, "drive": cmd_drive, "gt": cmd_gt, "render": cmd_render}[a.cmd](a)
