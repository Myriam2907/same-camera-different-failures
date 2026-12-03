"""Apply incident I-1 (operational) patch to continuation/m1v2_1/stop_screen_v21.py.
Only run_round() gains a hang watchdog + bounded retry, and the final outputs gain separate technical/scientific
exclusion bookkeeping. Gates, thresholds, candidate order, round sizing and stopping rule are untouched."""
import sys
from pathlib import Path

F = Path.home() / "Do_with_collected_data/scdf/continuation/m1v2_1/stop_screen_v21.py"
src = F.read_text()

# ---- 1. replace run_round()
a = src.index("def run_round(name, gt_units, jobs):")
b = src.index("\n\n\ndef cmd_drive(a):")
NEW_RUN_ROUND = '''# ------------------------------------------------------------------ incident I-1 (2026-11-20): bounded retry for technical hangs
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
                                "expansion attempt toward the cap exactly as in the frozen code"}'''
src = src[:a] + NEW_RUN_ROUND + src[b:]

# ---- 2. separate exclusion bookkeeping in outputs
old1 = '''    an = OUT / "analysis"
    R.to_json(an / "screen_encounters.json", orient="records", indent=1)'''
new1 = '''    R["exclusion_type"] = np.where(R["class"] == "EXCLUDED_ONLINE_ERROR", "technical",
                                   np.where(R["class"].isin(["EXCLUDED", "EXCLUDED_NO_ELIGIBLE_POSES"]), "scientific", ""))
    an = OUT / "analysis"
    R.to_json(an / "screen_encounters.json", orient="records", indent=1)'''
old2 = '''    ep = FROZEN / "encounter_list.json"
    if ep.exists():'''
new2 = '''    res.update(tech_summary(R))
    ep = FROZEN / "encounter_list.json"
    if ep.exists():'''
for o, n in ((old1, new1), (old2, new2)):
    assert src.count(o) == 1, o
    src = src.replace(o, n)
compile(src, str(F), "exec")
F.write_text(src)
print("patched", F)
