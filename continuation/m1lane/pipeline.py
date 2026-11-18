#!/usr/bin/env python3
"""Full M1-Lane experiment: resumable, idempotent pipeline under the frozen pilot protocol P1.

Commands (python -m continuation.m1lane.pipeline <cmd> --config full|smoke):
  run-all                orchestrator (any env with numpy/pandas): freeze -> acquire -> validate_a -> infer ->
                         validate_b -> evaluate -> report; stage markers, STATUS.json, timestamped logs; stops on gate failure
  status                 print progress (safe to run any time)
  freeze --port P        (scdf-carla, needs a CARLA server) route screening, seeded split, rows, GT, batches, protocol
  worker --gpu G --port P  (scdf-carla) render this GPU's batches, one fresh CARLA server per batch, retries
  render-batch --batch B --port P  (scdf-carla) one batch into <dir>.partial -> verify -> atomic rename -> manifest
  validate-a             (scdf-carla) completeness, PNG hashes, camera geometry, image features, image render stability
  infer                  (scdf-ufld) frozen UFLD-v2 on every render, per-route checkpoints, determinism subset
  validate-b             (scdf-carla) labels, label/UFLD render stability, clear sanity
  evaluate --run K       (scdf-carla) lane metrics + pre-registered monitoring evaluation (calibration -> evaluation routes)
  compare                byte-identity of evaluate run_1 / run_2
  report                 (scdf) figures + markdown report
Never overwrites: frozen files are made read-only, renders are written to *.partial and renamed once, stale partial
outputs are moved to <root>/stale/, completed outputs are never rewritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RC = REPO / "results_continuation"
HOME = Path.home()
PY = {e: str(HOME / f"miniconda3/envs/{e}/bin/python") for e in ("scdf-carla", "scdf-ufld", "scdf")}
CARLA_ROOT = HOME / "Do_with_collected_data/third_party/carla_0.9.16"
CARLA_SH = CARLA_ROOT / "CARLA/CarlaUE4.sh"
UFLD_ROOT = HOME / "Do_with_collected_data/third_party/Ultra-Fast-Lane-Detection-v2"
PILOT = RC / "m1_lane_pilot"
INV = RC / "m1_inventory/lanes/lane_routes_selected.csv"
M0 = RC / "monitoring/m0"
GATE_FAIL = 3
TARGETS = [9, 15, 21, 25]
SUPPORT = {"min_fail": 30, "min_ok": 30, "min_routes_with_fail": 3, "min_towns_with_fail": 2}
A0, AS = 0.42 * 720, (1.0 - 0.42) * 720 / 71
CODE = ["continuation/m1lane/pipeline.py", "continuation/m1lane/report.py", "continuation/m1/lane_pilot.py", "continuation/m1/lane_pilot_analyze.py",
        "continuation/m1/render.py", "carla/collect_data.py", "continuation/lane_eval/geometry.py",
        "continuation/lane_eval/run_ufld_l1.py", "continuation/monitoring/m0.py"]
CONFIGS = {
    "full": {"root": "m1_lane", "fogs": [0, 15, 30, 45, 60, 75, 90], "n_poses": 100, "n_cal": 4, "n_eval": 12,
             "min_elig_25": 30, "repeat_frac": 0.2, "max_per_town": 5, "min_towns": 3, "seed": 20261118,
             "enforce_gates": True, "bootstrap": 2000, "ports": {0: 2000, 1: 2010}},
    "smoke": {"root": "m1_lane_smoke", "fogs": [0, 90], "n_poses": 6, "n_cal": 2, "n_eval": 3,
              "min_elig_25": 1, "repeat_frac": 0.2, "max_per_town": 5, "min_towns": 2, "seed": 20261118,
              "enforce_gates": False, "bootstrap": 50, "ports": {0: 2000, 1: 2010}},
}
GATES = {
    "F1_routes": "the seeded draw yields n_eval evaluation routes, each with >= min_elig_25 eligible frames in the 25 m band, "
                 "<= max_per_town per town, distinct roads within a town, from >= min_towns towns; otherwise STOP before acquisition",
    "VA1_completeness": "every planned batch has a manifest and n_poses PNGs that decode at 1280x720; every PNG SHA-256 "
                        "re-computed on disk equals the manifest",
    "VA2_geometry": "frozen route CSV and GT hashes unchanged; camera position of every rendered frame within 1e-3 m of the "
                    "pose computed from the frozen route (vehicle pose x camera mount)",
    "VA3_render_stability_images": {"rule": "repeat batches, session 2 vs session 1: P95 over poses of |s1 - s2| / "
                                            "|s_fog0 - s_fog90| (session 1, same route and pose) <= 0.05",
                                    "scores": ["contrast", "darkchannel", "spectrum"], "max_p95": 0.05},
    "VB1_render_stability_labels": {"rule": "repeat batches, eligible cells: label flips <= 1 % of cells and <= 5 % of "
                                            "failures (<= 1 flip if mean failures < 20); UFLD success flips <= 1 % of cells",
                                    "max_frac_cells": 0.01, "max_frac_failures": 0.05, "ufld_success_max_frac": 0.01},
    "VB2_sanity": {"rule": "clear-weather availability at the 9 m row >= 0.9 on every route (session 1)", "min": 0.9},
    "VB3_inference": "UFLD checkpoint SHA-256 and strict load (S1) pass; inference re-run on a fixed subset of 64 images "
                     "reproduces lane x positions, p_exist and margins exactly",
    "VB4_leakage": "score tables carry no GT / label / geometry column; normalisation and alert thresholds use calibration "
                   "routes only; calibration and evaluation route sets disjoint (checked inside evaluate; STOP if violated)",
    "on_failure": "STATUS = STOPPED_GATE_FAIL naming the gate; all data kept; later stages not run",
}
MONITORS = {  # name: (family, deployable, primary)
    "img_contrast": ("image_only", True, True),
    "img_darkchannel": ("image_only", True, True),
    "img_specdist": ("image_only", True, True),
    "img_brightness_absz": ("image_only", True, True),
    "lane_pexist_far": ("decision_coupled", True, True),
    "lane_margin_far": ("decision_coupled", True, True),
    "lane_width_instability": ("output_consistency", True, True),
    "lane_reach": ("output_derived", True, False),
    "fog_oracle": ("oracle", False, True),
    "distance_oracle": ("oracle", False, True),
    "random": ("random_baseline", True, True),
}
ANALYSIS_PLAN = {
    "units": "cell = (route, fog, pose, distance target); frame = (route, fog, pose); session 1 renders are primary; "
             "session 2 (repeat batches) is used only for render-stability gates and render-unstable sensitivity",
    "labels": "eligible cells only (E1 crossing inside image, E2 target segment non-junction, E3 both map markings present "
              "at target, E4 |camera range - target| <= 0.5 m); fail = NOT(available AND geometrically valid AND "
              "|centre error| <= 0.30 m); available = both ego boundaries decoded, inside image, left < right; valid = width "
              "0.5-1.5 x GT width and left < GT centre < right (L1 rule)",
    "split": "calibration routes (= the 4 pilot routes) used only for monitor normalisation and alert thresholds; all "
             "reported performance / monitoring metrics on the 12 held-out evaluation routes; never pooled with M0/L1",
    "lane_metrics": {"availability": "share of eligible cells with available output",
                     "conditional_geometric_error": "median and P90 of |centre error| (m) among available and valid cells",
                     "failure_prevalence": "per fog x distance (pooled evaluation routes, route-bootstrap 95 % CI), per route, "
                                           "per town",
                     "missing_share_H1": "share of failures with no available output",
                     "reliable_range": "per route x fog: largest distance target d such that every assessable target <= d "
                                       "(>= 10 eligible cells) has failure rate <= 0.10; '<9' if the 9 m target fails; "
                                       "targets with < 10 eligible cells are skipped"},
    "monitors": {"img_contrast": "- grey-level std (full image)", "img_darkchannel": "mean dark channel (15x15)",
                 "img_specdist": "L1 distance of the normalised radial log-power spectrum to the mean spectrum of "
                                 "calibration-route clear frames",
                 "img_brightness_absz": "|z| of mean grey level vs calibration-route clear frames",
                 "lane_pexist_far": "1 - mean UFLD p_exist over row anchors 17-24, ego lanes 1,2 (decision-coupled)",
                 "lane_margin_far": "- mean loc_row top1-top2 logit margin, same anchors (decision-coupled)",
                 "lane_width_instability": "|w_i - median(w_{i-4..i-1})| / median at the route's 21 m row along the pose "
                                           "sequence (1 if no output at i, 0 if no previous output) (output-consistency)",
                 "lane_reach": "secondary: furthest valid anchor index (larger = shorter reach)",
                 "fog_oracle": "fog severity (oracle, not deployable)", "distance_oracle": "camera range of the cell (oracle)",
                 "random": "numpy default_rng(seed) uniform per cell"},
    "families": "image_only (independent of the lane model) / decision_coupled (lane-model internals) / output_consistency "
                "/ oracle / random are reported in separate tables, never ranked together",
    "normalisation": "z = (s - mean) / sd over calibration-route clear session-1 frames (sd floor 1e-12)",
    "strata": "primary: fog x distance target; secondary: distance pooled over fogs, fog pooled over distances, all pooled",
    "support_rule": ">= 30 failures and >= 30 non-failures pooled over evaluation routes AND failures in >= 3 evaluation "
                    "routes from >= 2 towns; otherwise UNSUPPORTED (counts reported, no metric claims)",
    "metrics": "AUROC (ties averaged), AUPRC (average precision, ties grouped) with prevalence, risk-coverage (AURC, oracle "
               "AURC, excess AURC, selective risk at 80/90/95 % coverage), realised alert rates",
    "uncertainty": "route-level cluster bootstrap over evaluation routes (B = bootstrap, seed + stratum index), percentile "
                   "95 % CI; paired differences vs fog oracle, distance oracle and random on the same replicates",
    "alerts": "threshold = (1 - alpha) quantile ('higher') of calibration clear z; alpha 0.01/0.05/0.10; frame-level realised "
              "alert rate per fog on evaluation routes (clear = H3 budget inflation, route-bootstrap CI); cell-level recall, "
              "false-alert rate, precision per fog x distance",
    "sensitivity": ["leave-one-town-out (evaluation towns)", "per-route AUROC where a route has >= 5 of each class",
                    "near-tie cells excluded", "render-unstable cells (label differs across repeat sessions) excluded"],
    "hypotheses": {"H1": "lane failures are predominantly missing outputs", "H2": "image-only monitors vs fog / distance "
                   "oracles within supported strata", "H3": "clear-weather alert budget is preserved on new routes",
                   "H6": "failures concentrate at far rows in fog"},
    "determinism": "evaluate is run twice in separate processes; every output file must be byte-identical",
}


# ------------------------------------------------------------------ utilities
def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(*a):
    print(f"[{now()}]", *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def atomic_write(p, text):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp{os.getpid()}")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def write_json(p, obj):
    atomic_write(p, json.dumps(obj, indent=1, default=_js, sort_keys=False))


def write_csv(df, p):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp{os.getpid()}")
    df.to_csv(tmp, index=False, compression="gzip" if p.name.endswith(".gz") else None)
    os.replace(tmp, p)


def read_json(p):
    return json.loads(Path(p).read_text())


class Paths:
    def __init__(self, cfg):
        self.root = RC / cfg["root"]
        for k in ("frozen", "renders", "manifests", "state", "logs", "validation", "inference", "analysis", "report", "stale"):
            setattr(self, k, self.root / k)
        self.protocol = self.frozen / "protocol_frozen.json"
        self.status = self.root / "STATUS.json"


def move_stale(P, path):
    P.stale.mkdir(parents=True, exist_ok=True)
    dst = P.stale / f"{path.name}__{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{os.getpid()}"
    os.rename(path, dst)
    log("moved stale", path, "->", dst)


def make_readonly(d):
    for p in Path(d).rglob("*"):
        if p.is_file():
            os.chmod(p, 0o444)


def code_hashes():
    return {p: sha(REPO / p) for p in CODE}


def load_frozen(P):
    fz = read_json(P.protocol)
    cur = code_hashes()
    bad = [p for p, h in fz["code_sha256"].items() if cur.get(p) != h]
    if bad:
        raise SystemExit(f"code changed after freezing: {bad}")
    for r in fz["routes"]:
        if sha(P.frozen / "routes" / f"{r['route']}_route.csv") != r["route_csv_sha256"]:
            raise SystemExit(f"route csv changed: {r['route']}")
    if sha(P.frozen / "gt_eligibility.csv") != fz["gt_eligibility_sha256"]:
        raise SystemExit("gt_eligibility.csv changed")
    return fz


def batch_dir(P, b):
    return P.renders / b["route"] / f"fog{b['fog']:02d}" / f"session_{b['session']}"


def gate_exit(cfg, name, info):
    log(f"GATE {name}: {'PASS' if info.get('PASS') else 'FAIL'}")
    if not info.get("PASS"):
        if cfg["enforce_gates"]:
            log(f"STOP: gate {name} failed")
            sys.exit(GATE_FAIL)
        log(f"(smoke config: gate {name} failure recorded, not enforced)")


# ------------------------------------------------------------------ CARLA server control
def port_listening(port):
    out = subprocess.run(["ss", "-ltnH"], capture_output=True, text=True).stdout
    return any(line.split()[3].endswith(f":{port}") for line in out.splitlines() if len(line.split()) >= 4)


def carla_pids(port):
    tok = f"-carla-rpc-port={port}"
    pids = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            args = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if tok.encode() in args and d.stat().st_uid == os.getuid():
            pids.append(int(d.name))
    return pids


def server_stop(P, port):
    pidf = P.state / f"server_{port}.pid"
    if pidf.exists():
        try:
            os.killpg(int(pidf.read_text().strip()), signal.SIGTERM)
        except (ProcessLookupError, ValueError, PermissionError):
            pass
        time.sleep(4)
    for pid in carla_pids(port):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if pidf.exists():
        pidf.unlink()
    for _ in range(60):
        if not port_listening(port) and not carla_pids(port):
            return True
        time.sleep(1)
    log(f"WARNING port {port} still busy after stop")
    return False


def server_start(P, port, gpu, logfile):
    server_stop(P, port)
    env = dict(os.environ, VK_ICD_FILENAMES="/usr/share/vulkan/icd.d/nvidia_icd.json")
    lf = open(logfile, "ab")
    p = subprocess.Popen([str(CARLA_SH), "-RenderOffScreen", "-nosound", f"-carla-rpc-port={port}", f"-graphicsadapter={gpu}"],
                         stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
    lf.close()
    P.state.mkdir(parents=True, exist_ok=True)
    atomic_write(P.state / f"server_{port}.pid", str(p.pid))
    for _ in range(240):
        if p.poll() is not None:
            raise RuntimeError(f"CARLA server exited early (rc {p.returncode})")
        if port_listening(port):
            time.sleep(5)
            return p.pid
        time.sleep(1)
    raise RuntimeError(f"CARLA server on port {port} did not listen within 240 s")


# ------------------------------------------------------------------ freeze
def fixed_rows(LP, route, n):
    cand = list(range(380, 530))
    rng_ = np.array([[g.get("camera_range_m", np.nan) for g in LP.gt_for_pose(route, k, cand)] for k in range(0, n, 6)])
    med = np.nanmedian(rng_, axis=0)
    rows = {t: int(cand[int(np.nanargmin(np.abs(med - t)))]) for t in TARGETS}
    return rows, {t: float(med[cand.index(y)]) for t, y in rows.items()}


def gt_table(LP, route, rows, n, rid, town):
    out = []
    inv = {y: t for t, y in rows.items()}
    for k in range(n):
        for g in LP.gt_for_pose(route, k, list(rows.values())):
            t = inv[g["row_y"]]
            elig = (g["crossing"] == 1 and 0 <= g.get("gt_x", -1) < 1280 and g.get("target_junction", 1) == 0
                    and g.get("target_markings", 0) == 1 and abs(g.get("camera_range_m", 1e9) - t) <= 0.5)
            out.append({"route": rid, "town": town, "pose": k, "target_m": t, **g, "eligible": int(elig)})
    return out


def cmd_freeze(cfg, a):
    from continuation.m1 import lane_pilot as LP
    from continuation.m1 import render as RN
    P = Paths(cfg)
    if P.protocol.exists():
        log("already frozen:", P.protocol)
        return
    part = P.root / "frozen.partial"
    if part.exists():
        move_stale(P, part)
    (part / "routes").mkdir(parents=True)
    (part / "routes_screened").mkdir()
    n = cfg["n_poses"]
    pil = read_json(PILOT / "protocol_frozen.json")
    pilot_all = pil["routes"]
    cal = [{"route": f"C{i + 1}_{r['town']}", "pilot_route": r["route"], "town": r["town"], "road_id": int(r["road_id"]),
            "lane_id": int(r["lane_id"]), "x": float(r["start_xy"][0]), "y": float(r["start_xy"][1]), "role": "calibration"}
           for i, r in enumerate(pilot_all[:cfg["n_cal"]])]
    sel = pd.read_csv(INV)
    sel = sel[sel.tier == "straight10"].sort_values(["town", "yaw_span", "road_id", "lane_id", "x"]).reset_index(drop=True)

    def is_pilot(r):
        return any(r.town == p["town"] and int(r.road_id) == int(p["road_id"]) and int(r.lane_id) == int(p["lane_id"])
                   and abs(r.x - p["start_xy"][0]) < 0.5 and abs(r.y - p["start_xy"][1]) < 0.5 for p in pilot_all)
    pil_mask = sel.apply(is_pilot, axis=1)
    if int(pil_mask.sum()) != len(pilot_all):
        raise SystemExit(f"pilot routes not all found in inventory ({int(pil_mask.sum())})")
    cands = sel[(~sel.town.str.startswith("Town10HD")) & ~pil_mask]
    items = cal + [{"route": f"cand_{i:02d}", "town": r.town, "road_id": int(r.road_id), "lane_id": int(r.lane_id),
                    "x": float(r.x), "y": float(r.y), "yaw_span": float(r.yaw_span), "role": "candidate"}
                   for i, r in cands.iterrows()]
    log(f"screening {len(cal)} calibration + {len(items) - len(cal)} candidate routes")
    c = LP.client(a.port)
    screen, gts, rdfs = [], {}, {}
    for town in sorted({it["town"] for it in items}):
        w = LP.sync(c, town)
        m = w.get_map()
        for it in [x for x in items if x["town"] == town]:
            try:
                route = LP.route_points(m, it["x"], it["y"], it["road_id"], it["lane_id"])
                rows, med = fixed_rows(LP, route, n)
                g = gt_table(LP, route, rows, n, it["route"], town)
                gd = pd.DataFrame(g)
                el = gd[gd.eligible == 1].groupby("target_m").size().reindex(TARGETS, fill_value=0)
                ok, err = True, ""
            except Exception as e:  # noqa: BLE001 - recorded, candidate excluded
                route, rows, med, g, ok, err = None, {}, {}, [], False, repr(e)
                el = pd.Series(0, index=TARGETS)
            rec = {**it, "rows": rows, "median_range_at_rows": med, "built": ok, "error": err,
                   **{f"elig_{t}": int(el[t]) for t in TARGETS},
                   "junction_points": int(route.is_junction.sum()) if ok else None,
                   "marked_frac_route": float(route.markings_present.mean()) if ok else None}
            screen.append(rec)
            if ok:
                rdfs[it["route"]] = route
                gts[it["route"]] = g
            log(f"  {it['route']} {town} road {it['road_id']} lane {it['lane_id']}: rows {rows} eligible {dict(el)} {err}")
        RN.restore(w)
    scr = pd.DataFrame(screen)
    write_csv(scr.drop(columns=["rows", "median_range_at_rows"]).assign(rows=scr.rows.map(json.dumps)), part / "route_screen.csv")
    # ---- seeded draw of evaluation routes (stratified by town, round robin)
    rng = np.random.default_rng(cfg["seed"])
    ok = scr[(scr.role == "candidate") & scr.built & (scr.elig_25 >= cfg["min_elig_25"])]
    towns = sorted(ok.town.unique())
    order = [str(t) for t in rng.permutation(towns)] if towns else []
    pools = {t: [str(x) for x in rng.permutation(ok[ok.town == t].route.tolist())] for t in towns}
    chosen, used_roads, cnt = [], {t: set() for t in towns}, {t: 0 for t in towns}
    while len(chosen) < cfg["n_eval"]:
        prog = False
        for t in order:
            if len(chosen) >= cfg["n_eval"] or cnt[t] >= cfg["max_per_town"]:
                continue
            for rid in pools[t]:
                road = int(ok.loc[ok.route == rid, "road_id"].iloc[0])
                if rid not in chosen and road not in used_roads[t]:
                    chosen.append(rid); used_roads[t].add(road); cnt[t] += 1; prog = True
                    break
        if not prog:
            break
    n_towns = len({t for t in towns if cnt[t] > 0})
    f1 = {"eligible_candidates": int(len(ok)), "candidates_screened": int((scr.role == "candidate").sum()),
          "eligible_by_town": ok.groupby("town").size().to_dict(), "chosen": chosen, "chosen_by_town": cnt,
          "n_towns": n_towns, "town_order": order,
          "PASS": bool(len(chosen) == cfg["n_eval"] and n_towns >= cfg["min_towns"])}
    write_json(part / "F1_route_gate.json", f1)
    if not f1["PASS"]:
        bad = P.root / f"freeze_failed_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
        os.rename(part, bad)
        log("F1 FAIL: insufficient eligible evaluation routes", json.dumps(f1, default=_js))
        sys.exit(GATE_FAIL)
    sc = ok.set_index("route")
    evals = sorted(chosen, key=lambda r: (sc.loc[r, "town"], r))
    final, gt_rows = [], []
    for it in cal:
        final.append({**it, "source_id": it["pilot_route"]})
    for i, cid in enumerate(evals):
        r = sc.loc[cid]
        final.append({"route": f"E{i + 1:02d}_{r.town}", "source_id": cid, "town": r.town, "road_id": int(r.road_id),
                      "lane_id": int(r.lane_id), "x": float(r.x), "y": float(r.y), "role": "evaluation"})
    for fr in final:
        s = scr[scr.route == fr["source_id"] if fr["role"] == "evaluation" else scr.route == fr["route"]].iloc[0]
        src = fr["source_id"] if fr["role"] == "evaluation" else fr["route"]
        rdf = rdfs[src]
        rdf.to_csv(part / "routes" / f"{fr['route']}_route.csv", index=False)
        fr.update({"rows": {str(t): int(y) for t, y in s.rows.items()},
                   "median_range_at_rows": {str(t): v for t, v in s.median_range_at_rows.items()},
                   "eligible_cells": {str(t): int(s[f"elig_{t}"]) for t in TARGETS},
                   "route_csv_sha256": sha(part / "routes" / f"{fr['route']}_route.csv")})
        gt_rows += [{**g, "route": fr["route"]} for g in gts[src]]
        if src not in [f_["route"] for f_ in final]:
            pass
    for cid, rdf in rdfs.items():
        if cid.startswith("cand_"):
            rdf.to_csv(part / "routes_screened" / f"{cid}_route.csv", index=False)
    gt = pd.DataFrame(gt_rows)
    gt.to_csv(part / "gt_eligibility.csv", index=False)
    # ---- batches: session 1 for every route x fog; seeded repeats (session 2, other GPU)
    B, i = [], 0
    for fr in final:
        for f in cfg["fogs"]:
            B.append({"batch": f"{fr['route']}__fog{f:02d}__s1", "route": fr["route"], "town": fr["town"], "fog": f,
                      "session": 1, "gpu": i % 2})
            i += 1
    rng2 = np.random.default_rng(cfg["seed"] + 1)
    n_rep = math.ceil(cfg["repeat_frac"] * len(B))
    if n_rep >= len(final):
        picks = []
        for fr in final:
            idx = [j for j, b in enumerate(B) if b["route"] == fr["route"]]
            picks.append(int(idx[int(rng2.integers(len(idx)))]))
        rest = [j for j in range(len(B)) if j not in picks]
        picks += [int(x) for x in rng2.choice(rest, n_rep - len(picks), replace=False)]
    else:
        picks = [int(x) for x in rng2.choice(len(B), n_rep, replace=False)]
    for j in sorted(picks):
        b = B[j]
        B.append({**b, "batch": b["batch"][:-3] + "__s2", "session": 2, "gpu": 1 - b["gpu"]})
    for k, b in enumerate(B):
        b["order"] = k
    write_csv(pd.DataFrame(B), part / "batches_planned.csv")
    envs = {}
    for e in ("scdf-carla", "scdf-ufld", "scdf"):
        envs[e] = hashlib.sha256(subprocess.check_output([PY[e], "-m", "pip", "freeze"])).hexdigest()
    from continuation.m1.lane_pilot import P1
    fz = {"frozen_utc": now(), "config_name": a.config, "config": cfg, "status": "frozen before acquisition",
          "P1": {**P1, "n_poses": n, "order": f"far-to-near along the route = driving direction, pose 0 -> {n - 1}"},
          "fogs": cfg["fogs"], "n_poses": n, "pose_step_m": 0.5, "route_length_m": 95.0,
          "distance_targets_m": TARGETS, "band_half_m": 0.5,
          "rows_rule": "per route and target, the integer image row in 380-529 whose median camera range over poses 0, 6, "
                       "12, ... is closest to the target (geometry only)",
          "eligibility": "E1 crossing inside image, E2 target segment non-junction, E3 both markings present at target "
                         "(map), E4 |camera range - target| <= 0.5 m",
          "route_selection": {
              "calibration": "the 4 pilot routes (one per Town03-06), pilot data never enter evaluation",
              "candidates": "tier straight10 of m1_inventory lane_routes_selected.csv minus pilot routes minus Town10HD "
                            "(development town); routes rebuilt from the CARLA map (geometry only, no rendering)",
              "evaluation_draw": f"candidates with >= {cfg['min_elig_25']} eligible 25 m cells; seeded (seed {cfg['seed']}) "
                                 "town order and per-town candidate order; round robin over towns, distinct roads within "
                                 f"a town, <= {cfg['max_per_town']} per town, until {cfg['n_eval']} routes",
              "repeats": f"ceil({cfg['repeat_frac']} x session-1 batches) repeat batches (seed {cfg['seed'] + 1}): one per "
                         "route, the rest drawn uniformly; rendered in an independent fresh session on the other GPU"},
          "F1_route_gate": f1, "routes": final, "n_batches": len(B), "n_renders": len(B) * n, "batches": B,
          "gt_eligibility_sha256": sha(part / "gt_eligibility.csv"),
          "route_screen_sha256": sha(part / "route_screen.csv"),
          "eligible_cells_per_route_target": gt.groupby(["route", "target_m"]).eligible.sum().astype(int).unstack().to_dict("index"),
          "gates": GATES, "monitors": {k: dict(zip(("family", "deployable", "primary"), v)) for k, v in MONITORS.items()},
          "analysis_plan": ANALYSIS_PLAN, "support_rule": SUPPORT,
          "code_sha256": code_hashes(), "env_pip_freeze_sha256": envs,
          "inputs_sha256": {str(INV.relative_to(REPO)): sha(INV),
                            str((PILOT / "protocol_frozen.json").relative_to(REPO)): sha(PILOT / "protocol_frozen.json")},
          "carla": {"version": (CARLA_ROOT / "CARLA/VERSION").read_text().strip(),
                    "server_version": c.get_server_version(),
                    "archives_sha256": {f.name: f.read_text().split()[0] for f in CARLA_ROOT.glob("*.sha256")}},
          "ufld_checkpoint_sha256": "956616371ee758551c455d28c1c8a9732b39d7fbd85bc70b9869424a5121f967",
          "not_done": "no training, no STOP experiments, no threshold changes after freezing, no pooling with M0/L1"}
    write_json(part / "protocol_frozen.json", fz)
    make_readonly(part)
    os.rename(part, P.frozen)
    log("FROZEN", P.protocol, f"{len(final)} routes, {len(B)} batches, {len(B) * n} renders")
    log("evaluation routes:", [(f["route"], f["source_id"], f["eligible_cells"]["25"]) for f in final if f["role"] == "evaluation"])


# ------------------------------------------------------------------ acquisition
def expected_cam(route_row):
    from continuation.lane_eval import geometry as G
    r = route_row
    m = G.carla_matrix(r.x, r.y, r.z + 0.25, r.pitch, r.yaw, r.roll) @ G.carla_matrix(1.5, 0, 1.7, 0, 0, 0)
    return m[:3, 3]


def verify_batch_dir(d, b, route, n):
    """Returns dict with checks; raises nothing."""
    from PIL import Image
    res = {"n_expected": n}
    fr = pd.read_csv(d / "frames_rendered.csv", dtype={"name": str})
    res["n_rows"] = len(fr)
    names_ok = fr.name.tolist() == [f"{k:03d}" for k in range(n)]
    hashes, bad_hash, bad_size, cam_err = {}, [], [], []
    for _, r in fr.iterrows():
        p = d / f"{r['name']}.png"
        if not p.exists():
            bad_hash.append(r["name"]); continue
        h = sha(p)
        hashes[f"{r['name']}.png"] = h
        if h != r.png_sha256:
            bad_hash.append(r["name"])
        with Image.open(p) as im:
            if im.size != (1280, 720):
                bad_size.append(r["name"])
        e = expected_cam(route.iloc[int(r["name"])])
        cam_err.append(float(np.linalg.norm(e - np.array([r.cam_x, r.cam_y, r.cam_z]))))
    res.update({"names_ok": names_ok, "bad_hash": bad_hash, "bad_size": bad_size,
                "max_cam_err_m": max(cam_err) if cam_err else None, "png_sha256": hashes,
                "frames_rendered_sha256": sha(d / "frames_rendered.csv")})
    res["ok"] = bool(len(fr) == n and names_ok and not bad_hash and not bad_size and cam_err and max(cam_err) <= 1e-3)
    return res


def write_manifest(P, b, d, meta, ver, extra):
    mf = P.manifests / f"{b['batch']}.json"
    if mf.exists():
        return
    write_json(mf, {"batch": b, "dir": str(d.relative_to(P.root)), "meta": meta, "verification": ver, **extra,
                    "manifest_utc": now()})
    os.chmod(mf, 0o444)


def batch_done(P, b):
    return (P.manifests / f"{b['batch']}.json").exists() and batch_dir(P, b).exists()


def cmd_render_batch(cfg, a):
    from continuation.m1 import lane_pilot as LP
    P = Paths(cfg)
    fz = load_frozen(P)
    b = [x for x in fz["batches"] if x["batch"] == a.batch][0]
    n = cfg["n_poses"]
    final = batch_dir(P, b)
    route = pd.read_csv(P.frozen / "routes" / f"{b['route']}_route.csv")
    if batch_done(P, b):
        log("already complete", b["batch"]); return
    if final.exists():                       # rendered + renamed, manifest missing (crash): verify, never re-render
        ver = verify_batch_dir(final, b, route, n)
        if not ver["ok"]:
            raise SystemExit(f"final dir {final} exists but fails verification; not overwritten")
        write_manifest(P, b, final, read_json(final / "meta.json"), ver, {"recovered": True})
        log("recovered manifest", b["batch"]); return
    part = final.with_name(final.name + ".partial")
    if part.exists():
        move_stale(P, part)
    frames = [(f"{k:03d}", LP.pose_frame(route.iloc[k])) for k in range(n)]
    t0 = now()
    meta = LP.run_batch(LP.client(a.port), b["town"], frames, part, b["fog"])
    ver = verify_batch_dir(part, b, route, n)
    if not ver["ok"]:
        raise SystemExit(f"verification failed for {b['batch']}: { {k: v for k, v in ver.items() if k != 'png_sha256'} }")
    make_readonly(part)
    os.rename(part, final)
    write_manifest(P, b, final, meta, ver, {"render_start_utc": t0, "port": a.port, "gpu": b["gpu"], "attempt": a.attempt,
                                            "pid": os.getpid()})
    log(f"done {b['batch']} {meta['seconds']} s max_cam_err {ver['max_cam_err_m']:.2e}")


def cmd_worker(cfg, a):
    P = Paths(cfg)
    fz = load_frozen(P)
    mine = sorted([b for b in fz["batches"] if b["gpu"] == a.gpu], key=lambda b: b["order"])
    state = P.state / f"worker_gpu{a.gpu}.json"
    st = {"gpu": a.gpu, "port": a.port, "pid": os.getpid(), "started_utc": now(), "planned": len(mine), "done": 0,
          "failed": [], "current": None}
    consecutive_fail = 0
    timeout = 600 + 15 * cfg["n_poses"]
    for b in mine:
        if batch_done(P, b):
            st["done"] += 1; continue
        st["current"] = b["batch"]; st["updated_utc"] = now(); write_json(state, st)
        ok = False
        for attempt in range(1, 4):
            slog = P.logs / "carla" / f"server_{a.port}_{b['batch']}_a{attempt}.log"
            slog.parent.mkdir(parents=True, exist_ok=True)
            try:
                server_start(P, a.port, a.gpu, slog)
                log(f"[gpu{a.gpu}] {b['batch']} attempt {attempt}: server up")
                r = subprocess.run([PY["scdf-carla"], "-m", "continuation.m1lane.pipeline", "render-batch", "--config", a.config,
                                    "--batch", b["batch"], "--port", str(a.port), "--attempt", str(attempt)],
                                   cwd=REPO, timeout=timeout, stdout=sys.stdout, stderr=subprocess.STDOUT,
                                   env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
                rc = r.returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
            except Exception as e:  # noqa: BLE001
                rc = repr(e)
            finally:
                server_stop(P, a.port)
            if batch_done(P, b):
                ok = True; break
            log(f"[gpu{a.gpu}] {b['batch']} attempt {attempt} failed (rc {rc})")
        if ok:
            st["done"] += 1; consecutive_fail = 0
        else:
            st["failed"].append(b["batch"]); consecutive_fail += 1
        st["updated_utc"] = now(); write_json(state, st)
        if consecutive_fail >= 3:
            log(f"[gpu{a.gpu}] 3 consecutive batches failed; worker aborts")
            break
    st["current"] = None; st["finished_utc"] = now(); write_json(state, st)
    log(f"[gpu{a.gpu}] finished: {st['done']}/{st['planned']} done, failed {st['failed']}")
    sys.exit(0 if st["done"] == st["planned"] else 1)


# ------------------------------------------------------------------ validation A
def _img_job(args):
    import cv2
    path, key = args
    data = Path(path).read_bytes()
    h = hashlib.sha256(data).hexdigest()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape[:2] != (720, 1280):
        return key, h, None, None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255
    dark = cv2.erode(rgb.min(axis=2), np.ones((15, 15), np.uint8)).astype(np.float64) / 255
    p = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2)
    yy, xx = np.indices(g.shape); r = np.hypot(yy - 360, xx - 640).astype(int); m = r < 360
    prof = np.bincount(r[m], p[m], minlength=360) / np.maximum(np.bincount(r[m], minlength=360), 1)
    return key, h, {"contrast": float(g.std()), "darkchannel": float(dark.mean()), "brightness": float(g.mean())}, prof / prof.sum()


def cmd_validate_a(cfg, a):
    P = Paths(cfg)
    fz = load_frozen(P)
    out = P.validation / "validate_a.json"
    if out.exists():
        log("validate_a already done"); return
    n = cfg["n_poses"]
    missing, mf = [], {}
    for b in fz["batches"]:
        f = P.manifests / f"{b['batch']}.json"
        if not f.exists() or not batch_dir(P, b).exists():
            missing.append(b["batch"]); continue
        mf[b["batch"]] = read_json(f)
    jobs = []
    for b in fz["batches"]:
        if b["batch"] in mf:
            d = batch_dir(P, b)
            for k in range(n):
                jobs.append((str(d / f"{k:03d}.png"), (b["route"], b["fog"], b["session"], k, b["batch"])))
    log(f"validate_a: {len(jobs)} images, {len(missing)} missing batches")
    rows, profs, bad_hash, bad_dec = [], [], [], []
    with ProcessPoolExecutor(32) as ex:
        for key, h, f, prof in ex.map(_img_job, jobs, chunksize=16):
            route, fog, ses, k, bid = key
            if mf[bid]["verification"]["png_sha256"].get(f"{k:03d}.png") != h:
                bad_hash.append(f"{bid}/{k:03d}")
            if f is None:
                bad_dec.append(f"{bid}/{k:03d}"); continue
            rows.append({"route": route, "fog": fog, "session": ses, "pose": k, **f})
            profs.append(prof)
    F = pd.DataFrame(rows)
    PR = np.stack(profs) if profs else np.zeros((0, 360))
    P.validation.mkdir(parents=True, exist_ok=True)
    write_csv(F, P.validation / "image_features.csv")
    tmp = P.validation / f".image_profiles.tmp{os.getpid()}.npy"
    np.save(tmp, PR); os.replace(tmp, P.validation / "image_profiles.npy")
    cam = max((m["verification"]["max_cam_err_m"] for m in mf.values()), default=None)
    va1 = {"planned_batches": len(fz["batches"]), "manifests": len(mf), "missing": missing, "images_checked": len(jobs),
           "hash_mismatch": bad_hash[:50], "n_hash_mismatch": len(bad_hash), "decode_fail": bad_dec[:50]}
    va1["PASS"] = bool(not missing and not bad_hash and not bad_dec and len(jobs) == len(fz["batches"]) * n)
    va2 = {"max_cam_err_m": cam, "route_and_gt_hashes": "verified by load_frozen"}
    va2["PASS"] = bool(cam is not None and cam <= 1e-3)
    # VA3 image render stability on repeat batches
    idx = {(r.route, r.fog, r.session, r.pose): i for i, r in enumerate(F.itertuples())}
    fogs = cfg["fogs"]; lo, hi = min(fogs), max(fogs)
    pairs = []
    for (route, fog, ses, pose), i in idx.items():
        if ses != 2 or (route, fog, 1, pose) not in idx:
            continue
        j = idx[(route, fog, 1, pose)]
        c0, c9 = idx.get((route, lo, 1, pose)), idx.get((route, hi, 1, pose))
        if c0 is None or c9 is None:
            continue
        r = {"route": route, "fog": fog, "pose": pose}
        for s_ in ("contrast", "darkchannel", "brightness"):
            r[f"{s_}_n2s"] = abs(F.at[i, s_] - F.at[j, s_]) / max(abs(F.at[c0, s_] - F.at[c9, s_]), 1e-12)
        r["spectrum_n2s"] = float(np.abs(PR[i] - PR[j]).sum() / max(np.abs(PR[c0] - PR[c9]).sum(), 1e-12))
        pairs.append(r)
    pairs = pd.DataFrame(pairs)
    write_csv(pairs, P.validation / "repeat_image_pairs.csv")
    g3 = GATES["VA3_render_stability_images"]
    p95 = {s_: float(pairs[f"{s_}_n2s"].quantile(0.95)) for s_ in ("contrast", "darkchannel", "spectrum", "brightness")} if len(pairs) else {}
    va3 = {"pairs": len(pairs), "p95_noise_to_signal": p95, "max_p95": g3["max_p95"]}
    va3["PASS"] = bool(len(pairs) > 0 and all(p95[s_] <= g3["max_p95"] for s_ in g3["scores"]))
    res = {"utc": now(), "VA1_completeness": va1, "VA2_geometry": va2, "VA3_render_stability_images": va3,
           "PASS": bool(va1["PASS"] and va2["PASS"] and va3["PASS"])}
    write_json(out, res)
    log(json.dumps({k: (v["PASS"] if isinstance(v, dict) else v) for k, v in res.items()}))
    for g in ("VA1_completeness", "VA2_geometry", "VA3_render_stability_images"):
        gate_exit(cfg, g, res[g])


# ------------------------------------------------------------------ inference (scdf-ufld)
def _ufld_image(U, net, ucfg, tr, png, rows):
    import torch
    pred, w, h = U.infer(net, ucfg, tr, png)
    L = U.decode_lane(pred, 1, ucfg.row_anchor, w, h); R = U.decode_lane(pred, 2, ucfg.row_anchor, w, h)
    top = torch.topk(pred["loc_row"][0], 2, dim=0)
    margin = (top.values[0] - top.values[1]).numpy()            # (72, 4)
    pex = pred["exist_row"].softmax(1)[0, 1].numpy()               # (72, 4)
    valid = pred["exist_row"].argmax(1)[0].numpy()                 # (72, 4)
    vc = valid.sum(axis=0)
    cells = []
    for t, y in rows.items():
        lx, rx = U.x_at_y(L, float(y)), U.x_at_y(R, float(y))
        ka = int(np.clip(np.floor((y - A0) / AS), 0, 71)); kb = min(ka + 1, 71)
        nt = False
        for lane in (1, 2):
            nt |= bool(min(margin[ka, lane], margin[kb, lane]) < 0.01)
            nt |= bool(any(abs(pex[k, lane] - 0.5) < 0.01 and abs(A0 + k * AS - y) <= AS + 1e-6 for k in (ka, kb)))
            nt |= bool(vc[lane] in (36, 37))
        cells.append({"target_m": t, "row_y": y, "left_x": lx, "right_x": rx,
                      "success": int(lx is not None and rx is not None and lx < rx), "near_tie": int(nt)})
    reach = []
    for lane in (1, 2):
        ks = np.where(valid[:, lane] == 1)[0]
        reach.append(int(ks.min()) if len(ks) else 72)
    img = {"pexist_far": float(pex[17:25, 1:3].mean()), "margin_far": float(margin[17:25, 1:3].mean()),
           "reach": float(max(reach))}
    return cells, img, (pex, margin)


def cmd_infer(cfg, a):
    import torch
    from continuation.lane_eval import run_ufld_l1 as U
    P = Paths(cfg)
    fz = load_frozen(P)
    done = P.inference / "infer.json"
    if done.exists():
        log("infer already done"); return
    parts = P.inference / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    net, ucfg, s1 = U.s1_model(UFLD_ROOT)
    if not s1["S1_pass"]:
        write_json(P.inference / "infer_s1_fail.json", s1)
        gate_exit(cfg, "VB3_inference", {"PASS": False})
    tr = U.make_transform(ucfg)
    n = cfg["n_poses"]
    rows_of = {r["route"]: {int(t): int(y) for t, y in r["rows"].items()} for r in fz["routes"]}
    t0 = time.time()
    for r in fz["routes"]:
        rid = r["route"]
        fc, fi = parts / f"{rid}_cells.csv.gz", parts / f"{rid}_img.csv.gz"
        if fc.exists() and fi.exists():
            continue
        C, I = [], []
        for b in [b for b in fz["batches"] if b["route"] == rid]:
            d = batch_dir(P, b)
            for k in range(n):
                cells, img, _ = _ufld_image(U, net, ucfg, tr, d / f"{k:03d}.png", rows_of[rid])
                key = {"route": rid, "fog": b["fog"], "session": b["session"], "pose": k}
                C += [{**key, **c} for c in cells]
                I.append({**key, **img})
        write_csv(pd.DataFrame(I), fi)
        write_csv(pd.DataFrame(C), fc)
        log(f"infer {rid}: {len(I)} images ({time.time() - t0:.0f} s elapsed)")
    # VB3 determinism subset: first 64 images in batch order, recomputed and compared exactly
    sub = []
    for b in sorted(fz["batches"], key=lambda b: b["order"]):
        for k in range(n):
            sub.append((b, k))
    sub = sub[:64]
    allc = pd.concat([pd.read_csv(parts / f"{r['route']}_cells.csv.gz", float_precision="round_trip") for r in fz["routes"]], ignore_index=True)
    alli = pd.concat([pd.read_csv(parts / f"{r['route']}_img.csv.gz", float_precision="round_trip") for r in fz["routes"]], ignore_index=True)
    mism = 0
    for b, k in sub:
        cells, img, _ = _ufld_image(U, net, ucfg, tr, batch_dir(P, b) / f"{k:03d}.png", rows_of[b["route"]])
        s = allc[(allc.route == b["route"]) & (allc.fog == b["fog"]) & (allc.session == b["session"]) & (allc.pose == k)]
        for c in cells:
            o = s[s.target_m == c["target_m"]].iloc[0]
            for col in ("left_x", "right_x"):
                v0, v1 = o[col], c[col]
                if not ((pd.isna(v0) and v1 is None) or (v1 is not None and not pd.isna(v0) and float(f"{v1!r}") == float(v0))):
                    mism += 1
        oi = alli[(alli.route == b["route"]) & (alli.fog == b["fog"]) & (alli.session == b["session"]) & (alli.pose == k)].iloc[0]
        for col in ("pexist_far", "margin_far", "reach"):
            if float(f"{img[col]!r}") != float(oi[col]):
                mism += 1
    vb3 = {"S1": {k: s1[k] for k in ("sha256", "sha256_ok", "size_ok", "load_mode", "S1_pass")},
           "determinism_subset_images": len(sub), "mismatches": mism, "PASS": bool(s1["S1_pass"] and mism == 0),
           "images": int(len(alli)), "cells": int(len(allc)), "seconds": round(time.time() - t0, 1),
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    write_json(done, vb3)
    gate_exit(cfg, "VB3_inference", vb3)


# ------------------------------------------------------------------ validation B (labels)
def label_cells(df):
    L, R = df.left_x.astype(float), df.right_x.astype(float)
    av = L.notna() & R.notna() & (L >= 0) & (L < 1280) & (R >= 0) & (R < 1280) & (L < R)
    w = R - L
    gw = df.gt_right_x - df.gt_left_x
    valid = av & (w >= 0.5 * gw) & (w <= 1.5 * gw) & (L < df.gt_x) & (df.gt_x < R)
    err = ((L + R) / 2 - df.gt_x).abs() * df.m_per_px
    fail = ~(av & valid & (err <= 0.30))
    return av.astype(int), valid.astype(int), err.where(av), fail.astype(int)


def load_cells(P, fz):
    parts = P.inference / "parts"
    C = pd.concat([pd.read_csv(parts / f"{r['route']}_cells.csv.gz", float_precision="round_trip") for r in fz["routes"]], ignore_index=True)
    I = pd.concat([pd.read_csv(parts / f"{r['route']}_img.csv.gz", float_precision="round_trip") for r in fz["routes"]], ignore_index=True)
    return C, I


def cmd_validate_b(cfg, a):
    from continuation.m1 import lane_pilot_analyze as LPA
    P = Paths(cfg)
    fz = load_frozen(P)
    out = P.validation / "validate_b.json"
    if out.exists():
        log("validate_b already done"); return
    C, _ = load_cells(P, fz)
    gt = pd.read_csv(P.frozen / "gt_eligibility.csv")
    x = C.merge(gt.drop(columns=["town"]), on=["route", "pose", "target_m", "row_y"], how="left", validate="many_to_one")
    if x.eligible.isna().any():
        raise SystemExit("cells without GT")
    el = x[x.eligible == 1].copy()
    el["available"], el["geom_valid"], el["err_m"], el["fail"] = label_cells(el)
    av2, f2 = LPA.label(el)                     # cross-check against the pilot implementation
    same = bool((av2.values == el.available.values).all() and (f2.values == el.fail.values).all())
    role = {r["route"]: r["role"] for r in fz["routes"]}
    town = {r["route"]: r["town"] for r in fz["routes"]}
    el["role"] = el.route.map(role); el["town"] = el.route.map(town)
    keep = ["route", "role", "town", "fog", "session", "pose", "target_m", "row_y", "camera_range_m", "left_x", "right_x",
            "success", "near_tie", "available", "geom_valid", "err_m", "fail"]
    el = el[keep].sort_values(["route", "fog", "session", "pose", "target_m"]).reset_index(drop=True)
    # VB1 across repeat sessions
    k = ["route", "fog", "pose", "target_m"]
    s1, s2 = el[el.session == 1].set_index(k), el[el.session == 2].set_index(k)
    j = s1.join(s2, lsuffix="_1", rsuffix="_2", how="inner")
    j["label_flip"] = j.fail_1 != j.fail_2
    j["success_flip"] = j.success_1 != j.success_2
    n_cells, n_flip = len(j), int(j.label_flip.sum())
    n_fail = float((j.fail_1.sum() + j.fail_2.sum()) / 2)
    g1 = GATES["VB1_render_stability_labels"]
    if n_fail < 20:
        flips_ok = n_flip <= 1
    else:
        flips_ok = n_flip <= g1["max_frac_cells"] * n_cells and n_flip <= g1["max_frac_failures"] * n_fail
    succ = float(j.success_flip.mean()) if n_cells else float("nan")
    unstable = j[j.label_flip | j.success_flip].reset_index()
    write_csv(unstable, P.validation / "render_unstable_cells.csv")
    el["render_unstable"] = 0
    if len(unstable):
        u = unstable[unstable.label_flip][k].assign(_u=1)
        el = el.merge(u, on=k, how="left")
        el["render_unstable"] = el._u.fillna(0).astype(int)
        el = el.drop(columns="_u")
    el["repeated"] = el.set_index(k).index.isin(j.index).astype(int)
    write_csv(el, P.validation / "labels_eligible_cells.csv.gz")
    dx = np.r_[(j.left_x_1 - j.left_x_2).abs().dropna(), (j.right_x_1 - j.right_x_2).abs().dropna()] if n_cells else np.array([])
    vb1 = {"repeat_cell_pairs": n_cells, "failures_mean_per_session": n_fail, "label_flips": n_flip,
           "label_flip_frac_cells": n_flip / n_cells if n_cells else None,
           "label_flip_frac_failures": n_flip / n_fail if n_fail else None,
           "ufld_success_flips": int(j.success_flip.sum()), "ufld_success_flip_frac": succ,
           "dx_median_px": float(np.median(dx)) if len(dx) else None, "dx_p99_px": float(np.percentile(dx, 99)) if len(dx) else None,
           "dx_max_px": float(dx.max()) if len(dx) else None,
           "near_tie_among_flips": int(unstable[unstable.label_flip][["near_tie_1", "near_tie_2"]].max(axis=1).sum()) if len(unstable) else 0,
           "PASS": bool(n_cells > 0 and flips_ok and succ <= g1["ufld_success_max_frac"])}
    s1c = el[el.session == 1]
    av9 = s1c[(s1c.fog == 0) & (s1c.target_m == 9)].groupby("route").available.agg(["mean", "size"])
    vb2 = {"clear_availability_9m": {r: {"availability": float(v["mean"]), "n": int(v["size"])} for r, v in av9.iterrows()},
           "routes_without_9m_cells": sorted(set(role) - set(av9.index))}
    vb2["PASS"] = bool(len(av9) == len(role) and (av9["mean"] >= GATES["VB2_sanity"]["min"]).all())
    res = {"utc": now(), "label_impl_matches_pilot": same, "eligible_cells_session1": int(len(s1c)),
           "failures_session1": int(s1c.fail.sum()), "VB1_render_stability_labels": vb1, "VB2_sanity": vb2,
           "VB3_inference": read_json(P.inference / "infer.json")}
    res["PASS"] = bool(same and vb1["PASS"] and vb2["PASS"] and res["VB3_inference"]["PASS"])
    write_json(out, res)
    log(json.dumps({"VB1": vb1["PASS"], "VB2": vb2["PASS"], "same_impl": same, "cells_s1": len(s1c), "fail_s1": int(s1c.fail.sum())}))
    gate_exit(cfg, "label_implementation", {"PASS": same})
    gate_exit(cfg, "VB1_render_stability_labels", vb1)
    gate_exit(cfg, "VB2_sanity", vb2)


# ------------------------------------------------------------------ evaluation
def f_auroc(y, s):
    y = np.asarray(y, np.int64); s = np.asarray(s, np.float64)
    npos = int(y.sum()); nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return np.nan
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    cum = np.cumsum(cnt)
    r = (cum - (cnt - 1) / 2.0)[inv]
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def f_auprc(y, s):
    y = np.asarray(y, np.float64); s = np.asarray(s, np.float64)
    P_ = y.sum()
    if P_ == 0:
        return np.nan
    _, inv = np.unique(s, return_inverse=True)
    pos = np.bincount(inv, weights=y)[::-1]
    cnt = np.bincount(inv)[::-1]
    tp, nn = np.cumsum(pos), np.cumsum(cnt)
    prec, rec = tp / nn, tp / P_
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def rc_curve(y, s, grid):
    y = np.asarray(y, float); s = np.asarray(s, float); N = len(y)
    d = pd.DataFrame({"s": s, "y": y}).groupby("s", sort=True).y.agg(["sum", "size"])
    cum_n, cum_f = d["size"].cumsum().to_numpy(), d["sum"].cumsum().to_numpy()
    out = []
    for c in grid:
        target = c * N
        i = min(int(np.searchsorted(cum_n, target)), len(cum_n) - 1)
        prev_n = cum_n[i - 1] if i > 0 else 0
        prev_f = cum_f[i - 1] if i > 0 else 0
        rate = d["sum"].iat[i] / d["size"].iat[i]
        out.append(float((prev_f + (target - prev_n) * rate) / target))
    return out


def width_instability(cells21):
    out = []
    for (route, fog), d in cells21.sort_values(["route", "fog", "pose"]).groupby(["route", "fog"]):
        ws = np.where(d.success == 1, d.right_x - d.left_x, np.nan)
        for i, pose in enumerate(d.pose.to_numpy()):
            prev = ws[max(0, i - 4):i]; prev = prev[np.isfinite(prev)]
            if not np.isfinite(ws[i]):
                v = 1.0
            elif len(prev) == 0:
                v = 0.0
            else:
                med = np.median(prev); v = abs(ws[i] - med) / med
            out.append((route, fog, pose, v))
    return pd.DataFrame(out, columns=["route", "fog", "pose", "lane_width_instability"])


def reliable_range(d, min_n=10, max_rate=0.10):
    best = None
    for t in TARGETS:
        x = d[d.target_m == t]
        if len(x) < min_n:
            continue
        if x.fail.mean() <= max_rate:
            best = t
        else:
            return "<9" if best is None else str(best)
    return "n/a" if best is None else str(best)


def cmd_evaluate(cfg, a):
    from continuation.monitoring import m0 as M0m
    P = Paths(cfg)
    fz = load_frozen(P)
    d_out = P.analysis / f"run_{a.run}"
    if (d_out / "summary.json").exists():
        log(f"evaluate run_{a.run} already done"); return
    if d_out.exists():
        move_stale(P, d_out)
    d_out.mkdir(parents=True)
    seed = cfg["seed"]
    fogs = cfg["fogs"]
    role = {r["route"]: r["role"] for r in fz["routes"]}
    town = {r["route"]: r["town"] for r in fz["routes"]}
    cal_routes = sorted(r for r, v in role.items() if v == "calibration")
    ev_routes = sorted(r for r, v in role.items() if v == "evaluation")
    lab = pd.read_csv(P.validation / "labels_eligible_cells.csv.gz")
    L = lab[lab.session == 1].copy()
    C, I = load_cells(P, fz)
    F = pd.read_csv(P.validation / "image_features.csv")
    PR = np.load(P.validation / "image_profiles.npy")
    # ---------------- frame-level scores (session 1), no GT columns
    s1 = (F.session == 1).to_numpy()
    Fs, PRs = F[s1].reset_index(drop=True), PR[s1]
    calclear = ((Fs.route.map(role) == "calibration") & (Fs.fog == 0)).to_numpy()
    ref = PRs[calclear].mean(axis=0)
    mu_b, sd_b = Fs.brightness[calclear].mean(), Fs.brightness[calclear].std(ddof=0)
    S = Fs[["route", "fog", "pose"]].copy()
    S["img_contrast"] = -Fs.contrast
    S["img_darkchannel"] = Fs.darkchannel
    S["img_specdist"] = np.abs(PRs - ref).sum(axis=1)
    S["img_brightness_absz"] = np.abs((Fs.brightness - mu_b) / max(sd_b, 1e-12))
    Is = I[I.session == 1]
    S = S.merge(pd.DataFrame({"route": Is.route, "fog": Is.fog, "pose": Is.pose, "lane_pexist_far": 1 - Is.pexist_far,
                              "lane_margin_far": -Is.margin_far, "lane_reach": Is.reach}), on=["route", "fog", "pose"], how="left")
    c21 = C[(C.session == 1) & (C.target_m == 21)]
    S = S.merge(width_instability(c21), on=["route", "fog", "pose"], how="left")
    forbidden = {"gt_x", "gt_left_x", "gt_right_x", "fail", "available", "geom_valid", "err_m", "camera_range_m", "m_per_px",
                 "eligible", "target_s_m", "render_unstable", "near_tie"}
    leak_cols = sorted(set(S.columns) & forbidden)
    dep = [m for m in MONITORS if m not in ("fog_oracle", "distance_oracle", "random")]
    zstat = {}
    cal_frames = S[(S.route.map(role) == "calibration") & (S.fog == 0)]
    for m in dep:
        zstat[m] = (float(cal_frames[m].mean()), float(max(cal_frames[m].std(ddof=0), 1e-12)))
    Z = S.copy()
    for m in dep:
        Z[m] = (S[m] - zstat[m][0]) / zstat[m][1]
    write_csv(S.sort_values(["route", "fog", "pose"]), d_out / "scores_frame_session1.csv")
    write_json(d_out / "normalisation_calibration.json", {"routes": cal_routes, "n_frames": int(len(cal_frames)),
                                                          "mean_sd": zstat})
    leakage = {"score_columns_forbidden": leak_cols, "calibration_eval_disjoint": not (set(cal_routes) & set(ev_routes)),
               "normalisation_routes": sorted(cal_frames.route.unique()),
               "normalisation_only_calibration": set(cal_frames.route.unique()) <= set(cal_routes)}
    leakage["PASS"] = bool(not leak_cols and leakage["calibration_eval_disjoint"] and leakage["normalisation_only_calibration"])
    write_json(d_out / "leakage_check.json", leakage)
    if not leakage["PASS"]:
        gate_exit(cfg, "VB4_leakage", leakage)
    # ---------------- lane performance (both roles reported separately; evaluation primary)
    perf = []
    for (rl, f, t), d in L.groupby(["role", "fog", "target_m"]):
        av = d[(d.available == 1) & (d.geom_valid == 1)]
        perf.append({"role": rl, "fog": f, "target_m": t, "n": len(d), "n_routes": d.route.nunique(),
                     "availability": d.available.mean(), "geom_valid_rate": d.geom_valid.mean(),
                     "n_fail": int(d.fail.sum()), "prevalence": d.fail.mean(),
                     "err_median_m": av.err_m.median() if len(av) else np.nan,
                     "err_p90_m": av.err_m.quantile(0.9) if len(av) else np.nan,
                     "missing_share_of_failures": float((d[d.fail == 1].available == 0).mean()) if d.fail.sum() else np.nan})
    perf = pd.DataFrame(perf)
    E = L[L.role == "evaluation"]
    rng_p = np.random.default_rng(seed + 7)
    ci = []
    by_route = {r: E[E.route == r] for r in ev_routes}
    for f in fogs:
        for t in TARGETS:
            agg = np.array([[(by_route[r].fog.eq(f) & by_route[r].target_m.eq(t) & by_route[r].fail.eq(1)).sum(),
                             (by_route[r].fog.eq(f) & by_route[r].target_m.eq(t)).sum()] for r in ev_routes], float)
            reps = []
            for _ in range(cfg["bootstrap"]):
                ii = rng_p.integers(0, len(ev_routes), len(ev_routes))
                s_ = agg[ii].sum(axis=0)
                if s_[1] > 0:
                    reps.append(s_[0] / s_[1])
            ci.append({"fog": f, "target_m": t, "prev_ci_lo": np.percentile(reps, 2.5) if reps else np.nan,
                       "prev_ci_hi": np.percentile(reps, 97.5) if reps else np.nan})
    perf = perf.merge(pd.DataFrame(ci).assign(role="evaluation"), on=["role", "fog", "target_m"], how="left")
    write_csv(perf, d_out / "lane_performance.csv")
    pr = L.groupby(["role", "town", "route", "fog", "target_m"]).agg(n=("fail", "size"), n_fail=("fail", "sum"),
                                                                      availability=("available", "mean")).reset_index()
    pr["prevalence"] = pr.n_fail / pr.n
    write_csv(pr, d_out / "prevalence_per_route.csv")
    pt = E.groupby(["town", "fog", "target_m"]).agg(n=("fail", "size"), n_fail=("fail", "sum"), n_routes=("route", "nunique"),
                                                    routes_with_fail=("route", lambda s: 0)).reset_index()
    rwf = E[E.fail == 1].groupby(["town", "fog", "target_m"]).route.nunique().rename("routes_with_fail")
    pt = pt.drop(columns="routes_with_fail").merge(rwf.reset_index(), on=["town", "fog", "target_m"], how="left").fillna({"routes_with_fail": 0})
    pt["prevalence"] = pt.n_fail / pt.n
    write_csv(pt, d_out / "prevalence_per_town_evaluation.csv")
    rr = [{"role": role[r], "route": r, "town": town[r], "fog": f, "reliable_range_m": reliable_range(L[(L.route == r) & (L.fog == f)])}
          for r in sorted(role) for f in fogs]
    write_csv(pd.DataFrame(rr), d_out / "reliable_range.csv")
    # ---------------- monitoring evaluation (evaluation routes only)
    X = E.merge(Z, on=["route", "fog", "pose"], how="left", validate="many_to_one")
    X = X.sort_values(["route", "fog", "pose", "target_m"]).reset_index(drop=True)
    X["fog_oracle"] = X.fog.astype(float)
    X["distance_oracle"] = X.camera_range_m.astype(float)
    X["random"] = np.random.default_rng(seed).random(len(X))
    mons = list(MONITORS)
    strata = [("fog_x_distance", f"{f}|{t}", (X.fog == f) & (X.target_m == t)) for t in TARGETS for f in fogs]
    strata += [("distance", f"all|{t}", X.target_m == t) for t in TARGETS]
    strata += [("fog", f"{f}|all", X.fog == f) for f in fogs]
    strata += [("pooled", "all|all", X.fog.notna())]
    metrics, boots, diffs, rcs, rcurve, per_route, loto, sens = [], [], [], [], [], [], [], []
    grid = [round(0.05 * i, 2) for i in range(1, 21)]
    checks_equal = []
    for si, (kind, key, msk) in enumerate(strata):
        d = X[msk]
        npos, nneg = int(d.fail.sum()), int(len(d) - d.fail.sum())
        rf = d[d.fail == 1].route.unique()
        tw = {town[r] for r in rf}
        sup = bool(npos >= SUPPORT["min_fail"] and nneg >= SUPPORT["min_ok"] and len(rf) >= SUPPORT["min_routes_with_fail"] and len(tw) >= SUPPORT["min_towns_with_fail"])
        base = {"stratum": kind, "key": key, "n": len(d), "n_fail": npos, "n_ok": nneg,
                "prevalence": npos / len(d) if len(d) else np.nan, "routes": d.route.nunique(),
                "routes_with_fail": len(rf), "towns_with_fail": len(tw), "supported": sup}
        if npos == 0 or nneg == 0:
            metrics.append({**base, "monitor": None})
            continue
        for m in mons:
            v = d[m].notna()
            au, ap = f_auroc(d.fail[v], d[m][v]), f_auprc(d.fail[v], d[m][v])
            if si < 3 or (kind == "pooled"):
                checks_equal.append(abs(au - M0m.auroc(d.fail[v], d[m][v])) < 1e-12 and abs(ap - M0m.auprc(d.fail[v], d[m][v])) < 1e-12)
            metrics.append({**base, "monitor": m, "family": MONITORS[m][0], "deployable": MONITORS[m][1],
                            "primary": MONITORS[m][2], "n_scored": int(v.sum()), "auroc": au, "auprc": ap,
                            "auprc_minus_prevalence": ap - npos / len(d)})
        if not sup:
            continue
        for m in mons:
            rc = M0m.risk_coverage(d.fail, d[m])
            rcs.append({**base, "monitor": m, **rc})
            for c_, rk in zip(grid, rc_curve(d.fail, d[m], grid)):
                rcurve.append({"stratum": kind, "key": key, "monitor": m, "coverage": c_, "selective_risk": rk})
        # route-cluster bootstrap
        rng = np.random.default_rng(seed + 1000 + si)
        groups = {r: g for r, g in d.groupby("route")}
        rl = sorted(groups)
        Ys = {r: groups[r].fail.to_numpy() for r in rl}
        Ms = {r: groups[r][mons].to_numpy(float) for r in rl}
        reps = []
        for _ in range(cfg["bootstrap"]):
            ii = rng.integers(0, len(rl), len(rl))
            y = np.concatenate([Ys[rl[i]] for i in ii]); M = np.concatenate([Ms[rl[i]] for i in ii])
            if y.sum() == 0 or y.sum() == len(y):
                continue
            row = []
            for j in range(len(mons)):
                v = np.isfinite(M[:, j])
                row.append((f_auroc(y[v], M[v, j]), f_auprc(y[v], M[v, j]), y.mean()))
            reps.append(row)
        R = np.array(reps)            # (B', mons, 3)
        for j, m in enumerate(mons):
            boots.append({**base, "monitor": m, "family": MONITORS[m][0], "boot_valid": len(R),
                          "auroc_ci_lo": np.nanpercentile(R[:, j, 0], 2.5), "auroc_ci_hi": np.nanpercentile(R[:, j, 0], 97.5),
                          "auprc_ci_lo": np.nanpercentile(R[:, j, 1], 2.5), "auprc_ci_hi": np.nanpercentile(R[:, j, 1], 97.5),
                          "prevalence_ci_lo": np.percentile(R[:, j, 2], 2.5), "prevalence_ci_hi": np.percentile(R[:, j, 2], 97.5)})
            for ref_m in ("fog_oracle", "distance_oracle", "random"):
                if ref_m == m:
                    continue
                k_ = mons.index(ref_m)
                da, dp = R[:, j, 0] - R[:, k_, 0], R[:, j, 1] - R[:, k_, 1]
                pt_a = [x for x in metrics if x["stratum"] == kind and x["key"] == key and x.get("monitor") == m][0]
                pt_r = [x for x in metrics if x["stratum"] == kind and x["key"] == key and x.get("monitor") == ref_m][0]
                diffs.append({**base, "monitor": m, "family": MONITORS[m][0], "reference": ref_m,
                              "d_auroc": pt_a["auroc"] - pt_r["auroc"], "d_auroc_ci_lo": np.nanpercentile(da, 2.5),
                              "d_auroc_ci_hi": np.nanpercentile(da, 97.5), "d_auprc": pt_a["auprc"] - pt_r["auprc"],
                              "d_auprc_ci_lo": np.nanpercentile(dp, 2.5), "d_auprc_ci_hi": np.nanpercentile(dp, 97.5)})
        for r in rl:
            g = groups[r]
            p_, n_ = int(g.fail.sum()), int(len(g) - g.fail.sum())
            if p_ >= 5 and n_ >= 5:
                for m in mons:
                    per_route.append({**base, "route": r, "town": town[r], "monitor": m, "n_fail_r": p_, "n_ok_r": n_,
                                      "auroc_r": f_auroc(g.fail, g[m]), "auprc_r": f_auprc(g.fail, g[m])})
        for tw_ in sorted({town[r] for r in rl}):
            g = d[d.route.map(town) != tw_]
            p_, n_ = int(g.fail.sum()), int(len(g) - g.fail.sum())
            rf_ = g[g.fail == 1].route.unique()
            for m in mons:
                loto.append({**base, "left_out_town": tw_, "monitor": m, "n_lo": len(g), "n_fail_lo": p_, "n_ok_lo": n_,
                             "supported_lo": bool(p_ >= SUPPORT["min_fail"] and n_ >= SUPPORT["min_ok"] and len(rf_) >= SUPPORT["min_routes_with_fail"] and len({town[r] for r in rf_}) >= SUPPORT["min_towns_with_fail"]),
                             "auroc_lo": f_auroc(g.fail, g[m]) if p_ and n_ else np.nan,
                             "auprc_lo": f_auprc(g.fail, g[m]) if p_ and n_ else np.nan})
        for variant, mk in (("near_tie_excluded", d.near_tie == 0), ("render_unstable_excluded", d.render_unstable == 0)):
            g = d[mk]
            p_, n_ = int(g.fail.sum()), int(len(g) - g.fail.sum())
            for m in mons:
                sens.append({**base, "variant": variant, "monitor": m, "n_v": len(g), "n_fail_v": p_, "n_ok_v": n_,
                             "auroc_v": f_auroc(g.fail, g[m]) if p_ and n_ else np.nan,
                             "auprc_v": f_auprc(g.fail, g[m]) if p_ and n_ else np.nan})
    for name, rows in (("metrics", metrics), ("bootstrap_ci", boots), ("paired_differences", diffs), ("risk_coverage", rcs),
                       ("risk_coverage_curves", rcurve), ("per_route_auroc", per_route), ("leave_one_town_out", loto),
                       ("sensitivity", sens)):
        write_csv(pd.DataFrame(rows), d_out / f"{name}.csv")
    # ---------------- alert budgets (thresholds from calibration clear frames)
    alerts_f, alerts_c, h3 = [], [], []
    Ze = Z[Z.route.map(role) == "evaluation"]
    calz = Z[(Z.route.map(role) == "calibration") & (Z.fog == 0)]
    rng_h = np.random.default_rng(seed + 9)
    for alpha in (0.01, 0.05, 0.10):
        for m in dep:
            thr = float(np.quantile(calz[m].dropna().to_numpy(), 1 - alpha, method="higher"))
            for f in fogs:
                g = Ze[Ze.fog == f]
                al = g[m] > thr
                alerts_f.append({"monitor": m, "family": MONITORS[m][0], "alpha": alpha, "threshold_z": thr, "fog": f,
                                 "frames": len(g), "alerts": int(al.sum()), "alert_rate": float(al.mean())})
            gc = Ze[Ze.fog == 0]
            per_r = gc.assign(al=gc[m] > thr).groupby("route").al.agg(["sum", "size"])
            reps = []
            for _ in range(cfg["bootstrap"]):
                ii = rng_h.integers(0, len(per_r), len(per_r))
                s_ = per_r.iloc[ii].sum()
                reps.append(s_["sum"] / s_["size"])
            h3.append({"monitor": m, "family": MONITORS[m][0], "alpha": alpha, "clear_alert_rate_eval": float((gc[m] > thr).mean()),
                       "ci_lo": float(np.percentile(reps, 2.5)), "ci_hi": float(np.percentile(reps, 97.5)),
                       "ratio_to_alpha": float((gc[m] > thr).mean() / alpha)})
            xc = X.assign(al=X[m] > thr)
            for (f, t), g in xc.groupby(["fog", "target_m"]):
                tp = int((g.al & (g.fail == 1)).sum()); fp = int((g.al & (g.fail == 0)).sum())
                alerts_c.append({"monitor": m, "family": MONITORS[m][0], "alpha": alpha, "fog": f, "target_m": t, "n": len(g),
                                 "n_fail": int(g.fail.sum()), "alerts": int(g.al.sum()), "true_alerts": tp, "false_alerts": fp,
                                 "recall": tp / g.fail.sum() if g.fail.sum() else np.nan,
                                 "false_alert_rate": fp / (len(g) - g.fail.sum()) if len(g) - g.fail.sum() else np.nan,
                                 "precision": tp / (tp + fp) if tp + fp else np.nan})
    write_csv(pd.DataFrame(alerts_f), d_out / "alerts_frame_level.csv")
    write_csv(pd.DataFrame(alerts_c), d_out / "alerts_cell_level.csv")
    write_csv(pd.DataFrame(h3), d_out / "h3_clear_alert_inflation.csv")
    # ---------------- summary
    Mt = pd.DataFrame(metrics)
    sup = Mt[Mt.supported].drop_duplicates(["stratum", "key"])[["stratum", "key", "n", "n_fail", "n_ok", "prevalence",
                                                                 "routes_with_fail", "towns_with_fail"]]
    ef = E[E.fail == 1]
    summ = {"utc_independent_of_run": "see file mtimes", "evaluation_routes": ev_routes, "calibration_routes": cal_routes,
            "eligible_cells_eval_session1": int(len(E)), "failures_eval_session1": int(E.fail.sum()),
            "supported_strata": sup.to_dict("records"),
            "H1_missing_share_of_failures_eval": float((ef.available == 0).mean()) if len(ef) else None,
            "fast_metrics_equal_m0_impl": bool(all(checks_equal)) if checks_equal else None,
            "leakage": leakage, "bootstrap_B": cfg["bootstrap"]}
    write_json(d_out / "summary.json", summ)
    log(f"evaluate run_{a.run}: {len(E)} eval cells, {int(E.fail.sum())} failures, supported strata {len(sup)}")


def cmd_compare(cfg, a):
    P = Paths(cfg)
    f = P.analysis / "determinism.json"
    if f.exists():
        log("compare already done"); return
    r1, r2 = P.analysis / "run_1", P.analysis / "run_2"
    n1 = sorted(p.name for p in r1.iterdir()); n2 = sorted(p.name for p in r2.iterdir())
    res = {"files": n1, "same_file_set": n1 == n2, "per_file": {n: sha(r1 / n) == sha(r2 / n) for n in n1 if (r2 / n).exists()}}
    res["PASS"] = bool(res["same_file_set"] and all(res["per_file"].values()))
    write_json(f, res)
    gate_exit(cfg, "evaluate_determinism", res)


# ------------------------------------------------------------------ report (scdf env, matplotlib)
def cmd_report(cfg, a):
    from continuation.m1lane import report as RPT
    P = Paths(cfg)
    load_frozen(P)
    RPT.build(P, cfg, a)


# ------------------------------------------------------------------ orchestrator
STAGES = ["freeze", "acquire", "validate_a", "infer", "validate_b", "evaluate", "report"]


def set_status(P, **kw):
    cur = read_json(P.status) if P.status.exists() else {}
    cur.update(kw); cur["updated_utc"] = now()
    write_json(P.status, cur)


def progress(P, fz):
    done = [read_json(f) for f in P.manifests.glob("*.json")] if P.manifests.exists() else []
    n_b = len(fz["batches"]) if fz else None
    sec = [m["meta"]["seconds"] for m in done]
    rem = (n_b - len(done)) if n_b else None
    eta_h = (rem * (np.mean(sec) + 45) / 2 / 3600) if (sec and rem is not None) else None
    return {"batches_done": len(done), "batches_total": n_b, "renders_done": sum(m["meta"]["n"] for m in done),
            "renders_total": fz["n_renders"] if fz else None, "acquisition_eta_hours": None if eta_h is None else round(eta_h, 2)}


def child(P, stage_log, env_name, args, timeout=None, extra_env=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **(extra_env or {}))
    with open(stage_log, "ab") as lf:
        lf.write(f"\n[{now()}] $ {env_name}: {' '.join(args)}\n".encode()); lf.flush()
        return subprocess.run([PY[env_name], "-m", "continuation.m1lane.pipeline", *args], cwd=REPO, stdout=lf,
                              stderr=subprocess.STDOUT, timeout=timeout, env=env).returncode


def run_stage(P, cfg, a, st):
    lg = P.logs / f"{st}.log"
    c = ["--config", a.config]
    if st == "freeze":
        port = cfg["ports"][0]
        try:
            server_start(P, port, 0, P.logs / "carla" / f"server_{port}_freeze.log")
            return child(P, lg, "scdf-carla", ["freeze", *c, "--port", str(port)], timeout=4 * 3600)
        finally:
            server_stop(P, port)
    if st == "acquire":
        fz = load_frozen(P)
        procs = {}
        for g in (0, 1):
            wl = open(P.logs / f"worker_gpu{g}.log", "ab")
            procs[g] = subprocess.Popen([PY["scdf-carla"], "-m", "continuation.m1lane.pipeline", "worker", *c, "--gpu", str(g),
                                         "--port", str(cfg["ports"][g])], cwd=REPO, stdout=wl, stderr=subprocess.STDOUT,
                                        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            wl.close()
        set_status(P, worker_pids={str(g): p.pid for g, p in procs.items()})
        while any(p.poll() is None for p in procs.values()):
            set_status(P, **progress(P, fz))
            time.sleep(60)
        set_status(P, **progress(P, fz))
        prog = progress(P, fz)
        log(f"acquire finished: {prog}; worker rc {[p.returncode for p in procs.values()]}")
        return 0 if prog["batches_done"] == prog["batches_total"] else 1
    if st == "validate_a":
        return child(P, lg, "scdf-carla", ["validate-a", *c], timeout=6 * 3600)
    if st == "infer":
        return child(P, lg, "scdf-ufld", ["infer", *c], timeout=8 * 3600, extra_env={"CUDA_VISIBLE_DEVICES": "0"})
    if st == "validate_b":
        return child(P, lg, "scdf-carla", ["validate-b", *c], timeout=3600)
    if st == "evaluate":
        for k in ("1", "2"):
            rc = child(P, lg, "scdf-carla", ["evaluate", *c, "--run", k], timeout=8 * 3600)
            if rc:
                return rc
        return child(P, lg, "scdf-carla", ["compare", *c], timeout=600)
    if st == "report":
        return child(P, lg, "scdf", ["report", *c], timeout=3600)
    raise ValueError(st)


def cmd_run_all(cfg, a):
    P = Paths(cfg)
    for d in (P.root, P.logs, P.state, P.logs / "carla"):
        d.mkdir(parents=True, exist_ok=True)
    lock = P.state / "run_all.lock"
    if lock.exists():
        try:
            pid = int(lock.read_text().strip())
            if Path(f"/proc/{pid}").exists() and b"run-all" in Path(f"/proc/{pid}/cmdline").read_bytes():
                raise SystemExit(f"another run-all is active (pid {pid})")
        except ValueError:
            pass
        lock.unlink()
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try:
        if P.protocol.exists():
            load_frozen(P)
        set_status(P, state="RUNNING", config=a.config, run_all_pid=os.getpid(), host=os.uname().nodename,
                   started_utc=now() if not P.status.exists() else read_json(P.status).get("started_utc", now()))
        for st in STAGES:
            mark = P.state / f"{st}.done.json"
            if mark.exists():
                log(f"stage {st}: already done"); continue
            log(f"stage {st}: start")
            set_status(P, stage=st, stage_started_utc=now())
            t0 = time.time()
            try:
                rc = run_stage(P, cfg, a, st)
            except subprocess.TimeoutExpired:
                rc = "timeout"
            log(f"stage {st}: rc {rc} ({time.time() - t0:.0f} s)")
            if rc == GATE_FAIL:
                set_status(P, state="STOPPED_GATE_FAIL", failed_stage=st, finished_utc=now(),
                           note=f"a mandatory gate failed in stage {st}; see logs/{st}.log and validation/*.json")
                return
            if rc != 0:
                set_status(P, state="FAILED", failed_stage=st, finished_utc=now(), rc=str(rc),
                           note="re-run the same run-all command to resume (completed work is skipped)")
                return
            write_json(mark, {"stage": st, "done_utc": now(), "seconds": round(time.time() - t0, 1)})
        set_status(P, state="COMPLETED", stage=None, finished_utc=now())
        log("ALL STAGES COMPLETED")
    finally:
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


def cmd_status(cfg, a):
    P = Paths(cfg)
    fz = read_json(P.protocol) if P.protocol.exists() else None
    st = read_json(P.status) if P.status.exists() else {}
    print(json.dumps({**st, **progress(P, fz)}, indent=1, default=_js))
    for g in (0, 1):
        f = P.state / f"worker_gpu{g}.json"
        if f.exists():
            w = read_json(f)
            print(f"worker gpu{g}: done {w['done']}/{w['planned']} current {w.get('current')} failed {w['failed']} updated {w.get('updated_utc')}")
    for f in sorted(P.state.glob("*.done.json")) if P.state.exists() else []:
        print("done:", f.name, read_json(f)["done_utc"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run-all", "status", "freeze", "worker", "render-batch", "validate-a", "infer",
                                    "validate-b", "evaluate", "compare", "report"])
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--port", type=int); ap.add_argument("--gpu", type=int); ap.add_argument("--batch")
    ap.add_argument("--attempt", type=int, default=1); ap.add_argument("--run", type=int, default=1)
    a = ap.parse_args()
    cfg = CONFIGS[a.config]
    {"run-all": cmd_run_all, "status": cmd_status, "freeze": cmd_freeze, "worker": cmd_worker,
     "render-batch": cmd_render_batch, "validate-a": cmd_validate_a, "infer": cmd_infer, "validate-b": cmd_validate_b,
     "evaluate": cmd_evaluate, "compare": cmd_compare, "report": cmd_report}[a.cmd](cfg, a)


if __name__ == "__main__":
    main()
