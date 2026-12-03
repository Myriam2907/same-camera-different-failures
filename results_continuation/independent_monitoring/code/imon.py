#!/usr/bin/env python3
"""Independent-scene monitoring evaluation (CPU only; no rendering, no model inference, no training).

Protocol: protocol/PROTOCOL.md (frozen by `freeze`; sha in protocol/protocol_frozen.json).
Stages (env scdf-det, run with `python -I`; each stage refuses to overwrite its outputs):
  freeze            protocol + code sha + sha256 of every input (labels, saved outputs, every PNG used) -> protocol/protocol_frozen.json
  scores [--pilot]  image features from PNGs and per-frame saved-output scores. NO labels are read except the frame lists. -> scores/ (or pilot/)
  align  [--pilot]  key/shape/coverage checks only (no metric is computed)
  freeze_scores     sha256 of the score tables -> protocol/scores_frozen.json
  analyze [--smoke] joins labels (smoke: labels permuted within unit, written to smoke/) and computes all metrics -> analysis/
  figures           plots from analysis/*.csv -> figures/
Usage (repo root): ~/miniconda3/envs/scdf-det/bin/python -I results_continuation/independent_monitoring/code/imon.py <stage>
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = Path.home() / "Do_with_collected_data/scdf"
RC = REPO / "results_continuation"
OUT = RC / "independent_monitoring"
LANE_R = RC / "m1v2_1a_lane/renders"
STOP_R = RC / "m1v2_1_stop_acq/renders"
LANE_EVAL = RC / "m1v2_1a_lane_eval"
STOP_ACQ = RC / "m1v2_1_stop_acq"
FOGS = [0, 15, 30, 45, 60, 75, 90]
FOG_HI = [15, 30, 45, 60, 75, 90]
SEED = 20261126
RMAX = 360
THR = {"yolo": {"original": 0.041, "fpb": 0.034}, "rfdetr": {"original": 0.043, "fpb": 0.292}}
ALPHAS = (0.05, 0.10)
MON_IMG = ["contrast", "dark", "spec"]                  # z-scored, higher = riskier
PILOT_LANE = ["I003_Town03_mild_curve", "I035_Town04_mild_curve"]
PILOT_STOP = ["ALT_Town05_j1930_s533", "LM_Town12_j5463"]
N_WORKERS = 48


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def town_of(unit):
    return unit.split("_")[1]


def jdump(p, o):
    Path(p).write_text(json.dumps(o, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))


# ============================================================================ frame lists (no labels)
def lane_routes():
    return json.loads((LANE_EVAL / "analysis/lane_results.json").read_text())["L-G6"]["routes"]


def stop_units():
    return json.loads((STOP_ACQ / "analysis/stop_results.json").read_text())["after_SG2"]["encounters"]


def frame_list(pilot=False):
    rows = []
    lr = PILOT_LANE if pilot else lane_routes()
    for r in lr:
        d = LANE_R / r / "fog00/session_A"
        poses = sorted(int(f[:-4]) for f in os.listdir(d) if f.endswith(".png") and not f.endswith("_seg.png"))
        for fog in FOGS:
            for p in poses:
                rows.append(("lane", r, town_of(r), fog, p, str(LANE_R / r / f"fog{fog:02d}" / "session_A" / f"{p:03d}.png")))
    F = pd.read_csv(STOP_ACQ / "frozen/acq_frames.csv", usecols=["unit", "pose"])
    su = PILOT_STOP if pilot else stop_units()
    for u in su:
        for p in sorted(F[F.unit == u].pose.astype(int)):
            for fog in FOGS:
                rows.append(("stop", u, town_of(u), fog, p, str(STOP_R / u / f"fog{fog:02d}" / "session_A" / f"{p:03d}.png")))
    return pd.DataFrame(rows, columns=["kind", "unit", "town", "fog", "pose", "path"])


def dev_frame_list():
    sys.path.insert(0, str(REPO))
    from continuation.monitoring import m0 as M0
    return pd.DataFrame([("dev", f"dev_trial{t}", "Town10HD", 0, sid, str(REPO / f"data/recordings/{M0.rec(0, t)}/frames/{sid:04d}.png"))
                         for t in M0.TRIALS for sid in M0.SIDS], columns=["kind", "unit", "town", "fog", "pose", "path"])


# ============================================================================ image features
def radial_profile(gray):
    p = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))) ** 2)
    h, w = gray.shape
    yy, xx = np.indices((h, w))
    r = np.hypot(yy - h // 2, xx - w // 2).astype(int)
    rmax = min(h, w) // 2
    m = r < rmax
    return np.bincount(r[m], p[m], minlength=rmax) / np.maximum(np.bincount(r[m], minlength=rmax), 1)   # identical to m0.radial_profile


def feat_one(path):
    import cv2
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None or img.shape[:2] != (720, 1280):
        raise RuntimeError(f"bad image {path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    dark = cv2.erode(img.min(axis=2), np.ones((15, 15), np.uint8)).astype(np.float64) / 255.0
    prof = radial_profile(gray)
    return float(gray.std()), float(dark.mean()), prof / prof.sum()


def compute_image_features(Fr, out_csv, out_npy):
    t0 = time.time()
    with ProcessPoolExecutor(N_WORKERS) as ex:
        res = list(ex.map(feat_one, Fr.path.tolist(), chunksize=16))
    X = Fr.drop(columns="path").copy()
    X["contrast_neg"] = [-r[0] for r in res]       # low contrast = risk
    X["dark"] = [r[1] for r in res]                # high dark channel = risk
    X.to_csv(out_csv, index=False)
    np.save(out_npy, np.stack([r[2] for r in res]))
    return time.time() - t0


def stop_output_scores(units):
    rows = []
    F = pd.read_csv(STOP_ACQ / "frozen/acq_frames.csv", usecols=["unit", "pose"])
    for det in ("yolo", "rfdetr"):
        B = pd.read_csv(STOP_ACQ / f"inference/stop_{det}_pass1.csv")
        B = B[(B.session == "A") & B.unit.isin(units)]
        g = B.groupby(["unit", "fog", "pose"])
        c1 = g.confidence.max()
        nacc = {op: B[B.confidence >= t].groupby(["unit", "fog", "pose"]).size() for op, t in THR[det].items()}
        for u in units:
            for p in sorted(F[F.unit == u].pose.astype(int)):
                for fog in FOGS:
                    k = (u, fog, p)
                    rows.append({"detector": det, "unit": u, "fog": fog, "pose": p, "c1": float(c1.get(k, 0.0)),
                                 "n_acc_original": int(nacc["original"].get(k, 0)), "n_acc_fpb": int(nacc["fpb"].get(k, 0))})
    return pd.DataFrame(rows)


# ============================================================================ stages: freeze / scores / align
def input_files():
    fs = {"lane_labels": LANE_EVAL / "analysis/lane_labels_v21a.csv.gz", "lane_gt_cells": LANE_EVAL / "frozen/lane_gt_cells.csv.gz",
          "lane_results": LANE_EVAL / "analysis/lane_results.json", "stop_labels": STOP_ACQ / "analysis/stop_labels_v21a.csv.gz",
          "stop_results": STOP_ACQ / "analysis/stop_results.json", "acq_frames": STOP_ACQ / "frozen/acq_frames.csv",
          "acq_other_signs": STOP_ACQ / "frozen/acq_other_signs.csv", "stop_yolo_pass1": STOP_ACQ / "inference/stop_yolo_pass1.csv",
          "stop_rfdetr_pass1": STOP_ACQ / "inference/stop_rfdetr_pass1.csv", "route_manifest": RC / "m1v2_1_lane/frozen/route_manifest.csv"}
    for m in ("ufld", "clrnet", "laneatt"):
        fs[f"lane_{m}_pass1"] = LANE_EVAL / f"inference/lane_{m}_pass1.csv"
    return {k: str(v) for k, v in fs.items()}


def _hash_path(p):
    return p, sha(p)


def stage_freeze():
    pr = OUT / "protocol/protocol_frozen.json"
    if pr.exists():
        raise SystemExit("already frozen")
    md = OUT / "protocol/PROTOCOL.md"
    if not md.exists():
        raise SystemExit("PROTOCOL.md missing")
    fl = frame_list(False)
    with ProcessPoolExecutor(N_WORKERS) as ex:
        png = dict(ex.map(_hash_path, fl.path.tolist(), chunksize=64))
    inp = {k: sha(v) for k, v in input_files().items()}
    code = {"imon.py": sha(Path(__file__))}
    fz = {"frozen_utc": now(), "protocol_md_sha256": sha(md), "code_sha256": code, "n_png": len(png),
          "png_digest": hashlib.sha256(json.dumps(png, sort_keys=True).encode()).hexdigest(), "inputs_sha256": inp,
          "frame_counts": {k: int(v) for k, v in fl.groupby("kind").size().items()}}
    (OUT / "protocol/png_sha256.json").write_text(json.dumps(png, sort_keys=True))
    jdump(pr, fz)
    print(json.dumps({k: fz[k] for k in ("frozen_utc", "protocol_md_sha256", "code_sha256", "n_png", "png_digest", "frame_counts")}, indent=1))


def verify_frozen(png_check=True):
    fz = json.loads((OUT / "protocol/protocol_frozen.json").read_text())
    am = OUT / "protocol/AMENDMENTS.json"
    ok_shas = {fz["code_sha256"]["imon.py"]} | ({a["code_sha256_after"] for a in json.loads(am.read_text())} if am.exists() else set())
    if sha(Path(__file__)) not in ok_shas:
        raise SystemExit("imon.py changed after freezing without a logged amendment")
    if sha(OUT / "protocol/PROTOCOL.md") != fz["protocol_md_sha256"]:
        raise SystemExit("PROTOCOL.md changed after freezing")
    bad = {k: p for k, p in input_files().items() if sha(p) != fz["inputs_sha256"][k]}
    if bad:
        raise SystemExit(f"inputs changed: {list(bad)}")
    return fz


def stage_scores(pilot, tag=""):
    fz = verify_frozen()
    d = OUT / (("pilot" if pilot else "scores") + tag)
    if d.exists():
        raise SystemExit(f"{d} exists")
    d.mkdir(parents=True)
    png = json.loads((OUT / "protocol/png_sha256.json").read_text())
    t_start = time.time()
    log = {"started": now(), "pilot": pilot}
    Fr = frame_list(pilot)
    if not pilot:   # full run: verify every PNG hash against the frozen manifest
        with ProcessPoolExecutor(N_WORKERS) as ex:
            h = dict(ex.map(_hash_path, Fr.path.tolist(), chunksize=64))
        assert all(h[p] == png[p] for p in h), "PNG hash mismatch"
    else:
        assert all(sha(p) == png[p] for p in Fr.path.tolist()[:50])
    log["n_frames"] = len(Fr)
    t = compute_image_features(Fr, d / "image_features.csv", d / "image_profiles.npy")
    log["image_seconds"] = t; log["image_seconds_per_frame_parallel"] = t / len(Fr)
    units = PILOT_STOP if pilot else stop_units()
    so = stop_output_scores(units)
    so.to_csv(d / "stop_output_scores.csv", index=False)
    log["finished"] = now(); log["total_seconds"] = time.time() - t_start
    jdump(d / "run_log.json", log)
    print(json.dumps(log, indent=1))


def stage_align(pilot, tag=""):
    """Key, shape and coverage checks. Reads label files ONLY for their key columns; computes no performance metric."""
    d = OUT / (("pilot" if pilot else "scores") + tag)
    X = pd.read_csv(d / "image_features.csv"); P = np.load(d / "image_profiles.npy"); So = pd.read_csv(d / "stop_output_scores.csv")
    allowed = {"kind", "unit", "town", "fog", "pose", "contrast_neg", "dark", "detector", "c1", "n_acc_original", "n_acc_fpb"}
    res = {"leakage_columns_ok": bool(set(X.columns) | set(So.columns) <= allowed), "n_frames": len(X), "profile_shape": list(P.shape), "finite_features": bool(np.isfinite(X[["contrast_neg", "dark"]].to_numpy()).all()),
           "finite_profiles": bool(np.isfinite(P).all()), "profile_sums_to_1": bool(np.allclose(P.sum(1), 1.0))}
    units_l = sorted(X[X.kind == "lane"].unit.unique()); units_s = sorted(X[X.kind == "stop"].unit.unique())
    L = pd.read_csv(LANE_EVAL / "analysis/lane_labels_v21a.csv.gz", usecols=["model", "unit", "fog", "session", "pose", "target_m", "inband"])
    L = L[(L.session == "A") & L.unit.isin(units_l) & (L.inband == 1) & L.target_m.isin([21, 25, 30])]
    kx = set(zip(X[X.kind == "lane"].unit, X[X.kind == "lane"].fog, X[X.kind == "lane"].pose))
    res["lane_label_cells"] = int(len(L)); res["lane_label_keys_missing_in_scores"] = int(sum(1 for k in zip(L.unit, L.fog, L.pose) if k not in kx))
    G = pd.read_csv(LANE_EVAL / "frozen/lane_gt_cells.csv.gz", usecols=["unit", "pose", "target_m", "camera_range_m"])
    G = G[G.unit.isin(units_l)]
    jm = L.merge(G, on=["unit", "pose", "target_m"], how="left")
    res["lane_cells_without_gt_range"] = int(jm.camera_range_m.isna().sum())
    S = pd.read_csv(STOP_ACQ / "analysis/stop_labels_v21a.csv.gz", usecols=["detector", "unit", "fog", "session", "pose", "distance_m"])
    S = S[(S.session == "A") & S.unit.isin(units_s) & S.detector.isin(["yolo", "rfdetr"])]
    ks = set(zip(So.detector, So.unit, So.fog, So.pose))
    res["stop_label_rows"] = int(len(S)); res["stop_label_keys_missing_in_scores"] = int(sum(1 for k in zip(S.detector, S.unit, S.fog, S.pose) if k not in ks))
    kxs = set(zip(X[X.kind == "stop"].unit, X[X.kind == "stop"].fog, X[X.kind == "stop"].pose))
    res["stop_label_keys_missing_in_image_scores"] = int(sum(1 for k in zip(S.unit, S.fog, S.pose) if k not in kxs))
    res["stop_frames_per_unit_fog"] = X[X.kind == "stop"].groupby(["unit", "fog"]).size().unique().tolist()
    res["lane_frames_per_unit_fog"] = X[X.kind == "lane"].groupby(["unit", "fog"]).size().unique().tolist()
    res["lane_fog0_frames_per_unit"] = X[(X.kind == "lane") & (X.fog == 0)].groupby("unit").size().unique().tolist()
    res["PASS"] = bool(res["leakage_columns_ok"] and res["finite_features"] and res["finite_profiles"] and res["profile_sums_to_1"] and res["lane_label_keys_missing_in_scores"] == 0
                       and res["lane_cells_without_gt_range"] == 0 and res["stop_label_keys_missing_in_scores"] == 0 and res["stop_label_keys_missing_in_image_scores"] == 0)
    jdump(d / "alignment.json", res)
    print(json.dumps(res, indent=1))
    if not res["PASS"]:
        raise SystemExit("alignment FAILED")


def stage_freeze_scores():
    d = OUT / "scores"
    f = OUT / "protocol/scores_frozen.json"
    if f.exists():
        raise SystemExit("scores already frozen")
    jdump(f, {"utc": now(), "sha256": {p.name: sha(p) for p in sorted(d.iterdir())}})
    print(f.read_text())


# ============================================================================ statistics
def auroc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auprc(y, s):
    y = np.asarray(y, int); s = np.asarray(s, float)
    if y.sum() == 0:
        return np.nan
    d = pd.DataFrame({"s": s, "y": y}).groupby("s", sort=True).y.agg(["sum", "size"]).iloc[::-1]
    tp = d["sum"].cumsum().to_numpy(); n = d["size"].cumsum().to_numpy()
    return float(np.sum(np.diff(np.r_[0.0, tp / y.sum()]) * tp / n))


def boot_ci(vals, towns, B=10000, seed=SEED):
    v = np.asarray(vals, float); t = np.asarray(towns)
    if len(v) < 2:
        return [np.nan, np.nan], [np.nan, np.nan]
    rng = np.random.default_rng(seed)
    m = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)])
    ut = sorted(set(t)); groups = {u: v[t == u] for u in ut}
    mt = np.array([np.concatenate([groups[ut[i]] for i in rng.integers(0, len(ut), len(ut))]).mean() for _ in range(B)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))], [float(np.percentile(mt, 2.5)), float(np.percentile(mt, 97.5))]


def signflip_p(d, greater=True):
    d = np.asarray(d, float); d = d[d != 0]
    n = len(d)
    if n == 0:
        return np.nan
    signs = np.array(list(itertools.product([1, -1], repeat=n)), float) if n <= 20 else None
    obs = d.mean()
    if signs is None:
        rng = np.random.default_rng(SEED); signs = rng.choice([1.0, -1.0], size=(200000, n))
        sims = (signs * d).mean(1)
        return float((np.sum(sims >= obs - 1e-12) + 1) / (len(sims) + 1))
    sims = (signs * d).mean(1)
    return float(np.mean(sims >= obs - 1e-12)) if greater else float(np.mean(sims <= obs + 1e-12))


def holm(ps):
    ks = [k for k in ps if ps[k] is not None and np.isfinite(ps[k])]
    order = sorted(ks, key=lambda k: ps[k]); m = len(order); out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k])); out[k] = run
    return out


# ============================================================================ calibration (leave-one-town-out)
def zscores(F, P, cal_mask, apply_mask):
    """Fit on cal_mask rows (reference profile, mean/SD of each raw monitor); return z for apply_mask rows (higher = riskier)."""
    ref = P[cal_mask].mean(0)
    spec = np.abs(P - ref).sum(1)
    raw = {"contrast": F.contrast_neg.to_numpy(), "dark": F.dark.to_numpy(), "spec": spec}
    z, thr = {}, {}
    for m, v in raw.items():
        mu, sd = v[cal_mask].mean(), v[cal_mask].std(ddof=0)
        sd = max(sd, 1e-12)
        zc = (v[cal_mask] - mu) / sd
        z[m] = (v[apply_mask] - mu) / sd
        thr[m] = {a: float(np.quantile(zc, 1 - a, method="higher")) for a in ALPHAS}
    return z, thr


def loto_scores(F, P, exclude_town=None):
    """Z-scores and thresholds for every frame of F (kind lane or stop separately), calibrated on fog-0 frames of the OTHER towns."""
    Z = pd.DataFrame(index=F.index, columns=[f"z_{m}" for m in MON_IMG], dtype=float)
    TH = []
    for T in sorted(F.town.unique()):
        cal = ((F.fog == 0) & (F.town != T)).to_numpy()
        app = (F.town == T).to_numpy()
        z, thr = zscores(F, P, cal, app)
        for m in MON_IMG:
            Z.loc[app, f"z_{m}"] = z[m]
            for a in ALPHAS:
                TH.append({"fold_town": T, "monitor": m, "alpha": a, "thr_z": thr[m][a], "n_cal_frames": int(cal.sum())})
    return Z, pd.DataFrame(TH)


# ============================================================================ target tables
def lane_targets(X, Z, smoke):
    routes = sorted(X[X.kind == "lane"].unit.unique())
    L = pd.read_csv(LANE_EVAL / "analysis/lane_labels_v21a.csv.gz", usecols=["model", "unit", "fog", "session", "pose", "target_m", "inband", "available", "fail"])
    L = L[(L.session == "A") & L.unit.isin(routes) & (L.inband == 1) & L.target_m.isin([21, 25, 30])].copy()
    G = pd.read_csv(LANE_EVAL / "frozen/lane_gt_cells.csv.gz", usecols=["unit", "pose", "target_m", "camera_range_m"])
    L = L.merge(G, on=["unit", "pose", "target_m"], how="left")
    fx = X[X.kind == "lane"].join(Z)
    L = L.merge(fx[["unit", "town", "fog", "pose", "z_contrast", "z_dark", "z_spec"]], on=["unit", "fog", "pose"], how="left")
    if smoke:
        rng = np.random.default_rng(SEED)
        for (m, u), idx in L.groupby(["model", "unit"]).groups.items():
            L.loc[idx, ["available", "fail"]] = L.loc[rng.permutation(idx), ["available", "fail"]].to_numpy()
    L["missing"] = (L.available == 0).astype(int)
    L["wrong"] = ((L.available == 1) & (L.fail == 1)).astype(int)
    return L


def stop_targets(X, Z, smoke):
    units = sorted(X[X.kind == "stop"].unit.unique())
    S = pd.read_csv(STOP_ACQ / "analysis/stop_labels_v21a.csv.gz")
    S = S[(S.session == "A") & S.unit.isin(units) & S.detector.isin(["yolo", "rfdetr"])].drop(columns=["town"], errors="ignore").copy()
    fx = X[X.kind == "stop"].join(Z)[["unit", "town", "fog", "pose", "z_contrast", "z_dark", "z_spec"]]
    So = pd.read_csv(OUT / ("pilot" if X.attrs.get("pilot") else "scores") / "stop_output_scores.csv")
    S = S.merge(fx, on=["unit", "fog", "pose"], how="left").merge(So, on=["detector", "unit", "fog", "pose"], how="left")
    if smoke:
        rng = np.random.default_rng(SEED)
        cols = [c for c in S.columns if c.startswith("miss_") or c.startswith("spur_")]
        for (d, u), idx in S.groupby(["detector", "unit"]).groups.items():
            S.loc[idx, cols] = S.loc[rng.permutation(idx), cols].to_numpy()
    return S


def iou(b, g):
    ix = max(0, min(b[2], g[2]) - max(b[0], g[0])); iy = max(0, min(b[3], g[3]) - max(b[1], g[1])); i = ix * iy
    u = (b[2] - b[0]) * (b[3] - b[1]) + (g[2] - g[0]) * (g[3] - g[1]) - i
    return i / u if u > 0 else 0.0


def box_table(units, smoke):
    F = pd.read_csv(STOP_ACQ / "frozen/acq_frames.csv")
    O = pd.read_csv(STOP_ACQ / "frozen/acq_other_signs.csv")
    Og = {k: [(r.x1, r.y1, r.x2, r.y2) for r in g.itertuples()] for k, g in O.groupby(["unit", "pose"])}
    Fg = {(r.unit, int(r.pose)): (r.gt_x1, r.gt_y1, r.gt_x2, r.gt_y2) for r in F[F.unit.isin(units)].itertuples()}
    rows = []
    for det in ("yolo", "rfdetr"):
        B = pd.read_csv(STOP_ACQ / f"inference/stop_{det}_pass1.csv")
        B = B[(B.session == "A") & B.unit.isin(units)]
        for op, t in THR[det].items():
            for r in B[B.confidence >= t].itertuples():
                g = Fg[(r.unit, int(r.pose))]
                bx = (r.x1, r.y1, r.x2, r.y2)
                i = iou(bx, g)
                os_ = max([iou(bx, o) for o in Og.get((r.unit, int(r.pose)), [])] or [0.0])
                rows.append((det, op, r.unit, r.fog, int(r.pose), r.confidence, i, os_))
    T = pd.DataFrame(rows, columns=["detector", "op", "unit", "fog", "pose", "conf", "iou_ego", "iou_other_sign"])
    T["town"] = T.unit.map(town_of)
    if smoke:
        rng = np.random.default_rng(SEED)
        for k, idx in T.groupby(["detector", "op", "unit"]).groups.items():
            T.loc[idx, "iou_ego"] = T.loc[rng.permutation(idx), "iou_ego"].to_numpy()
    return T


# ============================================================================ metrics
def unit_table(df, y, monitors, group_cols, min_each=10):
    """per (unit [,fog]) AUROC/AUPRC for each monitor. df has unit, town and monitor columns; y name."""
    rows = []
    for key, g in df.groupby(group_cols, sort=True):
        n1 = int(g[y].sum()); n0 = len(g) - n1
        ok = n1 >= min_each and n0 >= min_each
        base = dict(zip(group_cols, key if isinstance(key, tuple) else (key,)))
        base.update({"town": g.town.iloc[0], "n": len(g), "n_pos": n1, "n_neg": n0, "eligible": ok})
        for m in monitors:
            base[f"auroc_{m}"] = auroc(g[y], g[m]) if ok else np.nan
            base[f"auprc_{m}"] = auprc(g[y], g[m]) if ok else np.nan
        rows.append(base)
    return pd.DataFrame(rows)


def pooled(df, y, monitors, B=1000, min_each=30):
    n1 = int(df[y].sum()); n0 = len(df) - n1
    res = []
    units = sorted(df.unit.unique()); ug = {u: g for u, g in df.groupby("unit")}
    rng = np.random.default_rng(SEED)
    idxs = [rng.integers(0, len(units), len(units)) for _ in range(B)]
    for m in monitors:
        r = {"monitor": m, "n": len(df), "n_pos": n1, "n_neg": n0, "prevalence": n1 / len(df) if len(df) else np.nan, "supported": n1 >= min_each and n0 >= min_each}
        if r["supported"]:
            r["auroc"] = auroc(df[y], df[m]); r["auprc"] = auprc(df[y], df[m])
            ys = {u: ug[u][y].to_numpy() for u in units}; ss = {u: ug[u][m].to_numpy() for u in units}
            bs = []
            for ix in idxs:
                yy = np.concatenate([ys[units[i]] for i in ix]); sc = np.concatenate([ss[units[i]] for i in ix])
                bs.append(auroc(yy, sc))
            bs = np.array([b for b in bs if np.isfinite(b)])
            r["auroc_ci_unit_boot"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if len(bs) else [np.nan, np.nan]
        res.append(r)
    return pd.DataFrame(res)


def add_oracles(df, dist_col):
    df = df.copy()
    df["o_dist"] = df[dist_col]; df["o_dist_rev"] = -df[dist_col]
    df["o_fog"] = df.fog.astype(float); df["o_fog_rev"] = -df.fog.astype(float)
    rng = np.random.default_rng(SEED)
    df["rnd"] = rng.random(len(df))
    return df


def summarise_units(UT, monitors, label):
    rows = []
    for m in monitors:
        v = UT[UT.eligible][f"auroc_{m}"].dropna(); t = UT.loc[v.index, "town"]
        p = UT[UT.eligible][f"auprc_{m}"].dropna()
        ci_u, ci_t = boot_ci(v.to_numpy(), t.to_numpy()) if len(v) >= 2 else ([np.nan] * 2, [np.nan] * 2)
        rows.append({"scope": label, "monitor": m, "n_units_eligible": int(len(v)), "n_units_total": int(UT.unit.nunique()),
                     "mean_auroc": float(v.mean()) if len(v) else np.nan, "median_auroc": float(v.median()) if len(v) else np.nan,
                     "ci_unit_boot": ci_u, "ci_town_boot": ci_t, "mean_auprc": float(p.mean()) if len(p) else np.nan,
                     "n_positive_units_gt_0.5": int((v > 0.5).sum())})
    return pd.DataFrame(rows)


# ============================================================================ alerts
def alert_table(df, y, monitors_thr, thr_by_fold, label, cal_success=None):
    """df rows (cells or frames) with z columns; alert = z > fold threshold (strict). Returns per fog counts."""
    rows = []
    for m, a in itertools.product(monitors_thr, ALPHAS):
        thr = df.town.map({t: thr_by_fold[(t, m, a)] for t in df.town.unique()})
        al = df[f"z_{m}"] > thr
        for fog, g in df.assign(alert=al).groupby("fog"):
            nf = int((g[y] == 0).sum()); nfail = int((g[y] == 1).sum())
            rows.append({"target": label, "monitor": m, "alpha": a, "fog": fog, "n": len(g), "n_fail": nfail, "n_nonfail": nf,
                         "alerts": int(g.alert.sum()), "false_alerts": int((g.alert & (g[y] == 0)).sum()), "true_alerts": int((g.alert & (g[y] == 1)).sum())})
    A = pd.DataFrame(rows)
    A["false_alert_rate"] = A.false_alerts / A.n_nonfail.clip(lower=1)
    A["recall"] = np.where(A.n_fail > 0, A.true_alerts / A.n_fail.clip(lower=1), np.nan)
    return A


def clear_alert_rates(X, Z, TH):
    rows = []
    thr = {(r.fold_town, r.monitor, r.alpha): r.thr_z for r in TH.itertuples()}
    for kind in X.kind.unique():
        F = X[(X.kind == kind) & (X.fog == 0)].join(Z)
        for m, a in itertools.product(MON_IMG, ALPHAS):
            t = F.town.map({T: thr[(T, m, a)] for T in F.town.unique()})
            al = (F[f"z_{m}"] > t)
            for u, g in F.assign(alert=al).groupby("unit"):
                rows.append({"kind": kind, "monitor": m, "alpha": a, "unit": u, "town": g.town.iloc[0], "n_clear_frames": len(g), "alerts": int(g.alert.sum())})
    R = pd.DataFrame(rows)
    return R


# ============================================================================ analysis
def stage_analyze(smoke, scores_dir=None):
    fz = verify_frozen()
    pilot = scores_dir == "pilot"
    sd = OUT / (scores_dir or "scores")
    if not smoke:
        sf = json.loads((OUT / "protocol/scores_frozen.json").read_text())["sha256"]
        assert all(sha(sd / n) == h for n, h in sf.items()), "score tables changed after freeze"
    out = OUT / ("smoke" if smoke else "analysis")
    if out.exists() and not (smoke and os.environ.get("IMON_SMOKE_OVERWRITE")):
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True, exist_ok=True)
    X = pd.read_csv(sd / "image_features.csv"); P = np.load(sd / "image_profiles.npy")
    X.attrs["pilot"] = pilot
    log = {"started": now(), "smoke": smoke, "scores_dir": str(sd)}
    # ---- calibration (LOTO), separate for lane and STOP frames
    Zs, THs = [], []
    for kind in ("lane", "stop"):
        idx = np.where(X.kind == kind)[0]
        Zk, THk = loto_scores(X.iloc[idx].reset_index(drop=True), P[idx])
        Zk.index = X.index[idx]; THk.insert(0, "kind", kind); Zs.append(Zk); THs.append(THk)
    Z = pd.concat(Zs).loc[X.index]; TH = pd.concat(THs, ignore_index=True)
    TH.to_csv(out / "loto_thresholds.csv", index=False)
    thr = {(r.fold_town, r.monitor, r.alpha): r.thr_z for r in TH[TH.kind == "lane"].itertuples()}
    thr_s = {(r.fold_town, r.monitor, r.alpha): r.thr_z for r in TH[TH.kind == "stop"].itertuples()}
    # ---- M-H4: clear-weather realised alert rate
    CA = clear_alert_rates(X, Z, TH); CA.to_csv(out / "clear_alert_rate_per_unit.csv", index=False)
    cas = CA.groupby(["kind", "monitor", "alpha"]).agg(units=("unit", "size"), frames=("n_clear_frames", "sum"), alerts=("alerts", "sum")).reset_index()
    cas["pooled_rate"] = cas.alerts / cas.frames
    cas["unit_mean_rate"] = CA.assign(r=CA.alerts / CA.n_clear_frames).groupby(["kind", "monitor", "alpha"]).r.mean().to_numpy()
    cas["meets_M_H4_0.02_0.10"] = np.where(cas.alpha == 0.05, (cas.pooled_rate >= 0.02) & (cas.pooled_rate <= 0.10), np.nan)
    cas.to_csv(out / "M_H4_clear_alert_rates.csv", index=False)
    # ---- lane
    results = {"smoke": smoke}
    L = lane_targets(X, Z, smoke)
    L = add_oracles(L, "camera_range_m")
    mons_l = [f"z_{m}" for m in MON_IMG] + ["o_dist", "o_dist_rev", "o_fog", "o_fog_rev", "rnd"]
    lane_pool, lane_unit, lane_fog, lane_alert, lane_counts = [], [], [], [], []
    for model in ("ufld", "clrnet", "laneatt"):
        Lm = L[L.model == model]
        for tgt, sub, y in (("T-L1_missing", Lm, "missing"), ("T-L2_wrong_given_output", Lm[Lm.available == 1], "wrong")):
            lane_counts.append({"target": f"{tgt}|{model}", "cells": len(sub), "events": int(sub[y].sum()),
                                "by_fog_events": {int(k): int(v) for k, v in sub.groupby("fog")[y].sum().items()}, "by_fog_cells": {int(k): int(v) for k, v in sub.groupby("fog").size().items()}})
            for scope, ss in (("pooled_fog0-90", sub), ("fog15-90", sub[sub.fog > 0])):
                pp = pooled(ss, y, mons_l); pp.insert(0, "target", f"{tgt}|{model}|{scope}"); lane_pool.append(pp)
            UT = unit_table(sub, y, mons_l, ["unit"]); UT.insert(0, "target", f"{tgt}|{model}"); lane_unit.append(UT)
            UF = unit_table(sub[sub.fog > 0], y, mons_l, ["unit", "fog"]); UF.insert(0, "target", f"{tgt}|{model}"); lane_fog.append(UF)
            if tgt.startswith("T-L1"):
                lane_alert.append(alert_table(sub, y, MON_IMG, thr, f"{tgt}|{model}"))
    # ---- STOP
    S = stop_targets(X, Z, smoke)
    S = add_oracles(S, "distance_m")
    stop_pool, stop_unit, stop_fog, stop_alert, stop_counts, mh1 = [], [], [], [], [], []
    for det in ("yolo", "rfdetr"):
        for op in ("fpb_0.05", "original"):
            o = "fpb" if op.startswith("fpb") else "original"
            Sd = S[S.detector == det].copy()
            y = f"miss_{op}"
            Sd["z_maxconf"] = 1.0 - Sd.c1; Sd["nobox"] = (Sd[f"n_acc_{o}"] == 0).astype(float)
            mons_s = ["nobox", "z_maxconf"] + mons_l
            tgt = f"T-S1_miss|{det}|{op}"
            stop_counts.append({"target": tgt, "frames": len(Sd), "misses": int(Sd[y].sum()), "misses_with_no_accepted_box": int(((Sd[y] == 1) & (Sd.nobox == 1)).sum()),
                                "misses_with_box_present": int(((Sd[y] == 1) & (Sd.nobox == 0)).sum()), "by_fog_misses": {int(k): int(v) for k, v in Sd.groupby("fog")[y].sum().items()}})
            for scope, ss in (("pooled_fog0-90", Sd), ("fog15-90", Sd[Sd.fog > 0])):
                pp = pooled(ss, y, mons_s); pp.insert(0, "target", f"{tgt}|{scope}"); stop_pool.append(pp)
            UT = unit_table(Sd, y, mons_s, ["unit"]); UT.insert(0, "target", tgt); stop_unit.append(UT)
            UF = unit_table(Sd[Sd.fog > 0], y, mons_s, ["unit", "fog"]); UF.insert(0, "target", tgt); stop_fog.append(UF)
            # alerts: image monitors (LOTO thresholds) + maxconf (fixed detector threshold semantics: not calibrated; report only as score)
            stop_alert.append(alert_table(Sd, y, MON_IMG, thr_s, tgt))
            # M-H1 per encounter delta
            e = UT[UT.eligible].copy()
            e["delta_auroc"] = e["auroc_z_maxconf"] - e["auroc_nobox"]; e["delta_auprc"] = e["auprc_z_maxconf"] - e["auprc_nobox"]
            e.insert(0, "det_op", f"{det}|{op}")
            mh1.append(e[["det_op", "unit", "town", "n", "n_pos", "auroc_nobox", "auroc_z_maxconf", "delta_auroc", "auprc_nobox", "auprc_z_maxconf", "delta_auprc"]])
            # exploratory: spurious frame given a box present
            Sb = Sd[Sd.nobox == 0]
            ys = f"spur_{op}"
            if len(Sb):
                pp = pooled(Sb, ys, ["z_maxconf", "z_contrast", "z_dark", "z_spec", "o_dist", "o_dist_rev", "rnd"]); pp.insert(0, "target", f"E-S2_spur_frame_given_box|{det}|{op}|pooled"); stop_pool.append(pp)
    # ---- T-S2 box-level
    units = sorted(X[X.kind == "stop"].unit.unique())
    BT = box_table(units, smoke)
    BT = BT[(BT.iou_ego >= 0.5) | (BT.iou_ego < 0.1)].copy()
    BT["y"] = (BT.iou_ego < 0.1).astype(int); BT["fail_score"] = 1.0 - BT.conf
    BT["on_sign"] = (BT.iou_other_sign >= 0.1).astype(int)
    BT["dist"] = BT.set_index(["unit", "pose"]).index.map(pd.read_csv(STOP_ACQ / "frozen/acq_frames.csv").set_index(["unit", "pose"]).distance_m.to_dict())
    BT["rnd"] = np.random.default_rng(SEED).random(len(BT)); BT["o_dist"] = BT.dist.astype(float)
    box_rows, box_pool, ts2_p = [], [], {}
    for det in ("yolo", "rfdetr"):
        for op in ("fpb", "original"):
            b = BT[(BT.detector == det) & (BT.op == op)]
            for variant, bb in (("all_boxes", b), ("spurious_not_on_other_sign", b[(b.y == 0) | (b.on_sign == 0)])):
                pp = pooled(bb, "y", ["fail_score", "o_dist", "rnd"]); pp.insert(0, "target", f"T-S2_box|{det}|{op}|{variant}"); box_pool.append(pp)
                rows = []
                for u, g in bb.groupby("unit"):
                    n1 = int(g.y.sum()); n0 = len(g) - n1
                    ok = n1 >= 5 and n0 >= 5
                    rows.append({"det_op_variant": f"{det}|{op}|{variant}", "unit": u, "town": g.town.iloc[0], "boxes": len(g), "spurious": n1, "correct": n0, "eligible": ok,
                                 "auroc_conf": auroc(g.y, g.fail_score) if ok else np.nan, "auroc_dist": auroc(g.y, g.o_dist) if ok else np.nan})
                box_rows += rows
    BR = pd.DataFrame(box_rows); BR.to_csv(out / "T_S2_box_level_per_encounter.csv", index=False)
    mh2, ps = [], {}
    for key, g in BR[BR.det_op_variant.str.endswith("all_boxes")].groupby("det_op_variant"):
        v = g[g.eligible].auroc_conf.dropna()
        ci_u, ci_t = boot_ci(v.to_numpy(), g.loc[v.index, "town"].to_numpy()) if len(v) >= 2 else ([np.nan] * 2, [np.nan] * 2)
        p = signflip_p((v - 0.5).to_numpy()) if len(v) else np.nan
        mh2.append({"det_op_variant": key, "n_encounters_eligible": int(len(v)), "n_encounters_total": int(len(g)), "mean_auroc": float(v.mean()) if len(v) else np.nan,
                    "ci_unit_boot": ci_u, "ci_town_boot": ci_t, "n_gt_0.5": int((v > 0.5).sum()), "p_one_sided_signflip": p})
        if "|fpb|" in key:
            ps[key] = p
    hp = holm(ps)
    for r in mh2:
        r["p_holm_fpb_family"] = hp.get(r["det_op_variant"])
        r["confirmatory"] = "|fpb|" in r["det_op_variant"]
    # ---- summaries
    lane_pool = pd.concat(lane_pool); stop_pool = pd.concat(stop_pool + box_pool)
    lane_unit = pd.concat(lane_unit); lane_fog = pd.concat(lane_fog); stop_unit = pd.concat(stop_unit); stop_fog = pd.concat(stop_fog)
    lane_alert = pd.concat(lane_alert); stop_alert = pd.concat(stop_alert)
    for name, d in (("pooled_lane", lane_pool), ("pooled_stop", stop_pool), ("per_unit_lane", lane_unit), ("per_unit_stop", stop_unit),
                    ("per_unit_fog_lane", lane_fog), ("per_unit_fog_stop", stop_fog), ("alerts_lane", lane_alert), ("alerts_stop", stop_alert)):
        d.to_csv(out / f"{name}.csv", index=False)
    mh1 = pd.concat(mh1); mh1.to_csv(out / "M_H1_per_encounter.csv", index=False)
    s1 = []
    for k, g in mh1.groupby("det_op"):
        ci_u, ci_t = boot_ci(g.delta_auroc.to_numpy(), g.town.to_numpy())
        s1.append({"det_op": k, "n_encounters": len(g), "mean_delta_auroc_maxconf_minus_nobox": float(g.delta_auroc.mean()), "ci_unit_boot": ci_u, "ci_town_boot": ci_t,
                   "mean_delta_auprc": float(g.delta_auprc.mean()), "criterion_upper_lt_0.02": bool(ci_u[1] < 0.02) if np.isfinite(ci_u[1]) else None})
    pd.DataFrame(s1).to_csv(out / "M_H1_summary.csv", index=False)
    pd.DataFrame(mh2).to_csv(out / "M_H2_summary.csv", index=False)
    su = []
    for tgt, g in lane_unit.groupby("target"):
        su.append(summarise_units(g, mons_l, f"{tgt}|pooled_fog0-90_per_unit"))
    for tgt, g in stop_unit.groupby("target"):
        su.append(summarise_units(g, ["nobox", "z_maxconf"] + mons_l, f"{tgt}|pooled_fog0-90_per_unit"))
    # within-fog: average per unit over fogs first
    mh3 = []
    for UF, extra in ((lane_fog, []), (stop_fog, ["nobox", "z_maxconf"])):
        for tgt, g in UF.groupby("target"):
            e = g[g.eligible].copy()
            if e.empty:
                continue
            e["oracle_best"] = np.maximum(e.auroc_o_dist, 1 - e.auroc_o_dist)
            for m in [f"z_{k}" for k in MON_IMG]:
                e[f"d_{m}"] = e[f"auroc_{m}"] - e.oracle_best
            pu = e.groupby("unit").agg(town=("town", "first"), strata=("fog", "size"), **{f"auroc_{m}": (f"auroc_{m}", "mean") for m in [f"z_{k}" for k in MON_IMG]},
                                       oracle_best=("oracle_best", "mean"), **{f"d_{m}": (f"d_{m}", "mean") for m in [f"z_{k}" for k in MON_IMG]}).reset_index()
            for m in [f"z_{k}" for k in MON_IMG]:
                ci_u, ci_t = boot_ci(pu[f"d_{m}"].to_numpy(), pu.town.to_numpy()) if len(pu) >= 2 else ([np.nan] * 2, [np.nan] * 2)
                mh3.append({"target": tgt, "monitor": m, "n_units": len(pu), "mean_auroc_within_fog": float(pu[f"auroc_{m}"].mean()), "mean_oracle_best_auroc": float(pu.oracle_best.mean()),
                            "mean_delta_vs_oracle": float(pu[f"d_{m}"].mean()), "ci_unit_boot": ci_u, "ci_town_boot": ci_t, "n_units_image_gt_oracle": int((pu[f"d_{m}"] > 0).sum())})
    pd.DataFrame(mh3).to_csv(out / "M_H3_within_fog_vs_oracle.csv", index=False)
    pd.concat(su).to_csv(out / "per_unit_summary_pooled_over_fogs.csv", index=False)
    jdump(out / "target_counts.json", {"lane": lane_counts, "stop": stop_counts})
    log["finished"] = now()
    jdump(out / "run_log.json", log)
    print(json.dumps(log))


def stage_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    A = OUT / "analysis"; F = OUT / "figures"; F.mkdir(exist_ok=True)
    INK, GRID = "#222222", "#dddddd"
    col = {"z_contrast": "#1b6ca8", "z_dark": "#d9822b", "z_spec": "#3a9d5d", "o_dist": "#7a3e9d", "o_fog": "#888888", "rnd": "#bbbbbb", "nobox": "#c0392b", "z_maxconf": "#111111", "fail_score": "#111111"}
    names = {"z_contrast": "RMS contrast", "z_dark": "dark channel", "z_spec": "spectral dist.", "o_dist": "distance oracle", "o_fog": "fog oracle", "rnd": "random", "nobox": "no-box indicator", "z_maxconf": "max. confidence", "fail_score": "box confidence"}
    pools = pd.concat([pd.read_csv(A / "pooled_lane.csv"), pd.read_csv(A / "pooled_stop.csv")])
    pools = pools[pools.target.str.contains("fog0-90") | pools.target.str.contains("pooled")]
    for c in ("auroc_ci_unit_boot",):
        pools[c] = pools[c].apply(lambda s: json.loads(s) if isinstance(s, str) else [np.nan, np.nan])
    tg = [t for t in pools.target.unique() if t.startswith(("T-L1", "T-S1", "T-L2")) and "fog0-90" in t and ("fpb" in t or "original" not in t)]
    fig, axs = plt.subplots(1, len(tg), figsize=(3.3 * len(tg), 4.2), sharex=True)
    axs = np.atleast_1d(axs)
    for ax, t in zip(axs, tg):
        d = pools[(pools.target == t) & pools.supported & pools.monitor.isin(list(col))].reset_index(drop=True)
        for i, r in d.iterrows():
            lo, hi = r.auroc_ci_unit_boot
            ax.errorbar(r.auroc, i, xerr=[[r.auroc - lo], [hi - r.auroc]], fmt="o", color=col[r.monitor], capsize=2)
        ax.set_yticks(range(len(d))); ax.set_yticklabels([names[m] for m in d.monitor], fontsize=7)
        ax.axvline(0.5, color=GRID); ax.set_title(t.replace("|fog0-90", "").replace("|pooled", "").replace("|", "\n"), fontsize=7, color=INK); ax.set_xlim(0, 1.02)
        ax.set_xlabel("pooled AUROC (95% unit-bootstrap CI)", fontsize=7)
    fig.tight_layout(); fig.savefig(F / "fig1_pooled_auroc.png", dpi=150); fig.savefig(F / "fig1_pooled_auroc.pdf"); plt.close(fig)
    # per-encounter box-level AUROC
    BR = pd.read_csv(A / "T_S2_box_level_per_encounter.csv"); BR = BR[BR.det_op_variant.str.endswith("all_boxes") & BR.eligible]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for i, (k, g) in enumerate(BR.groupby("det_op_variant")):
        ax.scatter(g.auroc_conf, np.full(len(g), i) + np.random.default_rng(1).uniform(-.12, .12, len(g)), color="#1b6ca8", s=18)
        ax.plot([g.auroc_conf.mean()] * 2, [i - .3, i + .3], color="#111111")
    ax.set_yticks(range(BR.det_op_variant.nunique())); ax.set_yticklabels(sorted(BR.det_op_variant.unique()), fontsize=7)
    ax.axvline(0.5, color=GRID); ax.set_xlabel("per-encounter AUROC of box confidence (correct vs spurious accepted boxes)", fontsize=7); ax.set_xlim(0, 1.02)
    fig.tight_layout(); fig.savefig(F / "fig2_box_level_per_encounter.png", dpi=150); fig.savefig(F / "fig2_box_level_per_encounter.pdf"); plt.close(fig)
    # false-alert rate by fog
    al = pd.concat([pd.read_csv(A / "alerts_lane.csv"), pd.read_csv(A / "alerts_stop.csv")]); al = al[al.alpha == 0.05]
    tg = [t for t in al.target.unique() if ("T-L1" in t and "clrnet" not in t) or ("fpb" in t)]
    fig, axs = plt.subplots(1, len(tg), figsize=(3.0 * len(tg), 3.4), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, t in zip(axs, tg):
        for m in MON_IMG:
            g = al[(al.target == t) & (al.monitor == m)].sort_values("fog")
            ax.plot(g.fog, g.false_alert_rate, "-o", ms=3, color=col[f"z_{m}"], label=names[f"z_{m}"])
        ax.axhline(0.05, color=GRID, ls="--"); ax.set_title(t.replace("|", "\n"), fontsize=7); ax.set_xlabel("fog", fontsize=7); ax.set_ylim(-.02, 1.02)
    axs[0].set_ylabel("false-alert rate among non-failure frames/cells (alpha 0.05)", fontsize=7); axs[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(F / "fig3_false_alert_by_fog.png", dpi=150); fig.savefig(F / "fig3_false_alert_by_fog.pdf"); plt.close(fig)
    # clear alert rates
    ca = pd.read_csv(A / "M_H4_clear_alert_rates.csv"); ca = ca[ca.alpha == 0.05]
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for i, (k, g) in enumerate(ca.groupby("kind")):
        for j, r in enumerate(g.itertuples()):
            ax.bar(i * 4 + j, r.pooled_rate, color=col[f"z_{r.monitor}"])
    ax.axhspan(0.02, 0.10, color=GRID, alpha=.6); ax.axhline(0.05, color="#555555", ls="--")
    ax.set_xticks([1, 5]); ax.set_xticklabels(["lane", "STOP"]); ax.set_ylabel("realised clear alert rate (nominal 0.05)", fontsize=7)
    fig.tight_layout(); fig.savefig(F / "fig4_clear_alert_rate.png", dpi=150); fig.savefig(F / "fig4_clear_alert_rate.pdf"); plt.close(fig)
    print("figures written")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["freeze", "scores", "align", "freeze_scores", "analyze", "figures"])
    ap.add_argument("--pilot", action="store_true"); ap.add_argument("--tag", default=""); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--scores-dir", default=None)
    a = ap.parse_args()
    {"freeze": stage_freeze, "scores": lambda: stage_scores(a.pilot, a.tag), "align": lambda: stage_align(a.pilot, a.tag), "freeze_scores": stage_freeze_scores,
     "analyze": lambda: stage_analyze(a.smoke, a.scores_dir), "figures": stage_figures}[a.stage]()


if __name__ == "__main__":
    main()
