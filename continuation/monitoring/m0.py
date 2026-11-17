#!/usr/bin/env python3
"""Monitoring experiment M0 (development scene; no learned model).

Stages (refuse to overwrite; run in the scdf-ufld env, CPU only):
  freeze          protocol + SHA-256 of every input (incl. the 3,045 PNGs) -> m0/protocol_frozen.json
  run --run k     verify hashes; labels (independent rebuild + exact checks), scores, evaluation -> m0/run_k/
  compare         determinism: every output file of run_1 and run_2 must be byte-identical -> m0/determinism.json
Ground truth (GT) is used only for eligibility and labels. Fog severity and true distance are ORACLE baselines and
stratifiers, never monitor inputs. The saved same-position Fourier distance is DIAGNOSTIC only.
Usage (repo root): python -m continuation.monitoring.m0 --stage freeze | run --run 1 | run --run 2 | compare
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results_continuation" / "monitoring" / "m0"
L1 = REPO / "results_continuation" / "lane_eval" / "l1"
FEAS = REPO / "results_continuation" / "lane_eval" / "l1_feasibility"
V2 = REPO / "results_continuation" / "stop_reeval" / "server_v2"
COND = {0: "clear_0", 15: "fog_15", 30: "fog_30", 45: "fog_45", 60: "fog_60", 75: "fog_75", 90: "fog_90"}
SEVS = list(COND)
TRIALS = [1, 2, 3, 4, 5]
SIDS = list(range(51, 138))
IMG_W, IMG_H = 1280, 720

PROTOCOL = {
    "status": "M0 monitoring evaluation on the single CARLA development route; descriptive, not generalisable",
    "frame_set": "joint set: 35 recordings x samples 51-137 (real images, L1 lane outputs, STOP outputs)",
    "labels": {
        "lane_fail_{25,23,21,19}": "eligible at the L1 grid row (lane_eval v1 rules E1-E4); fail = NOT(available AND "
                                    "geometrically valid AND |centre error| <= 0.30 m); available = both boundaries finite, "
                                    "in image, left<right; valid = width within 0.5-1.5 x GT width and left < GT centre < right",
        "stop_miss_{yolo,rfdetr}": "eligible = sign in view on the approach (route_s<=0), GT box not touching the image "
                                   "border (v2); miss = no accepted box (conf >= v2 fpb_0.05 threshold) with IoU >= 0.5",
        "stop_spur_{yolo,rfdetr}": "same eligibility; spurious = >= 1 accepted box with IoU < 0.1 to GT",
        "iou": "recomputed from saved boxes and saved GT (x1,y1,x2,y2 continuous)",
    },
    "rows": {"lane_fail_25": 410, "lane_fail_23": 415, "lane_fail_21": 420, "lane_fail_19": 426},
    "stop_distance_bands_m": [[10, 15], [15, 25], [25, 40], [40, 55]],
    "monitors": "see MONITORS in m0.py (family, deployable, primary, targets)",
    "normalisation": "z-score per monitor with mean/sd of CLEAR frames of the other four trials (leave-one-trial-out), "
                     "within the target frame set and (STOP) the same distance band; sd floor 1e-12",
    "metrics": ["AUPRC (average precision, ties grouped) with prevalence", "AUROC (Mann-Whitney, ties averaged)",
                "risk-coverage: AURC, oracle AURC, excess AURC, selective risk at 80/90/95 % coverage (ties by expectation)",
                "alert budget: per trial, threshold = (1-alpha) quantile of clear z of the other four trials; realised "
                "alert rate, false-alert rate, recall, precision per fog level; alpha in {0.01, 0.05, 0.10}"],
    "strata": {"lane": "within fog level (primary); pooled (secondary)",
               "stop": "within distance band, within fog, fog x band (primary); pooled (secondary)"},
    "support_rule": ">= 30 failures and >= 30 non-failures, else reported as UNSUPPORTED with counts",
    "trial_variability": "per-trial AUPRC/AUROC within supported strata when the trial has >= 5 of each class; min-max",
    "near_tie_sensitivity": "lane targets recomputed without L1 near-tie cells",
    "baselines": {"fog_oracle": "severity (oracle, not deployable)",
                  "distance_oracle": "true distance; orientation fixed: + for lane and STOP miss, - for STOP spurious",
                  "random": "uniform, numpy default_rng(20261117) per target"},
    "random_seed": 20261117,
    "determinism": "two independent runs; all output files byte-identical",
}

# family, deployable, primary, targets ("lane", "stop_yolo", "stop_rfdetr", "all")
MONITORS = {
    "img_contrast_full": ("image_only", True, True, "all"),
    "img_darkchannel_full": ("image_only", True, True, "all"),
    "img_specdist_pooled_full": ("image_only", True, True, "all"),
    "img_brightness_absz_full": ("image_only", True, True, "all"),
    "img_gradient_full": ("image_only", True, False, "all"),
    "img_lapvar_full": ("image_only", True, False, "all"),
    "img_saturation_full": ("image_only", True, False, "all"),
    "img_hfratio_full": ("image_only", True, False, "all"),
    "img_specslope_full": ("image_only", True, False, "all"),
    "img_contrast_road": ("image_only", True, False, "all"),
    "img_darkchannel_road": ("image_only", True, False, "all"),
    "img_contrast_upper": ("image_only", True, False, "all"),
    "img_darkchannel_upper": ("image_only", True, False, "all"),
    "lane_pexist_far": ("model_dependent", True, True, "lane"),
    "lane_margin_far": ("model_dependent", True, True, "lane"),
    "lane_reach": ("output_derived", True, False, "lane"),
    "lane_width_instability": ("task_specific", True, True, "lane"),
    "stop_maxconf_neg": ("model_dependent", True, True, "stop"),
    "stop_ncand": ("model_dependent", True, True, "stop"),
    "stop_confgap_neg": ("model_dependent", True, False, "stop"),
    "stop_n_accepted": ("output_derived", True, False, "stop"),
    "stop_track_loss": ("task_specific", True, True, "stop"),
    "stop_unsupported": ("task_specific", True, True, "stop"),
    "fog_oracle": ("baseline_oracle", False, True, "all"),
    "distance_oracle": ("baseline_oracle", False, True, "all"),
    "random": ("baseline_random", True, True, "all"),
    "diag_fourier_samepos": ("diagnostic_reference", False, False, "all"),
}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rec(sev, t):
    return f"stop3_{COND[sev]}_drift_0p75_trial_{t}"


def stop_name(sev, t):
    return ("clear" if sev == 0 else f"fog{sev}") + f"_trial_{t}"


def input_files() -> list[Path]:
    fs = [L1 / "inference/pass_1/per_frame_grid_predictions.csv", L1 / "inference/pass_1/anchors_all_lanes.csv.gz",
          L1 / "analysis/per_frame_cells.csv.gz", L1 / "protocol_frozen.json", FEAS / "eligibility_dense_rows.csv",
          V2 / "per_recording_metrics.csv", V2 / "thresholds_frozen.json", V2 / "eligibility_v2_frozen.json",
          REPO / "results/final/fourier_monitor/position_distances.csv"]
    for det in ("yolo", "rfdetr"):
        for s in SEVS:
            for t in TRIALS:
                fs += [REPO / f"results/final/stop_{det}/{stop_name(s, t)}_frames.csv",
                       REPO / f"results/final/stop_{det}/{stop_name(s, t)}_raw_boxes.csv"]
    for s in SEVS:
        for t in TRIALS:
            fs.append(REPO / f"data/recordings/{rec(s, t)}/frames.csv")
            fs += [REPO / f"data/recordings/{rec(s, t)}/frames/{i:04d}.png" for i in SIDS]
    return fs


def _hash_one(p):
    return str(p.relative_to(REPO)), sha(p)


def hash_inputs() -> dict:
    with ProcessPoolExecutor(32) as ex:
        return dict(ex.map(_hash_one, input_files(), chunksize=64))


# ------------------------------------------------------------------ freeze
def stage_freeze() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists")
    OUT.mkdir(parents=True)
    h = hash_inputs()
    code = {"m0.py": sha(Path(__file__))}
    fz = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "protocol": PROTOCOL,
          "monitors": {k: dict(zip(("family", "deployable", "primary", "targets"), v)) for k, v in MONITORS.items()},
          "code_sha256": code, "n_inputs": len(h), "inputs_sha256": h,
          "inputs_digest": hashlib.sha256(json.dumps(h, sort_keys=True).encode()).hexdigest()}
    (OUT / "protocol_frozen.json").write_text(json.dumps(fz, indent=1))
    print(json.dumps({k: fz[k] for k in ("frozen_utc", "code_sha256", "n_inputs", "inputs_digest")}, indent=1))


# ------------------------------------------------------------------ labels
def lane_labels() -> tuple[pd.DataFrame, dict]:
    el = pd.read_csv(FEAS / "eligibility_dense_rows.csv")
    pr = pd.read_csv(L1 / "inference/pass_1/per_frame_grid_predictions.csv")
    out, chk = [], {}
    cells = pd.read_csv(L1 / "analysis/per_frame_cells.csv.gz")
    for name, row in PROTOCOL["rows"].items():
        e = el[(el.row_y == row) & (el.eligible == 1) & el.sample_id.between(51, 137)]
        e = e[["trial", "sample_id", "gt_x", "gt_left_x", "gt_right_x", "gt_width_px", "m_per_px", "camera_range_m"]]
        p = pr[pr.row_y == row][["severity", "trial", "sample_id", "left_x", "right_x"]]
        x = p.merge(e, on=["trial", "sample_id"], how="inner")
        L, R = x.left_x.to_numpy(float), x.right_x.to_numpy(float)
        with np.errstate(invalid="ignore"):
            avail = np.isfinite(L) & np.isfinite(R) & (L >= 0) & (L < IMG_W) & (R >= 0) & (R < IMG_W) & (L < R)
            w = R - L
            valid = avail & (w >= 0.5 * x.gt_width_px) & (w <= 1.5 * x.gt_width_px) & (L < x.gt_x) & (x.gt_x < R)
            err = np.abs((L + R) / 2 - x.gt_x) * x.m_per_px
        fail = ~(avail & valid & (err <= 0.30))
        x = x.assign(target=name, fail=fail.astype(int), distance_m=x.camera_range_m,
                     missing_right=(np.isfinite(L) & ~np.isfinite(R)).astype(int),
                     missing_both=(~np.isfinite(L) & ~np.isfinite(R)).astype(int))
        c = cells[cells.row_y == row]
        cf = (~((c.available == 1) & (c.geom_valid == 1) & (c.abs_e_m <= 0.30))).astype(int)
        cmp_ = x.merge(c.assign(fail_l1=cf)[["severity", "trial", "sample_id", "fail_l1", "near_tie"]],
                       on=["severity", "trial", "sample_id"], how="outer", indicator=True)
        chk[name] = {"cells": int(len(x)), "cells_l1": int(len(c)), "unmatched": int((cmp_._merge != "both").sum()),
                     "label_disagreements": int((cmp_.fail != cmp_.fail_l1).sum()),
                     "failures": int(x.fail.sum()),
                     "failures_by_fog": {int(k): int(v) for k, v in x.groupby("severity").fail.sum().items()}}
        x = x.merge(c[["severity", "trial", "sample_id", "near_tie"]], on=["severity", "trial", "sample_id"])
        out.append(x[["target", "severity", "trial", "sample_id", "distance_m", "fail", "near_tie",
                      "missing_right", "missing_both"]])
    return pd.concat(out, ignore_index=True), chk


def iou(b, g):
    ix = np.clip(np.minimum(b[:, 2], g[:, 2]) - np.maximum(b[:, 0], g[:, 0]), 0, None)
    iy = np.clip(np.minimum(b[:, 3], g[:, 3]) - np.maximum(b[:, 1], g[:, 1]), 0, None)
    inter = ix * iy
    u = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) + (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]) - inter
    return np.where(u > 0, inter / u, 0.0)


def stop_tables():
    thr = {o["detector"]: o["threshold"] for o in json.loads((V2 / "thresholds_frozen.json").read_text())["operating_points"]
           if o["op_id"] == "fpb_0.05"}
    frames, boxes = [], []
    for det in ("yolo", "rfdetr"):
        for s in SEVS:
            for t in TRIALS:
                f = pd.read_csv(REPO / f"results/final/stop_{det}/{stop_name(s, t)}_frames.csv")
                f = f[f.route_s_m <= 0.0]
                b = pd.read_csv(REPO / f"results/final/stop_{det}/{stop_name(s, t)}_raw_boxes.csv")
                border = (f.gt_x1 <= 0) | (f.gt_y1 <= 0) | (f.gt_x2 >= IMG_W - 1) | (f.gt_y2 >= IMG_H - 1)
                ff = f.assign(detector=det, severity=s, trial=t, eligible=(~border).astype(int))
                frames.append(ff[["detector", "severity", "trial", "sample_id", "route_s_m", "distance_to_sign_m",
                                  "gt_x1", "gt_y1", "gt_x2", "gt_y2", "eligible"]])
                bb = b.merge(ff[["sample_id", "gt_x1", "gt_y1", "gt_x2", "gt_y2"]], on="sample_id", how="inner")
                bb["iou_re"] = iou(bb[["x1", "y1", "x2", "y2"]].to_numpy(float), bb[["gt_x1", "gt_y1", "gt_x2", "gt_y2"]].to_numpy(float))
                bb["accepted"] = (bb.confidence >= thr[det]).astype(int)
                boxes.append(bb.assign(detector=det, severity=s, trial=t)[
                    ["detector", "severity", "trial", "sample_id", "confidence", "x1", "y1", "x2", "y2", "iou_re", "accepted"]])
    return pd.concat(frames, ignore_index=True), pd.concat(boxes, ignore_index=True), thr


def stop_labels(F, B) -> tuple[pd.DataFrame, dict]:
    a = B[B.accepted == 1]
    g = a.groupby(["detector", "severity", "trial", "sample_id"]).agg(
        n_acc=("accepted", "size"), n_hit=("iou_re", lambda s: int((s >= 0.5).sum())),
        n_spur=("iou_re", lambda s: int((s < 0.1).sum()))).reset_index()
    x = F[F.eligible == 1].merge(g, on=["detector", "severity", "trial", "sample_id"], how="left").fillna(
        {"n_acc": 0, "n_hit": 0, "n_spur": 0})
    x["tp"] = (x.n_hit > 0).astype(int)
    x["fp_one_to_one"] = (x.n_acc - x.tp).astype(int)
    x["miss"] = 1 - x.tp
    x["spur"] = (x.n_spur > 0).astype(int)
    # exact check against server_v2 (all eligible frames, op fpb_0.05)
    v2 = pd.read_csv(V2 / "per_recording_metrics.csv")
    v2 = v2[v2.op_id == "fpb_0.05"]
    agg = x.groupby(["detector", "severity", "trial"]).agg(n=("tp", "size"), tp=("tp", "sum"), fp=("fp_one_to_one", "sum")).reset_index()
    m = agg.merge(v2[["detector", "severity", "trial", "n_frames", "tp", "fp"]], on=["detector", "severity", "trial"],
                  suffixes=("", "_v2"))
    chk = {"recordings_compared": int(len(m)), "n_frames_mismatch": int((m.n != m.n_frames).sum()),
           "tp_mismatch": int((m.tp != m.tp_v2).sum()), "fp_mismatch": int((m.fp != m.fp_v2).sum()),
           "miss_total": {d: int(v) for d, v in x.groupby("detector").miss.sum().items()},
           "spur_frames_total": {d: int(v) for d, v in x.groupby("detector").spur.sum().items()}}
    j = x[x.sample_id.between(51, 137)]
    out = []
    for det in ("yolo", "rfdetr"):
        d = j[j.detector == det]
        for lab, col in (("stop_miss", "miss"), ("stop_spur", "spur")):
            out.append(pd.DataFrame({"target": f"{lab}_{det}", "severity": d.severity, "trial": d.trial,
                                     "sample_id": d.sample_id, "distance_m": d.distance_to_sign_m, "fail": d[col],
                                     "near_tie": False, "missing_right": 0, "missing_both": 0}))
    return pd.concat(out, ignore_index=True), chk


# ------------------------------------------------------------------ image scores
def radial_profile(gray: np.ndarray) -> np.ndarray:
    p = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))) ** 2)
    h, w = gray.shape
    yy, xx = np.indices((h, w))
    r = np.hypot(yy - h // 2, xx - w // 2).astype(int)
    rmax = min(h, w) // 2
    m = r < rmax
    prof = np.bincount(r[m], p[m], minlength=rmax) / np.maximum(np.bincount(r[m], minlength=rmax), 1)
    return prof


def _image_feats(args):
    import cv2
    s, t, sid = args
    img = cv2.imread(str(REPO / f"data/recordings/{rec(s, t)}/frames/{sid:04d}.png"), cv2.IMREAD_COLOR)
    if img is None or img.shape[:2] != (IMG_H, IMG_W):
        raise RuntimeError(f"bad image {s} {t} {sid}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dark = cv2.erode(img.min(axis=2), np.ones((15, 15), np.uint8)).astype(np.float64) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    bands = {"full": slice(0, IMG_H), "road": slice(410, 505), "upper": slice(0, IMG_H // 2)}
    f = {"severity": s, "trial": t, "sample_id": sid}
    for b, sl in bands.items():
        f[f"contrast_{b}"] = float(gray[sl].std())
        f[f"darkchannel_{b}"] = float(dark[sl].mean())
        f[f"gradient_{b}"] = float(gmag[sl].mean())
        f[f"lapvar_{b}"] = float(lap[sl].var())
        f[f"saturation_{b}"] = float(hsv[sl][..., 1].mean() / 255.0)
        f[f"brightness_{b}"] = float(gray[sl].mean())
    prof = radial_profile(gray)
    r = np.arange(len(prof))
    power = np.expm1(prof)
    f["hfratio_full"] = float(power[r >= 0.25 * len(prof)].sum() / power[1:].sum())
    sel = (r >= 10) & (r < 300)
    f["specslope_full"] = float(np.polyfit(np.log(r[sel]), np.log(np.maximum(power[sel], 1e-300)), 1)[0])
    return f, prof / prof.sum()


def image_scores() -> tuple[pd.DataFrame, np.ndarray]:
    jobs = [(s, t, sid) for s in SEVS for t in TRIALS for sid in SIDS]
    with ProcessPoolExecutor(32) as ex:
        res = list(ex.map(_image_feats, jobs, chunksize=16))
    feats = pd.DataFrame([r[0] for r in res])
    profs = np.stack([r[1] for r in res])
    return feats, profs


# ------------------------------------------------------------------ model / task scores
def lane_model_scores() -> pd.DataFrame:
    a = pd.read_csv(L1 / "inference/pass_1/anchors_all_lanes.csv.gz")
    a = a[a.lane.isin([1, 2])]
    far = a[a.anchor_k.between(17, 24)]
    g = far.groupby(["severity", "trial", "sample_id"]).agg(pex=("p_exist", "mean"), mar=("margin", "mean")).reset_index()
    valid = a[a.valid == 1].groupby(["severity", "trial", "sample_id", "lane"]).anchor_k.min().unstack().reindex(columns=[1, 2])
    reach = valid.fillna(72).max(axis=1).rename("reach").reset_index()
    g = g.merge(reach, on=["severity", "trial", "sample_id"], how="left")
    pr = pd.read_csv(L1 / "inference/pass_1/per_frame_grid_predictions.csv")
    w = pr[pr.row_y == 426].sort_values(["severity", "trial", "sample_id"]).copy()
    w["width"] = np.where((w.success == 1), w.right_x - w.left_x, np.nan)
    inst = []
    for (s, t), d in w.groupby(["severity", "trial"]):
        ws = d.width.to_numpy()
        for i, sid in enumerate(d.sample_id.to_numpy()):
            prev = ws[max(0, i - 4):i]
            prev = prev[np.isfinite(prev)]
            if not np.isfinite(ws[i]):
                v = 1.0
            elif len(prev) == 0:
                v = 0.0
            else:
                med = np.median(prev)
                v = abs(ws[i] - med) / med
            inst.append((s, t, sid, v))
    g = g.merge(pd.DataFrame(inst, columns=["severity", "trial", "sample_id", "inst"]), on=["severity", "trial", "sample_id"])
    return pd.DataFrame({"severity": g.severity, "trial": g.trial, "sample_id": g.sample_id,
                         "lane_pexist_far": 1 - g.pex, "lane_margin_far": -g.mar, "lane_reach": g.reach,
                         "lane_width_instability": g.inst})


def stop_model_scores(F, B) -> pd.DataFrame:
    out = []
    for det in ("yolo", "rfdetr"):
        f = F[F.detector == det].sort_values(["severity", "trial", "route_s_m"])
        b = B[B.detector == det]
        top = b.sort_values(["severity", "trial", "sample_id", "confidence"], ascending=[True, True, True, False])
        g = top.groupby(["severity", "trial", "sample_id"]).confidence.agg(
            c1="max", n="size", c2=lambda s: s.iloc[1] if len(s) > 1 else 0.0).reset_index()
        acc = b[b.accepted == 1]
        nacc = acc.groupby(["severity", "trial", "sample_id"]).size().rename("nacc").reset_index()
        x = f.merge(g, on=["severity", "trial", "sample_id"], how="left").merge(nacc, on=["severity", "trial", "sample_id"], how="left")
        x = x.fillna({"c1": 0.0, "n": 0, "c2": 0.0, "nacc": 0})
        tl, un = [], []
        for (s, t), d in x.groupby(["severity", "trial"]):
            d = d.sort_values("route_s_m")
            ab = acc[(acc.severity == s) & (acc.trial == t)]
            byf = {sid: grp[["x1", "y1", "x2", "y2"]].to_numpy(float) for sid, grp in ab.groupby("sample_id")}
            rs = d.route_s_m.to_numpy()
            sids = d.sample_id.to_numpy()
            for i, sid in enumerate(sids):
                prev = [sids[j] for j in range(len(sids)) if rs[i] - 2.0 + 1e-9 < rs[j] < rs[i] - 1e-9]
                prev_with = sum(1 for p in prev if p in byf)
                cur = byf.get(sid, np.zeros((0, 4)))
                tl.append((s, t, sid, float(prev_with) if len(cur) == 0 else 0.0))
                pb = np.concatenate([byf[p] for p in prev if p in byf]) if prev_with else np.zeros((0, 4))
                n_un = 0
                for bx in cur:
                    if len(pb) == 0:
                        n_un += 1
                        continue
                    cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
                    w, h = bx[2] - bx[0], bx[3] - bx[1]
                    pcx, pcy = (pb[:, 0] + pb[:, 2]) / 2, (pb[:, 1] + pb[:, 3]) / 2
                    pw, ph = pb[:, 2] - pb[:, 0], pb[:, 3] - pb[:, 1]
                    gate = 1.5 * np.maximum(max(w, h), np.maximum(pw, ph))
                    ratio = np.sqrt((w * h) / np.maximum(pw * ph, 1e-9))
                    ok = (np.hypot(pcx - cx, pcy - cy) <= gate) & (ratio >= 0.5) & (ratio <= 2.0)
                    n_un += int(not ok.any())
                un.append((s, t, sid, float(n_un)))
        tl = pd.DataFrame(tl, columns=["severity", "trial", "sample_id", "stop_track_loss"])
        un = pd.DataFrame(un, columns=["severity", "trial", "sample_id", "stop_unsupported"])
        x = x.merge(tl, on=["severity", "trial", "sample_id"]).merge(un, on=["severity", "trial", "sample_id"])
        out.append(pd.DataFrame({"detector": det, "severity": x.severity, "trial": x.trial, "sample_id": x.sample_id,
                                 "stop_maxconf_neg": 1 - x.c1, "stop_ncand": x.n, "stop_confgap_neg": -(x.c1 - x.c2),
                                 "stop_n_accepted": x.nacc, "stop_track_loss": x.stop_track_loss,
                                 "stop_unsupported": x.stop_unsupported}))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ metrics
def auroc(y, s):
    y = np.asarray(y, int); s = np.asarray(s, float)
    npos, nneg = y.sum(), len(y) - y.sum()
    if npos == 0 or nneg == 0:
        return np.nan
    r = pd.Series(s).rank(method="average").to_numpy()
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def auprc(y, s):
    y = np.asarray(y, int); s = np.asarray(s, float)
    if y.sum() == 0:
        return np.nan
    d = pd.DataFrame({"s": s, "y": y}).groupby("s", sort=True).y.agg(["sum", "size"]).iloc[::-1]
    tp = d["sum"].cumsum().to_numpy(); n = d["size"].cumsum().to_numpy()
    prec, rec = tp / n, tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def risk_coverage(y, s):
    y = np.asarray(y, float); s = np.asarray(s, float); N = len(y)
    d = pd.DataFrame({"s": s, "y": y}).groupby("s", sort=True).y.agg(["sum", "size"])
    cum_n, cum_f = d["size"].cumsum().to_numpy(), d["sum"].cumsum().to_numpy()
    aurc = float(np.sum(d["size"].to_numpy() / N * cum_f / cum_n))
    ys = np.sort(y)
    k = np.arange(1, N + 1)
    oracle = float(np.mean(np.cumsum(ys) / k))
    def at(c):
        target = c * N
        i = np.searchsorted(cum_n, target)
        prev_n = cum_n[i - 1] if i > 0 else 0
        prev_f = cum_f[i - 1] if i > 0 else 0
        rate = d["sum"].iat[i] / d["size"].iat[i]
        return float((prev_f + (target - prev_n) * rate) / target)
    return {"aurc": aurc, "aurc_oracle": oracle, "excess_aurc": aurc - oracle,
            "risk_at_80": at(0.80), "risk_at_90": at(0.90), "risk_at_95": at(0.95), "risk_full": float(y.mean())}


def monitors_for(target: str) -> list[str]:
    kind = "lane" if target.startswith("lane") else "stop"
    return [m for m, v in MONITORS.items() if v[3] in ("all", kind)]


def band_of(d):
    for lo, hi in PROTOCOL["stop_distance_bands_m"]:
        if lo <= d < hi:
            return f"{lo}-{hi}"
    return "other"


def normalise(df: pd.DataFrame, mons: list[str], group_cols: list[str]) -> pd.DataFrame:
    """LOO-by-trial z-scores from clear frames, within group_cols (e.g. band)."""
    z = df.copy()
    for m in mons:
        z[m] = np.nan
    for t in TRIALS:
        cal = df[(df.severity == 0) & (df.trial != t)]
        tgt = df.trial == t
        for key, g in (df[tgt].groupby(group_cols) if group_cols else [((), df[tgt])]):
            c = cal
            if group_cols:
                kk = key if isinstance(key, tuple) else (key,)
                for col, v in zip(group_cols, kk):
                    c = c[c[col] == v]
            for m in mons:
                mu, sd = c[m].mean(), c[m].std(ddof=0)
                z.loc[g.index, m] = (g[m] - mu) / max(sd if np.isfinite(sd) else 0.0, 1e-12)
    return z


def evaluate_target(df: pd.DataFrame, target: str, rng_seed: int):
    mons = [m for m in monitors_for(target) if m in df.columns]
    stop = target.startswith("stop")
    df = df.copy()
    if stop:
        df["band"] = df.distance_m.map(band_of)
    z = normalise(df, mons, ["band"] if stop else [])
    strata = [("pooled", "all", z)]
    for s in SEVS:
        strata.append(("fog", str(s), z[z.severity == s]))
    if stop:
        for b in sorted(z.band.unique()):
            strata.append(("band", b, z[z.band == b]))
            for s in SEVS:
                strata.append(("fog_x_band", f"{s}|{b}", z[(z.band == b) & (z.severity == s)]))
    rows, rc, tv = [], [], []
    for kind, key, d in strata:
        npos, nneg = int(d.fail.sum()), int(len(d) - d.fail.sum())
        sup = npos >= 30 and nneg >= 30
        base = {"target": target, "stratum": kind, "key": key, "n": len(d), "n_fail": npos, "n_ok": nneg,
                "prevalence": npos / len(d) if len(d) else np.nan, "supported": sup}
        if not sup:
            rows.append({**base, "monitor": None})
            continue
        for m in mons:
            if d[m].isna().all():
                continue
            rows.append({**base, "monitor": m, "auprc": auprc(d.fail, d[m]), "auroc": auroc(d.fail, d[m])})
            rc.append({**base, "monitor": m, **risk_coverage(d.fail, d[m])})
            for t in TRIALS:
                dt = d[d.trial == t]
                p_, n_ = int(dt.fail.sum()), int(len(dt) - dt.fail.sum())
                tv.append({**base, "monitor": m, "trial": t, "n_fail_t": p_, "n_ok_t": n_,
                           "auprc_t": auprc(dt.fail, dt[m]) if p_ >= 5 and n_ >= 5 else np.nan,
                           "auroc_t": auroc(dt.fail, dt[m]) if p_ >= 5 and n_ >= 5 else np.nan})
    # alert budget (clear LOO thresholds within the target frame set; STOP within band)
    ab = []
    for alpha in (0.01, 0.05, 0.10):
        for m in mons:
            if m in ("fog_oracle", "distance_oracle", "diag_fourier_samepos") or z[m].isna().all():
                continue
            for t in TRIALS:
                cal = z[(z.severity == 0) & (z.trial != t)]
                tgt = z[z.trial == t]
                groups = [("all", cal, tgt)] if not stop else [(b, cal[cal.band == b], tgt[tgt.band == b]) for b in sorted(z.band.unique())]
                for b, c, g in groups:
                    if len(c) == 0 or len(g) == 0:
                        continue
                    thr = float(np.quantile(c[m].to_numpy(), 1 - alpha, method="higher"))
                    al = g[m] > thr
                    for s, gg in g.assign(alert=al).groupby("severity"):
                        ab.append({"target": target, "monitor": m, "alpha": alpha, "trial": t, "band": b, "severity": s,
                                   "n": len(gg), "n_fail": int(gg.fail.sum()), "alerts": int(gg.alert.sum()),
                                   "false_alerts": int((gg.alert & (gg.fail == 0)).sum()),
                                   "true_alerts": int((gg.alert & (gg.fail == 1)).sum())})
    return pd.DataFrame(rows), pd.DataFrame(rc), pd.DataFrame(tv), pd.DataFrame(ab), z


# ------------------------------------------------------------------ run
def stage_run(k: int) -> None:
    fz = json.loads((OUT / "protocol_frozen.json").read_text())
    if sha(Path(__file__)) != fz["code_sha256"]["m0.py"]:
        raise SystemExit("m0.py changed after freezing")
    h = hash_inputs()
    if h != fz["inputs_sha256"]:
        bad = [p for p in fz["inputs_sha256"] if h.get(p) != fz["inputs_sha256"][p]]
        raise SystemExit(f"inputs changed after freezing: {bad[:5]}")
    d = OUT / f"run_{k}"
    if d.exists():
        raise SystemExit(f"{d} exists")
    d.mkdir()
    # labels
    lane, lane_chk = lane_labels()
    F, B, thr = stop_tables()
    stop, stop_chk = stop_labels(F, B)
    labels = pd.concat([lane, stop], ignore_index=True)
    g1 = {"lane": lane_chk, "stop": stop_chk, "stop_thresholds": thr}
    exp_lane25 = {0: 0, 15: 1, 30: 42, 45: 0, 60: 1, 75: 31, 90: 116}
    g1["G1_pass"] = bool(all(v["unmatched"] == 0 and v["label_disagreements"] == 0 for v in lane_chk.values())
                         and lane_chk["lane_fail_25"]["failures_by_fog"] == exp_lane25
                         and stop_chk["n_frames_mismatch"] == 0 and stop_chk["tp_mismatch"] == 0 and stop_chk["fp_mismatch"] == 0
                         and stop_chk["recordings_compared"] == 70)
    (d / "label_checks.json").write_text(json.dumps(g1, indent=1, sort_keys=True))
    if not g1["G1_pass"]:
        raise SystemExit("G1 label reconstruction FAILED")
    labels.sort_values(["target", "severity", "trial", "sample_id"]).to_csv(d / "labels.csv", index=False)
    # scores
    feats, profs = image_scores()
    img = feats[["severity", "trial", "sample_id"]].copy()
    for b in ("full", "road", "upper"):
        img[f"img_contrast_{b}"] = -feats[f"contrast_{b}"]
        img[f"img_darkchannel_{b}"] = feats[f"darkchannel_{b}"]
    img["img_gradient_full"] = -feats.gradient_full
    img["img_lapvar_full"] = -np.log(feats.lapvar_full)
    img["img_saturation_full"] = -feats.saturation_full
    img["img_hfratio_full"] = -feats.hfratio_full
    img["img_specslope_full"] = -feats.specslope_full
    # pooled clear spectral distance and brightness deviation, LOO by trial over ALL clear frames of other trials
    sd_, bz = np.zeros(len(feats)), np.zeros(len(feats))
    for t in TRIALS:
        cal = ((feats.severity == 0) & (feats.trial != t)).to_numpy()
        tgt = (feats.trial == t).to_numpy()
        ref = profs[cal].mean(axis=0)
        sd_[tgt] = np.abs(profs[tgt] - ref).sum(axis=1)
        mu, sd = feats.brightness_full[cal].mean(), feats.brightness_full[cal].std(ddof=0)
        bz[tgt] = np.abs((feats.brightness_full[tgt] - mu) / sd)
    img["img_specdist_pooled_full"] = sd_
    img["img_brightness_absz_full"] = bz
    fourier = pd.read_csv(REPO / "results/final/fourier_monitor/position_distances.csv")
    img = img.merge(fourier[["severity", "trial", "sample_id", "spectral_distance_l1"]].rename(
        columns={"spectral_distance_l1": "diag_fourier_samepos"}), on=["severity", "trial", "sample_id"], how="left")
    lanes = lane_model_scores()
    stops = stop_model_scores(F, B)
    feats.to_csv(d / "image_features_raw.csv", index=False)
    img.to_csv(d / "scores_image.csv", index=False)
    lanes.to_csv(d / "scores_lane_model.csv", index=False)
    stops.to_csv(d / "scores_stop_model.csv", index=False)
    # G2 provenance: score tables carry no GT/label/geometry columns
    forbidden = {"gt_x", "gt_x1", "gt_y1", "gt_x2", "gt_y2", "gt_width_px", "iou_re", "fail", "distance_m",
                 "distance_to_sign_m", "camera_range_m", "m_per_px", "route_s_m"}
    leak = {n: sorted(set(t.columns) & forbidden) for n, t in (("image", img), ("lane", lanes), ("stop", stops))}
    g2 = {"score_tables_columns_forbidden": leak, "G2_pass": all(len(v) == 0 for v in leak.values())}
    (d / "provenance_check.json").write_text(json.dumps(g2, indent=1, sort_keys=True))
    if not g2["G2_pass"]:
        raise SystemExit("G2 provenance FAILED")
    # evaluation
    rng_seed = PROTOCOL["random_seed"]
    alls = {k_: [] for k_ in ("metrics", "riskcov", "trialvar", "alerts")}
    nt_rows = []
    for target in sorted(labels.target.unique()):
        lab = labels[labels.target == target].reset_index(drop=True)
        x = lab.merge(img, on=["severity", "trial", "sample_id"], how="left")
        if target.startswith("lane"):
            x = x.merge(lanes, on=["severity", "trial", "sample_id"], how="left")
            x["distance_oracle"] = x.distance_m
        else:
            det = target.split("_")[-1]
            x = x.merge(stops[stops.detector == det].drop(columns="detector"), on=["severity", "trial", "sample_id"], how="left")
            x["distance_oracle"] = x.distance_m if target.startswith("stop_miss") else -x.distance_m
        x["fog_oracle"] = x.severity.astype(float)
        x["random"] = np.random.default_rng(rng_seed).random(len(x))
        mt, rc, tv, ab, _ = evaluate_target(x, target, rng_seed)
        for k_, v in (("metrics", mt), ("riskcov", rc), ("trialvar", tv), ("alerts", ab)):
            alls[k_].append(v)
        if target.startswith("lane"):
            xn = x[~x.near_tie.astype(bool)].reset_index(drop=True)
            mtn, _, _, _, _ = evaluate_target(xn, target, rng_seed)
            nt_rows.append(mtn.assign(variant="near_tie_cells_excluded"))
    for k_, v in alls.items():
        pd.concat(v, ignore_index=True).to_csv(d / f"{k_}.csv", index=False)
    pd.concat(nt_rows, ignore_index=True).to_csv(d / "metrics_near_tie_excluded.csv", index=False)
    print(json.dumps({"G1": g1["G1_pass"], "G2": g2["G2_pass"], "lane": lane_chk, "stop": stop_chk}, indent=1, default=str))


def stage_compare() -> None:
    f = OUT / "determinism.json"
    if f.exists():
        raise SystemExit(f"{f} exists")
    r1, r2 = OUT / "run_1", OUT / "run_2"
    n1 = sorted(p.name for p in r1.iterdir())
    n2 = sorted(p.name for p in r2.iterdir())
    res = {"files_run1": n1, "same_file_set": n1 == n2,
           "per_file": {n: sha(r1 / n) == sha(r2 / n) for n in n1 if (r2 / n).exists()}}
    res["G5_pass"] = res["same_file_set"] and all(res["per_file"].values())
    f.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["freeze", "run", "compare"])
    ap.add_argument("--run", type=int, default=1)
    a = ap.parse_args()
    {"freeze": stage_freeze, "run": lambda: stage_run(a.run), "compare": stage_compare}[a.stage]()


if __name__ == "__main__":
    main()
