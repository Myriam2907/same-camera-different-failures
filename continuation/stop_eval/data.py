"""Load saved STOP predictions into two uniform tables.

frames: one row per evaluable frame (sign in view, ground truth available)
    detector, role, recording, severity, trial, sample_id, route_s_m,
    distance_m, gt_x1, gt_y1, gt_x2, gt_y2
boxes:  one row per saved candidate box
    detector, role, recording, severity, trial, sample_id, conf,
    x1, y1, x2, y2, iou

For the deep detectors every saved box is kept with its confidence, so any
threshold above the detector's SCORE_FLOOR can be applied later.
The classical pipelines saved only one output per frame at their frozen
operating point; those boxes get conf = +inf (always accepted) and cannot be
swept.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

GT = ["gt_x1", "gt_y1", "gt_x2", "gt_y2"]


def cond(sev: int) -> str:
    return "clear" if sev == 0 else f"fog{sev}"


def iou_xyxy(b: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Row-wise IoU of two (n, 4) arrays in x1, y1, x2, y2 (continuous coords)."""
    ix = np.clip(np.minimum(b[:, 2], g[:, 2]) - np.maximum(b[:, 0], g[:, 0]), 0, None)
    iy = np.clip(np.minimum(b[:, 3], g[:, 3]) - np.maximum(b[:, 1], g[:, 1]), 0, None)
    inter = ix * iy
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    ag = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
    union = ab + ag - inter
    return np.where(union > 0, inter / union, 0.0)


def _assert_real_csv(p: Path) -> None:
    if not p.exists():
        raise FileNotFoundError(p)
    with p.open("rb") as fh:
        if fh.read(40).startswith(b"version https://git-lfs"):
            raise RuntimeError(f"LFS pointer, not data: {p}")


def _deep_recording(repo: Path, prefix: Path, det: str, role: str,
                    recording: str, sev: int, trial: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    fp = Path(str(prefix) + "_frames.csv")
    bp = Path(str(prefix) + "_raw_boxes.csv")
    for p in (fp, bp):
        _assert_real_csv(p)
    fr_all = pd.read_csv(fp)
    fr = fr_all[fr_all.route_s_m <= 0.0]  # approach phase, as in recover_final_*.py
    frames = pd.DataFrame({
        "detector": det, "role": role, "recording": recording,
        "severity": sev, "trial": trial,
        "sample_id": fr.sample_id.astype(int).values,
        "route_s_m": fr.route_s_m.values,
        "distance_m": fr.distance_to_sign_m.values,
        **{c: fr[c].values for c in GT},
    })
    bx = pd.read_csv(bp)
    if "runtime_class_name" in bx:
        bad = bx[bx.runtime_class_name != "stop sign"]
        if len(bad):
            raise RuntimeError(f"non-STOP classes in {bp}")
    unknown = set(bx.sample_id) - set(fr_all.sample_id)
    if unknown:
        raise RuntimeError(f"{len(unknown)} box sample_ids not in {fp}")
    bx = bx[bx.sample_id.isin(set(fr.sample_id))]
    bx = bx.merge(frames[["sample_id", *GT]], on="sample_id", how="inner")
    iou = iou_xyxy(bx[["x1", "y1", "x2", "y2"]].to_numpy(float), bx[GT].to_numpy(float))
    worst = float(np.abs(iou - bx.iou_with_gt.to_numpy(float)).max()) if len(bx) else 0.0
    if worst > 1e-6:
        raise RuntimeError(f"recomputed IoU disagrees with saved IoU in {bp}: {worst}")
    boxes = pd.DataFrame({
        "detector": det, "role": role, "recording": recording,
        "severity": sev, "trial": trial,
        "sample_id": bx.sample_id.astype(int).values,
        "conf": bx.confidence.astype(float).values,
        "x1": bx.x1.values, "y1": bx.y1.values, "x2": bx.x2.values, "y2": bx.y2.values,
        "iou": iou,
    })
    return frames, boxes


def _classical_recording(repo: Path, det: str, sev: int, trial: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = repo / C.EVAL_DIRS[det] / f"{cond(sev)}_trial_{trial}_per_frame.csv"
    _assert_real_csv(p)
    f = pd.read_csv(p)
    f = f[(f.gt_available == 1) & (f.route_s_m <= 0.0)]
    rec = f"{cond(sev)}_trial_{trial}"
    frames = pd.DataFrame({
        "detector": det, "role": "eval", "recording": rec,
        "severity": sev, "trial": trial,
        "sample_id": f.sample_id.astype(int).values,
        "route_s_m": f.route_s_m.values,
        "distance_m": f.distance_to_sign_m.values,
        "gt_x1": f.gt_bbox_x1.values, "gt_y1": f.gt_bbox_y1.values,
        "gt_x2": f.gt_bbox_x2.values, "gt_y2": f.gt_bbox_y2.values,
    })
    out_col = "raw_detected" if det == "hsv" else "detected"
    o = f[f[out_col] == 1]
    # Correctness for classical outputs uses the saved IoU (the box convention of
    # the original pipeline); recomputed IoU is kept only as a diagnostic.
    boxes = pd.DataFrame({
        "detector": det, "role": "eval", "recording": rec,
        "severity": sev, "trial": trial,
        "sample_id": o.sample_id.astype(int).values,
        "conf": np.inf,
        "x1": o.bbox_x.values, "y1": o.bbox_y.values,
        "x2": (o.bbox_x + o.bbox_w).values, "y2": (o.bbox_y + o.bbox_h).values,
        "iou": o.iou.astype(float).values,
    })
    return frames, boxes


def load_all(repo: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    fs, bs = [], []
    for det in C.DEEP:
        prefix = repo / C.CALIBRATION_SOURCES[det]
        f, b = _deep_recording(repo, prefix, det, "calib", "pilot_clear", 0, 0)
        fs.append(f), bs.append(b)
        for sev in C.SEVERITIES:
            for t in C.TRIALS:
                rec = f"{cond(sev)}_trial_{t}"
                f, b = _deep_recording(repo, repo / C.EVAL_DIRS[det] / rec, det, "eval", rec, sev, t)
                fs.append(f), bs.append(b)
    for det in C.CLASSICAL:
        for sev in C.SEVERITIES:
            for t in C.TRIALS:
                f, b = _classical_recording(repo, det, sev, t)
                fs.append(f), bs.append(b)
    frames = pd.concat(fs, ignore_index=True)
    boxes = pd.concat(bs, ignore_index=True)
    key = ["detector", "recording", "sample_id"]
    if frames.duplicated(key).any():
        raise RuntimeError("duplicate evaluable frames")
    orphan = boxes.merge(frames[key], on=key, how="left", indicator=True)
    if (orphan["_merge"] != "both").any():
        raise RuntimeError("boxes without an evaluable frame")
    return frames, boxes
