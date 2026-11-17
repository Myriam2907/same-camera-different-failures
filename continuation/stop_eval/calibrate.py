"""Threshold sweeps and operating-point selection.

select_operating_points() only ever receives CALIBRATION rows; the run script
filters role == "calib" before calling it and asserts that no evaluation
recording is present.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def threshold_grid(det: str, step: float = C.SWEEP_STEP) -> np.ndarray:
    lo = C.SCORE_FLOOR[det]
    return np.round(np.arange(lo, C.SWEEP_MAX + step / 2, step), 6)


def coarse_grid(det: str, n: int = 80) -> np.ndarray:
    """Log-spaced grid for expensive per-threshold range computations."""
    return np.unique(np.round(np.geomspace(C.SCORE_FLOOR[det], C.SWEEP_MAX, n), 4))


def sweep_counts(frames: pd.DataFrame, boxes: pd.DataFrame, thresholds: np.ndarray,
                 iou_thr: float = C.IOU_THRESHOLD) -> pd.DataFrame:
    """Per recording and threshold: n_frames, tp, fp (one-to-one), fp_lenient.

    tp at threshold t for a frame = 1 if any box with IoU >= iou_thr has conf >= t.
    """
    key = ["recording", "sample_id"]
    f = frames[key].copy()
    b = boxes.copy()
    b["hit"] = b.iou >= iou_thr
    tp_conf = b[b.hit].groupby(key).conf.max().rename("tp_conf")
    f = f.merge(tp_conf, on=key, how="left").fillna({"tp_conf": -np.inf})
    rows = []
    for rec, fr in f.groupby("recording", sort=False):
        bb = b[b.recording == rec]
        confs = np.sort(bb.conf.to_numpy())
        hit_confs = np.sort(bb.loc[bb.hit, "conf"].to_numpy())
        n_acc = len(confs) - np.searchsorted(confs, thresholds, side="left")
        n_hit = len(hit_confs) - np.searchsorted(hit_confs, thresholds, side="left")
        tpc = fr.tp_conf.to_numpy()
        tp = (tpc[None, :] >= thresholds[:, None]).sum(axis=1)
        rows.append(pd.DataFrame({"recording": rec, "threshold": thresholds,
                                  "n_frames": len(fr), "tp": tp,
                                  "fp": n_acc - tp, "fp_lenient": n_acc - n_hit}))
    out = pd.concat(rows, ignore_index=True)
    meta = frames.drop_duplicates("recording")[["recording", "severity", "trial", "role"]]
    return out.merge(meta, on="recording", how="left")


def select_operating_points(det: str, calib_frames: pd.DataFrame,
                            calib_boxes: pd.DataFrame) -> list[dict]:
    if (calib_frames.role != "calib").any() or (calib_boxes.role != "calib").any():
        raise RuntimeError("evaluation data passed to calibration")
    T = threshold_grid(det)
    s = sweep_counts(calib_frames, calib_boxes, T)
    g = s.groupby("threshold")[["n_frames", "tp", "fp"]].sum().reset_index()
    g["recall"] = g.tp / g.n_frames
    g["fp_per_frame"] = g.fp / g.n_frames
    ops = [{"detector": det, "op_id": "original", "family": "original",
            "target": None, "threshold": C.ORIGINAL_THRESHOLDS[det],
            "note": "manuscript operating point (within-40 m F1 tie, highest threshold)"}]
    for B in C.FP_BUDGETS:
        ok = g[g.fp_per_frame <= B + 1e-12]
        if ok.empty:
            ops.append({"detector": det, "op_id": f"fpb_{B:g}", "family": "fp_budget",
                        "target": B, "threshold": np.nan, "note": "budget not achievable"})
            continue
        t = float(ok.threshold.min())  # lowest threshold within budget = max recall
        note = "budget not binding at score floor" if t == T[0] else ""
        ops.append({"detector": det, "op_id": f"fpb_{B:g}", "family": "fp_budget",
                    "target": B, "threshold": t, "note": note})
    for r in C.MATCHED_RECALLS:
        ok = g[g.recall >= r - 1e-12]
        if ok.empty:
            ops.append({"detector": det, "op_id": f"rec_{r:g}", "family": "matched_recall",
                        "target": r, "threshold": np.nan, "note": "recall not achievable"})
            continue
        t = float(ok.threshold.max())  # highest threshold still reaching recall = fewest FPs
        ops.append({"detector": det, "op_id": f"rec_{r:g}", "family": "matched_recall",
                    "target": r, "threshold": t, "note": ""})
    # attach calibration-set performance at each selected threshold
    for op in ops:
        if np.isnan(op["threshold"]):
            op.update(calib_recall=np.nan, calib_fp_per_frame=np.nan)
            continue
        row = sweep_counts(calib_frames, calib_boxes, np.array([op["threshold"]]))
        n = row.n_frames.sum()
        op.update(calib_recall=float(row.tp.sum() / n),
                  calib_fp_per_frame=float(row.fp.sum() / n))
    return ops
