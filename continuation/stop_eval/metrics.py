"""Metric definitions. Each function documents exactly what it counts.

Conventions
-----------
* One STOP sign per evaluable frame (the saved ground truth has one box).
* One-to-one matching: among accepted boxes in a frame, at most ONE can be a
  true positive (IoU >= 0.5 with the GT). Every other accepted box, including a
  second box that also overlaps the sign, is a false positive. The original
  study counted only IoU < 0.5 boxes as false positives ("lenient"); both
  counts are reported so the effect of the convention is visible.
* Because there is one GT per frame, box-level recall equals the manuscript's
  frame-level correct-detection coverage.
* Range quantities use the saved CARLA distance_to_sign_m (3-D camera-to-sign).
* Windows are measured in metres of route travel, never in time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ["detector", "recording", "sample_id"]


# ----------------------------------------------------------------- matching
def frame_outcomes(frames: pd.DataFrame, accepted: pd.DataFrame, iou_thr: float) -> pd.DataFrame:
    """Per evaluable frame: n_accepted, tp (0/1), fp (one-to-one), fp_lenient."""
    if len(accepted):
        a = accepted.assign(hit=(accepted.iou >= iou_thr).astype(int))
        g = a.groupby(KEY).agg(n_accepted=("hit", "size"), n_hit=("hit", "sum")).reset_index()
    else:
        g = pd.DataFrame(columns=[*KEY, "n_accepted", "n_hit"])
    out = frames.merge(g, on=KEY, how="left")
    out[["n_accepted", "n_hit"]] = out[["n_accepted", "n_hit"]].fillna(0).astype(int)
    out["tp"] = (out.n_hit > 0).astype(int)
    out["fp"] = out.n_accepted - out.tp
    out["fp_lenient"] = out.n_accepted - out.n_hit
    return out


# ----------------------------------------------------------------- ranges
def first_correct_distance(fo: pd.DataFrame) -> float:
    """Manuscript D(s): distance of the farthest correct frame; 0 if none."""
    c = fo[fo.tp == 1]
    return float(c.sort_values("route_s_m").distance_m.iloc[0]) if len(c) else 0.0


def _window_fractions(route_s: np.ndarray, correct: np.ndarray, window_m: float) -> np.ndarray:
    """For frame i, the fraction of correct frames with route_s in
    [s_i, s_i + window_m), i.e. the next `window_m` metres of approach.
    NaN where the window would run past the last evaluable frame."""
    order = np.argsort(route_s)
    s, c = route_s[order], correct[order].astype(float)
    step = float(np.median(np.diff(s))) if len(s) > 1 else 0.5
    frac = np.full(len(s), np.nan)
    for i in range(len(s)):
        if s[i] + window_m > s[-1] + step + 1e-9:
            break
        m = (s >= s[i] - 1e-9) & (s < s[i] + window_m - 1e-9)
        frac[i] = c[m].mean()
    res = np.empty_like(frac)
    res[order] = frac
    return res


def sustained_ranges(fo: pd.DataFrame, window_m: float, min_fraction: float) -> dict:
    """Two sustained-range definitions over spatial windows of `window_m` metres.

    first_window: distance at the start of the farthest window whose correct
        fraction >= min_fraction (can still be an isolated good patch).
    continuous:   farthest distance from which EVERY subsequent full window, up
        to the nearest evaluable frame, has correct fraction >= min_fraction.
        This requires the detection to hold all the way in, matching the
        "continuous supported interval" principle of the plan.
    Both are 0 when no qualifying window exists.
    """
    f = fo.sort_values("route_s_m")
    s, d, c = f.route_s_m.to_numpy(float), f.distance_m.to_numpy(float), f.tp.to_numpy(int)
    frac = _window_fractions(s, c, window_m)
    ok = frac >= min_fraction - 1e-12
    valid = ~np.isnan(frac)
    first_window = float(d[np.argmax(ok)]) if ok.any() else 0.0
    continuous = 0.0
    idx = np.where(valid)[0]
    if len(idx) and ok[idx[-1]]:
        start = idx[-1]
        for i in idx[::-1]:
            if not ok[i]:
                break
            start = i
        continuous = float(d[start])
    return {"first_window": first_window, "continuous": continuous}


# ----------------------------------------------------------------- per recording
def recording_summary(fo: pd.DataFrame, sustained_cfgs: list[dict]) -> pd.DataFrame:
    rows = []
    for (det, rec), f in fo.groupby(["detector", "recording"], sort=False):
        n = len(f)
        tp, fp, fpl = int(f.tp.sum()), int(f.fp.sum()), int(f.fp_lenient.sum())
        row = {"detector": det, "recording": rec,
               "severity": int(f.severity.iloc[0]), "trial": int(f.trial.iloc[0]),
               "n_frames": n, "tp": tp, "fp": fp, "fp_lenient": fpl,
               "recall": tp / n if n else np.nan,
               "precision": tp / (tp + fp) if tp + fp else np.nan,
               "fp_per_frame": fp / n if n else np.nan,
               "D_first_m": first_correct_distance(f)}
        for cfg in sustained_cfgs:
            r = sustained_ranges(f, cfg["window_m"], cfg["min_fraction"])
            tag = f"w{cfg['window_m']:g}_q{cfg['min_fraction']:g}"
            row[f"D_sus_first_{tag}_m"] = r["first_window"]
            row[f"D_sus_cont_{tag}_m"] = r["continuous"]
        rows.append(row)
    return pd.DataFrame(rows)


def distance_coverage(fo: pd.DataFrame, edges: list[float]) -> pd.DataFrame:
    """Per recording and distance bin [lo, hi): frames, correct coverage,
    accepted FP boxes per frame."""
    f = fo.copy()
    f["bin_lo"] = pd.cut(f.distance_m, bins=edges, right=False,
                         labels=edges[:-1]).astype(float)
    f = f.dropna(subset=["bin_lo"])
    g = f.groupby(["detector", "recording", "severity", "trial", "bin_lo"], observed=True)
    return g.agg(n_frames=("tp", "size"), coverage=("tp", "mean"),
                 fp_per_frame=("fp", "mean")).reset_index()


# ----------------------------------------------------------------- persistence
def persistence_keep(accepted: pd.DataFrame, frames: pd.DataFrame, window_m: float,
                     min_hits: int, centre_gate: float, size_ratio: float) -> np.ndarray:
    """Ground-truth-free, causal persistence filter. Returns keep mask aligned
    with `accepted` rows.

    A box b at route position s_b is kept if at least `min_hits` DISTINCT earlier
    frames with route position in (s_b - window_m, s_b) contain an accepted box c
    (unfiltered) such that
        |centre_b - centre_c| <= centre_gate * max(w_b, h_b, w_c, h_c)  and
        1/size_ratio <= sqrt(area_b / area_c) <= size_ratio.
    Uses only box geometry, confidence-thresholded outputs and route position,
    all of which would be available at runtime. Frames at the start of the
    evaluable approach have less history, so early boxes are more likely to be
    removed; this is reported, not hidden.
    """
    keep = np.zeros(len(accepted), dtype=bool)
    if not len(accepted):
        return keep
    smap = frames.set_index(["detector", "recording", "sample_id"]).route_s_m
    a = accepted.reset_index(drop=True).copy()
    a["s"] = smap.loc[list(zip(a.detector, a.recording, a.sample_id))].to_numpy(float)
    a["cx"], a["cy"] = (a.x1 + a.x2) / 2, (a.y1 + a.y2) / 2
    a["w"], a["h"] = (a.x2 - a.x1).clip(lower=1e-6), (a.y2 - a.y1).clip(lower=1e-6)
    for _, g in a.groupby(["detector", "recording"], sort=False):
        s = g.s.to_numpy(); cx = g.cx.to_numpy(); cy = g.cy.to_numpy()
        w = g.w.to_numpy(); h = g.h.to_numpy(); sid = g.sample_id.to_numpy()
        size = np.maximum(w, h); area = w * h
        for k, i in enumerate(g.index):
            prior = (s < s[k] - 1e-9) & (s > s[k] - window_m + 1e-9)
            if not prior.any():
                continue
            gate = centre_gate * np.maximum(size[k], size[prior])
            dist = np.hypot(cx[prior] - cx[k], cy[prior] - cy[k])
            ratio = np.sqrt(area[k] / area[prior])
            ok = (dist <= gate) & (ratio >= 1 / size_ratio) & (ratio <= size_ratio)
            keep[i] = len(np.unique(sid[prior][ok])) >= min_hits
    return keep
