"""Lane metric definitions. Availability and conditional geometric error are kept apart.

Per eligible frame:
  run        the method produced a row for this frame (0 = never evaluated: NOT a detection failure)
  available  common rule: both boundaries finite, 0 <= x < W, left < right (trivial: always)
  failure    none / left_only / right_only / out_of_image / crossed / not_run
  e_px       signed centre error (pred - GT) in px, only if available; e_m = e_px * m_per_px
  geometric validity (available only): width in WIDTH_BAND x GT width AND left < GT centre < right
Legacy (reference only): failure-aware error with 640 px on native failures, as in the
original scripts; trivial-fallback: unavailable frames scored as the x=640 guess.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def frame_metrics(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    triv = d.method == "trivial640"
    L, R = d.left_x.astype(float), d.right_x.astype(float)
    fin = np.isfinite(L) & np.isfinite(R)
    inimg = fin & (L >= 0) & (L < C.IMAGE_W) & (R >= 0) & (R < C.IMAGE_W)
    d["available"] = np.where(triv, 1, (d.run == 1) & inimg & (L < R)).astype(int)
    d["failure"] = np.select(
        [triv, d.run != 1, ~np.isfinite(L) & ~np.isfinite(R), ~np.isfinite(R), ~np.isfinite(L),
         ~inimg, L >= R],
        ["", "not_run", "none", "left_only", "right_only", "out_of_image", "crossed"], default="")
    centre = np.where(triv, 640.0, (L + R) / 2.0)
    d["pred_centre_x"] = centre
    av = d.available == 1
    d["e_px"] = np.where(av, centre - d.gt_x, np.nan)
    d["abs_e_px"] = d.e_px.abs()
    d["abs_e_m"] = d.abs_e_px * d.m_per_px
    d["pred_width_px"] = np.where(av & ~triv, R - L, np.nan)
    d["width_err_px"] = d.pred_width_px - d.gt_width_px
    d["left_err_px"] = np.where(av & ~triv, L - d.gt_left_x, np.nan)
    d["right_err_px"] = np.where(av & ~triv, R - d.gt_right_x, np.nan)
    d["straddle"] = np.where(av & ~triv, ((L < d.gt_x) & (d.gt_x < R)).astype(float), np.nan)
    lo, hi = C.WIDTH_BAND
    d["width_ok"] = np.where(av & ~triv, ((d.pred_width_px >= lo * d.gt_width_px) &
                                         (d.pred_width_px <= hi * d.gt_width_px)).astype(float), np.nan)
    d["geom_valid"] = np.where(av & ~triv, (d.width_ok == 1) & (d.straddle == 1), np.nan).astype(float)
    for tau in C.TAU_GRID:
        d[f"correct_tau{tau:g}"] = (av & (d.abs_e_m <= tau)).astype(int)
    d["trivial_abs_px"] = (640.0 - d.gt_x).abs()
    nat_ok = (d.native_success == 1) & np.isfinite(d.pred_centre_x)
    d["legacy_fail_aware_px"] = np.where(triv, d.trivial_abs_px,
                                         np.where((d.run == 1) & nat_ok, (d.pred_centre_x - d.gt_x).abs(),
                                                  C.LEGACY_FAILURE_PX))
    d["fallback_px"] = np.where(av, d.abs_e_px, d.trivial_abs_px)
    return d


def _corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 and np.std(a[ok]) > 0 and np.std(b[ok]) > 0 else np.nan


def aggregate(g: pd.DataFrame) -> pd.Series:
    av = g[g.available == 1]
    n = len(g)
    out = {
        "n_eligible": n, "n_run": int(g.run.sum()), "n_available": len(av),
        "availability": len(av) / n if n else np.nan,
        "availability_native": float(((g.native_success == 1) & (g.run == 1)).sum() / n) if n else np.nan,
        **{f"fail_{k}": int((g.failure == k).sum()) for k in
           ("not_run", "none", "left_only", "right_only", "out_of_image", "crossed")},
        "cond_mae_px": av.abs_e_px.mean(), "cond_median_px": av.abs_e_px.median(),
        "cond_p90_px": av.abs_e_px.quantile(0.9) if len(av) else np.nan,
        "cond_bias_px": av.e_px.mean(), "cond_mae_m": av.abs_e_m.mean(),
        "cond_median_m": av.abs_e_m.median(), "cond_p90_m": av.abs_e_m.quantile(0.9) if len(av) else np.nan,
        "gt_width_px_mean": g.gt_width_px.mean(),
        "pred_width_mean_px": av.pred_width_px.mean(),
        "pred_width_cv": av.pred_width_px.std() / av.pred_width_px.mean() if av.pred_width_px.notna().sum() > 1 else np.nan,
        "width_mae_px": av.width_err_px.abs().mean(), "width_bias_px": av.width_err_px.mean(),
        "left_mae_px": av.left_err_px.abs().mean(), "right_mae_px": av.right_err_px.abs().mean(),
        "corr_left": _corr(av.left_x.to_numpy(float), av.gt_left_x.to_numpy(float)),
        "corr_right": _corr(av.right_x.to_numpy(float), av.gt_right_x.to_numpy(float)),
        "straddle_rate": av.straddle.mean(), "geom_valid_rate": av.geom_valid.mean(),
        **{f"corridor_correct_tau{t:g}": g[f"correct_tau{t:g}"].mean() for t in C.TAU_GRID},
        "trivial_mae_px_all": g.trivial_abs_px.mean(), "trivial_mae_px_on_available": av.trivial_abs_px.mean(),
        "legacy_fail_aware_mae_px": g.legacy_fail_aware_px.mean(),
        "fallback_mae_px": g.fallback_px.mean(),
        "fallback_mae_m": (g.fallback_px * g.m_per_px).mean(),
        "camera_range_m_mean": g.camera_range_m.mean(),
    }
    return pd.Series(out)


def per_trial(fm: pd.DataFrame, by=("dataset", "method", "row_y", "severity", "trial")) -> pd.DataFrame:
    return fm.groupby(list(by)).apply(aggregate).reset_index()


def over_trials(pt: pd.DataFrame, by=("dataset", "method", "row_y", "severity")) -> pd.DataFrame:
    num = [c for c in pt.columns if c not in (*by, "trial") and pd.api.types.is_numeric_dtype(pt[c])]
    g = pt.groupby(list(by))[num]
    out = g.mean().add_suffix("_mean").join(g.min().add_suffix("_min")).join(g.max().add_suffix("_max"))
    return out.reset_index()


def legacy_r(pt: pd.DataFrame) -> pd.DataFrame:
    """Original R_lane = min(1, (E0 + eps)/(Es + eps)) on legacy fail-aware MAE, per trial."""
    k = ["dataset", "method", "row_y", "trial"]
    base = pt[pt.severity == 0].set_index(k).legacy_fail_aware_mae_px
    x = pt.join(base.rename("E0"), on=k)
    x["R_lane_legacy"] = np.minimum(1.0, (x.E0 + C.LEGACY_EPS_PX) / (x.legacy_fail_aware_mae_px + C.LEGACY_EPS_PX))
    a0 = pt[pt.severity == 0].set_index(k).availability
    e0 = pt[pt.severity == 0].set_index(k).cond_mae_px
    x = x.join(a0.rename("A0"), on=k).join(e0.rename("Ec0"), on=k)
    x["R_avail"] = x.availability / x.A0
    x["cond_err_ratio"] = x.cond_mae_px / x.Ec0
    return x.drop(columns=["E0", "A0", "Ec0"])
