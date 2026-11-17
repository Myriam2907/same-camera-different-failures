#!/usr/bin/env python3
"""CSV-only lane methodology correction (lane_eval v1).

  --stage eligibility : rebuild the eligibility mask from route/map metadata, validate the
                        numpy geometry against every saved CARLA-derived value, compare with
                        the original masks, and FREEZE (eligibility_frozen.json). No predictions read.
  --stage metrics     : verify the frozen mask (recomputed identically, code unchanged), then
                        compute availability / conditional error / sensitivity / gate audit /
                        manuscript reference. Reads saved predictions only.
Outputs: results_continuation/lane_eval/<run>/ (never inside results/; never overwritten).

Usage (repo root):
  python -m continuation.lane_eval.run_lane_v1 --stage eligibility --run v1
  python -m continuation.lane_eval.run_lane_v1 --stage metrics --run v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import eligibility as EL
from . import methods as MT
from . import metrics as M

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CODE = ["config.py", "geometry.py", "eligibility.py"]
TOL = {"px": 1e-2, "m": 1e-4}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def df_sha(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.round(6).to_csv(index=False).encode()).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def stage_eligibility(out: Path) -> None:
    d = out / "eligibility"
    if d.exists():
        raise SystemExit(f"{d} exists; frozen eligibility is never overwritten")
    d.mkdir(parents=True)
    el, samples = EL.build(REPO)
    val = EL.validate(REPO, el, samples)
    cmp_ = EL.compare_original(REPO, el)
    el.to_csv(d / "eligibility_frames.csv", index=False)
    samples.to_csv(d / "map_samples_used.csv", index=False)
    val.to_csv(d / "geometry_validation.csv", index=False)
    cmp_.to_csv(d / "comparison_with_original_masks.csv", index=False)
    bad = []
    for _, r in val.iterrows():
        lim = 0 if "disagreements" in r.check else (TOL["m"] if ("range_m" in r.check or "m_per_px" in r.check
                                                              or "route_s" in r.check) else TOL["px"])
        if not (r.max_abs_diff <= lim):
            bad.append(f"{r.check} {r.set}: {r.max_abs_diff}")
    if bad:
        raise SystemExit("geometry validation FAILED:\n" + "\n".join(bad))
    blockers = el[el.reason == "MARKING_UNDETERMINED"].groupby(["pose_set", "row_y"]).agg(
        n=("sample_id", "size"), sample_ids=("sample_id", lambda x: sorted(x)),
        target_roads=("target_road", lambda x: sorted(set(int(v) for v in x))),
        target_s_min=("target_s_m", "min"), target_s_max=("target_s_m", "max")).reset_index()
    blockers.to_csv(d / "blockers_marking_undetermined.csv", index=False)
    frozen = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "git_commit": git_commit(),
              "rule": "E1 ego non-junction; E2 row crossing inside image; E3 target segment non-junction "
                      "(route CSV); E4 markings present from saved CARLA map samples (bracketed, else UNDETERMINED)",
              "code_sha256": {f: sha(HERE / f) for f in CODE},
              "eligibility_sha256": df_sha(el), "config": C.as_dict(),
              "counts": el.groupby(["pose_set", "row_y"]).eligible.sum().astype(int)
                          .rename("n").reset_index().to_dict("records")}
    (out / "eligibility_frozen.json").write_text(json.dumps(frozen, indent=1, default=str))
    pd.set_option("display.width", 220, "display.max_colwidth", 70)
    print(val.groupby("check").max_abs_diff.max().to_string())
    print(cmp_[["trial", "row_y", "n_orig", "n_new", "only_orig", "only_new"]].to_string(index=False))
    print(f"frozen -> {out / 'eligibility_frozen.json'}")


def original_mask(el: pd.DataFrame) -> pd.Series:
    """Original detector-era masks, for sensitivity only."""
    keep = set()
    for t in C.TRIALS:
        m = pd.read_csv(REPO / f"results/final/lane/trial_{t}_y504_geometry_mask.csv")
        keep |= {(f"trial_{t}", int(s), 504) for s in m[m.eligible == 1].sample_id}
        rg = pd.read_csv(REPO / f"results/final/lane/range_geometry/trial_{t}_range_geometry.csv")
        keep |= {(f"trial_{t}", int(s), int(y)) for s, y in rg[(rg.eligible == 1) & (rg.row_y != 504)][["sample_id", "row_y"]].values}
    vr = pd.read_csv(REPO / "results/lane_valid_region/ufld_clear_per_frame.csv")
    keep |= {("pilot", int(s), 504) for s in vr.sample_id}
    return pd.Series([(p, int(s), int(y)) in keep for p, s, y in el[["pose_set", "sample_id", "row_y"]].values],
                     index=el.index).astype(int)


def gate_table(fm_by_mask: dict) -> pd.DataFrame:
    G = C.GATE
    rows = []
    for mask, fm in fm_by_mask.items():
        x = fm[(fm.dataset == "pilot") & (fm.severity == 0)]
        for m, g in x.groupby("method"):
            a = M.aggregate(g)
            r = {"frame_set": mask, "method": m, **a.to_dict()}
            if m != "trivial640":
                w = a.gt_width_px_mean
                r["C1_availability"] = a.availability >= G["availability_min"]
                r["C2_beats_trivial_same_frames"] = bool(a.cond_mae_px < a.trivial_mae_px_on_available)
                r["G1_abs_bias"] = abs(a.cond_bias_px) <= G["abs_bias_max_frac_width"] * w
                r["G2_boundary_corr"] = (a.corr_left > G["boundary_corr_min"]) and (a.corr_right > G["boundary_corr_min"])
                r["G3_straddle"] = a.straddle_rate >= G["straddle_min"]
                r["G4_width_mae"] = a.width_mae_px <= G["width_mae_max_frac"] * w
                r["G5_width_stable"] = a.pred_width_cv <= G["width_cv_max"]
                r["detection_pass"] = r["C1_availability"]
                r["accuracy_pass"] = r["C2_beats_trivial_same_frames"]
                r["geometry_pass"] = all(r[k] for k in ("G1_abs_bias", "G2_boundary_corr", "G3_straddle",
                                                        "G4_width_mae", "G5_width_stable"))
                r["gate_pass"] = r["detection_pass"] and r["accuracy_pass"] and r["geometry_pass"]
                r["legacy_ratio_to_trivial"] = a.legacy_fail_aware_mae_px / a.trivial_mae_px_all
            rows.append(r)
    return pd.DataFrame(rows)


def poly_check(fm_ego: pd.DataFrame, fm_rec: pd.DataFrame) -> pd.DataFrame:
    """Search every saved number for a ratio of 13.89 to any trivial baseline."""
    target, tol = 13.89, 0.005
    bases = {"trivial_pilot_109": fm_ego[(fm_ego.dataset == "pilot") & (fm_ego.method == "trivial640") & (fm_ego.severity == 0)].trivial_abs_px.mean(),
             "trivial_pilot_88": fm_rec[(fm_rec.dataset == "pilot") & (fm_rec.method == "trivial640") & (fm_rec.severity == 0)].trivial_abs_px.mean()}
    for t in C.TRIALS:
        g = fm_ego[(fm_ego.dataset == "final") & (fm_ego.method == "trivial640") & (fm_ego.severity == 0) & (fm_ego.trial == t) & (fm_ego.row_y == 504)]
        bases[f"trivial_trial{t}_109"] = g.trivial_abs_px.mean()
    vals = []
    for p in sorted(REPO.glob("results/**/*.csv")):
        if "results_continuation" in str(p) or p.stat().st_size > 2_000_000:
            continue
        try:
            d = pd.read_csv(p)
        except Exception:
            continue
        if not any(k in p.as_posix() for k in ("lane", "poly", "constant640")):
            continue
        for c in d.select_dtypes("number").columns:
            for v in d[c].dropna().unique()[:400]:
                vals.append((p.relative_to(REPO).as_posix(), c, float(v)))
    poly = fm_ego[(fm_ego.method == "poly_saved")]
    polyr = fm_rec[(fm_rec.method == "poly_saved")]
    vals += [("derived", "poly legacy fail-aware MAE, 109 frames", poly.legacy_fail_aware_px.mean()),
             ("derived", "poly legacy fail-aware MAE, 88 reconstructed-eligible frames", polyr.legacy_fail_aware_px.mean()),
             ("derived", "poly conditional MAE, 109", poly.abs_e_px.mean()),
             ("derived", "poly fallback MAE, 109", poly.fallback_px.mean())]
    hits = []
    for src, col, v in vals:
        for bn, b in bases.items():
            if b and abs(v / b - target) < tol:
                hits.append({"source": src, "column": col, "value": v, "baseline": bn, "baseline_value": b, "ratio": v / b})
    rows = [{"item": "required penalised MAE for 13.89x (pilot 109-frame baseline)", "value": target * bases["trivial_pilot_109"]},
            {"item": "saved poly penalised MAE (results/lane_poly/summary.csv)", "value": poly.legacy_fail_aware_px.mean()},
            {"item": "saved poly ratio to 40.92", "value": poly.legacy_fail_aware_px.mean() / bases["trivial_pilot_109"]},
            {"item": "candidate numbers searched", "value": len(vals)},
            {"item": "matches |ratio - 13.89| < 0.005", "value": len(hits)}]
    return pd.DataFrame(rows), pd.DataFrame(hits)


def stage_metrics(out: Path) -> None:
    fz = json.loads((out / "eligibility_frozen.json").read_text())
    for f, h in fz["code_sha256"].items():
        if sha(HERE / f) != h:
            raise SystemExit(f"{f} changed after freezing")
    el, _ = EL.build(REPO)
    if df_sha(el) != fz["eligibility_sha256"]:
        raise SystemExit("eligibility differs from the frozen mask")
    d = out / "metrics"
    if d.exists():
        raise SystemExit(f"{d} exists; never overwritten")
    d.mkdir()
    el["eligible_orig"] = original_mask(el)
    pred = MT.load_all(REPO)
    masks = {"reconstructed": "eligible", "original": "eligible_orig", "ego_only": "eligible_ego_only"}
    fm = {k: M.frame_metrics(MT.attach(pred, el, v)) for k, v in masks.items()}
    prim = fm["reconstructed"]
    prim.to_csv(d / "per_frame_primary.csv", index=False)

    pt = {k: M.legacy_r(M.per_trial(v)) for k, v in fm.items()}
    pt["reconstructed"].to_csv(d / "per_trial_primary.csv", index=False)
    summ = M.over_trials(pt["reconstructed"])
    summ.to_csv(d / "summary_primary.csv", index=False)

    # --- paired near vs 25 m on common frames (final UFLD)
    u = prim[(prim.dataset == "final") & (prim.method == "ufld")]
    common = (u[u.row_y == 504][["trial", "sample_id"]].drop_duplicates()
              .merge(u[u.row_y == 410][["trial", "sample_id"]].drop_duplicates()))
    uc = u.merge(common, on=["trial", "sample_id"])
    w = uc[uc.row_y.isin([504, 410])].pivot(index=["severity", "trial", "sample_id"], columns="row_y",
                                            values=["available", "abs_e_m", "abs_e_px"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.reset_index()
    pr = w.groupby(["severity", "trial"]).apply(lambda g: pd.Series({
        "n_common": len(g),
        "avail_504": g.available_504.mean(), "avail_410": g.available_410.mean(),
        "both": int(((g.available_504 == 1) & (g.available_410 == 1)).sum()),
        "only_504": int(((g.available_504 == 1) & (g.available_410 == 0)).sum()),
        "only_410": int(((g.available_504 == 0) & (g.available_410 == 1)).sum()),
        "neither": int(((g.available_504 == 0) & (g.available_410 == 0)).sum()),
        "cond_mae_m_504_both": g[(g.available_504 == 1) & (g.available_410 == 1)].abs_e_m_504.mean(),
        "cond_mae_m_410_both": g[(g.available_504 == 1) & (g.available_410 == 1)].abs_e_m_410.mean(),
        "cond_mae_px_504_both": g[(g.available_504 == 1) & (g.available_410 == 1)].abs_e_px_504.mean(),
        "cond_mae_px_410_both": g[(g.available_504 == 1) & (g.available_410 == 1)].abs_e_px_410.mean(),
    })).reset_index()
    pr.to_csv(d / "paired_near_vs_25m_per_trial.csv", index=False)
    prs = pr.drop(columns="trial").groupby("severity").agg(["mean", "min", "max"])
    prs.columns = [f"{a}_{b}" for a, b in prs.columns]
    prs.reset_index().to_csv(d / "paired_near_vs_25m_summary.csv", index=False)

    # --- frame-selection sensitivity: y=504 on all eligible vs on the 410-common frames
    near_common = M.over_trials(M.per_trial(uc[uc.row_y == 504])).assign(frame_set="504_on_common_with_410")
    near_all = summ[(summ.dataset == "final") & (summ.method == "ufld") & (summ.row_y == 504)].assign(frame_set="504_all_eligible")
    fs = pd.concat([near_all, near_common], ignore_index=True)
    fs["n_eligible_per_trial_min"] = fs.n_eligible_min
    fs["formal_min_n_ok"] = fs.n_eligible_min >= C.MIN_ELIGIBLE_PER_TRIAL
    expl = summ[(summ.dataset == "final") & (summ.method == "ufld")][["row_y", "severity", "n_eligible_min", "availability_mean", "cond_mae_m_mean"]]
    expl = expl.assign(formal_min_n_ok=expl.n_eligible_min >= C.MIN_ELIGIBLE_PER_TRIAL)
    fs.to_csv(d / "sensitivity_frame_selection_near.csv", index=False)
    expl.to_csv(d / "sensitivity_min_n_by_row.csv", index=False)

    # --- masking sensitivity
    ms = []
    for k in masks:
        s = M.over_trials(pt[k]).assign(mask=k)
        ms.append(s)
    ms = pd.concat(ms, ignore_index=True)
    keep = ["mask", "dataset", "method", "row_y", "severity", "n_eligible_mean", "availability_mean",
            "availability_native_mean", "cond_mae_px_mean", "cond_mae_m_mean", "legacy_fail_aware_mae_px_mean",
            "R_lane_legacy_mean", "fallback_mae_px_mean"]
    ms[keep].to_csv(d / "sensitivity_masking.csv", index=False)

    # --- failure-treatment sensitivity (primary mask)
    ft = summ[["dataset", "method", "row_y", "severity", "availability_mean", "availability_native_mean",
               "cond_mae_px_mean", "cond_mae_m_mean", "cond_p90_m_mean", "legacy_fail_aware_mae_px_mean",
               "R_lane_legacy_mean", "R_avail_mean", "cond_err_ratio_mean", "fallback_mae_px_mean", "fallback_mae_m_mean",
               *[f"corridor_correct_tau{t:g}_mean" for t in C.TAU_GRID]]]
    ft.to_csv(d / "sensitivity_failure_treatment.csv", index=False)

    # --- clear-weather gate audit (pilot, consistent criteria, two frame sets)
    gate = gate_table({"reconstructed_88": fm["reconstructed"], "unmasked_109": fm["ego_only"]})
    gate.to_csv(d / "gate_audit.csv", index=False)

    # --- polynomial 13.89x
    pc, hits = poly_check(fm["ego_only"], fm["reconstructed"])
    pc.to_csv(d / "poly_13p89_check.csv", index=False)
    hits.to_csv(d / "poly_13p89_matches.csv", index=False)

    # --- manuscript reference (original definitions recomputed from saved CSVs; v1 values)
    orig = M.over_trials(pt["original"])
    o = lambda ds, m, y, s, c: float(orig[(orig.dataset == ds) & (orig.method == m) & (orig.row_y == y) & (orig.severity == s)][c].iloc[0])
    p = lambda ds, m, y, s, c: float(summ[(summ.dataset == ds) & (summ.method == m) & (summ.row_y == y) & (summ.severity == s)][c].iloc[0])
    ego = M.over_trials(pt["ego_only"])
    e = lambda ds, m, y, s, c: float(ego[(ego.dataset == ds) & (ego.method == m) & (ego.row_y == y) & (ego.severity == s)][c].iloc[0])
    hough109 = fm["ego_only"][(fm["ego_only"].method == "hough") & (fm["ego_only"].severity == 0) & (fm["ego_only"].native_success == 1)]
    ref = []
    for s, v in zip(C.SEVERITIES, [1.00, 1.00, 1.00, 1.00, 0.99, 0.97, 0.95]):
        ref.append({"item": f"Table 2 R_lane 8.9 m, Fog{s}", "manuscript": v,
                    "recomputed_original_definition": o("final", "ufld", 504, s, "R_lane_legacy_mean"),
                    "v1_primary": None, "v1_note": "R_lane retired; see availability + conditional error"})
    ref += [
        {"item": "near MAE clear (px)", "manuscript": 4.63, "recomputed_original_definition": o("final", "ufld", 504, 0, "legacy_fail_aware_mae_px_mean"), "v1_primary": p("final", "ufld", 504, 0, "cond_mae_px_mean")},
        {"item": "near MAE Fog90 (px)", "manuscript": 4.90, "recomputed_original_definition": o("final", "ufld", 504, 90, "legacy_fail_aware_mae_px_mean"), "v1_primary": p("final", "ufld", 504, 90, "cond_mae_px_mean")},
        {"item": "near availability, all severities (%)", "manuscript": 100.0, "recomputed_original_definition": 100 * orig[(orig.method == "ufld") & (orig.row_y == 504) & (orig.dataset == "final")].availability_native_mean.min(), "v1_primary": 100 * summ[(summ.method == "ufld") & (summ.row_y == 504) & (summ.dataset == "final")].availability_mean.min()},
        {"item": "near range (m)", "manuscript": 8.913, "recomputed_original_definition": o("final", "ufld", 504, 0, "camera_range_m_mean_mean") if "camera_range_m_mean_mean" in orig else o("final", "ufld", 504, 0, "camera_range_m_mean_mean"), "v1_primary": p("final", "ufld", 504, 0, "camera_range_m_mean_mean")},
        {"item": "25 m row range (m)", "manuscript": 25.085, "recomputed_original_definition": o("final", "ufld", 410, 0, "camera_range_m_mean_mean"), "v1_primary": p("final", "ufld", 410, 0, "camera_range_m_mean_mean"), "v1_note": "25.085 = 3-frame (samples 103-105) mean"},
        {"item": "25 m availability Fog30 (%)", "manuscript": 85.5, "recomputed_original_definition": 100 * o("final", "ufld", 410, 30, "availability_native_mean"), "v1_primary": 100 * p("final", "ufld", 410, 30, "availability_mean")},
        {"item": "25 m availability Fog75 (%)", "manuscript": 88.7, "recomputed_original_definition": 100 * o("final", "ufld", 410, 75, "availability_native_mean"), "v1_primary": 100 * p("final", "ufld", 410, 75, "availability_mean")},
        {"item": "25 m availability Fog90 (%)", "manuscript": 56.7, "recomputed_original_definition": 100 * o("final", "ufld", 410, 90, "availability_native_mean"), "v1_primary": 100 * p("final", "ufld", 410, 90, "availability_mean")},
        {"item": "25 m availability drop clear->Fog90 (pp)", "manuscript": 43.3, "recomputed_original_definition": 100 * (o("final", "ufld", 410, 0, "availability_native_mean") - o("final", "ufld", 410, 90, "availability_native_mean")), "v1_primary": 100 * (p("final", "ufld", 410, 0, "availability_mean") - p("final", "ufld", 410, 90, "availability_mean"))},
        {"item": "25 m conditional error clear (cm)", "manuscript": 3.1, "recomputed_original_definition": 100 * o("final", "ufld", 410, 0, "cond_mae_m_mean"), "v1_primary": 100 * p("final", "ufld", 410, 0, "cond_mae_m_mean")},
        {"item": "25 m conditional error Fog90 (cm)", "manuscript": 4.9, "recomputed_original_definition": 100 * o("final", "ufld", 410, 90, "cond_mae_m_mean"), "v1_primary": 100 * p("final", "ufld", 410, 90, "cond_mae_m_mean")},
        {"item": "trivial x=640 MAE (px)", "manuscript": 40.92, "recomputed_original_definition": e("pilot", "trivial640", 504, 0, "trivial_mae_px_all_mean"), "v1_primary": p("pilot", "trivial640", 504, 0, "trivial_mae_px_all_mean"), "v1_note": "original: pilot, 109 unmasked frames; v1: pilot, 88 eligible"},
        {"item": "Hough corridor width (px)", "manuscript": 386.17, "recomputed_original_definition": float((hough109.right_x - hough109.left_x).mean()), "v1_primary": p("pilot", "hough", 504, 0, "pred_width_mean_px_mean")},
        {"item": "GT lane width (px)", "manuscript": 258.62, "recomputed_original_definition": e("pilot", "hough", 504, 0, "gt_width_px_mean_mean"), "v1_primary": p("pilot", "hough", 504, 0, "gt_width_px_mean_mean")},
        {"item": "polynomial (saved) x trivial", "manuscript": 14.82, "recomputed_original_definition": e("pilot", "poly_saved", 504, 0, "legacy_fail_aware_mae_px_mean") / e("pilot", "trivial640", 504, 0, "trivial_mae_px_all_mean"), "v1_primary": None, "v1_note": "v1 reports availability + conditional error instead"},
        {"item": "polynomial (other variant) x trivial", "manuscript": 13.89, "recomputed_original_definition": None, "v1_primary": None, "v1_note": "no saved output; see poly_13p89_check.csv"},
    ]
    pd.DataFrame(ref).to_csv(d / "manuscript_reference.csv", index=False)

    meta = {"finished_utc": datetime.now(timezone.utc).isoformat(), "git_commit": git_commit(),
            "python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__,
            "eligibility_frozen_utc": fz["frozen_utc"], "config": C.as_dict(),
            "inputs": sorted({str(p.relative_to(REPO)) for p in
                              [*REPO.glob("results/final/lane_ufld/*_per_frame.csv"),
                               REPO / "results/final/lane_ufld_range/final_per_frame.csv",
                               *REPO.glob("results/lane_hough/*_per_frame.csv"), *REPO.glob("results/lane_lsd/*_per_frame.csv"),
                               *REPO.glob("results/lane_ufld/*_per_frame.csv"), REPO / "results/lane_poly/clear_per_frame.csv"]})}
    meta["input_sha256"] = {f: sha(REPO / f) for f in meta["inputs"]}
    (d / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"metrics -> {d}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["eligibility", "metrics"])
    ap.add_argument("--run", default="v1")
    a = ap.parse_args()
    out = REPO / "results_continuation" / "lane_eval" / a.run
    if (REPO / "results") in out.resolve().parents:
        raise SystemExit("refusing to write inside results/")
    out.mkdir(parents=True, exist_ok=True)
    (stage_eligibility if a.stage == "eligibility" else stage_metrics)(out)


if __name__ == "__main__":
    main()
