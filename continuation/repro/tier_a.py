#!/usr/bin/env python3
"""Tier A reproduction: CSV-only, no images, no models, no CARLA.

Two kinds of check are performed and reported separately:

1. ORIGINAL-CODE checks. Each original analysis script is copied byte-for-byte
   (SHA-256 verified) into a mirror sandbox at the same relative path, together
   with ONLY its input CSVs. The script is run there, and every CSV it writes is
   compared with the corresponding file in the original results/ tree. Because
   the scripts resolve paths from __file__, they read and write only inside the
   sandbox. The original results/ tree is never written.

2. INDEPENDENT re-derivations. Aggregations whose original runner requires
   images or models (HSV / Template per-trial summaries, lane range per-trial
   summaries) are recomputed here from the saved per-frame CSVs with new code
   and compared with the saved per-trial / summary CSVs. A pass shows the saved
   summaries are consistent with the saved per-frame data; it does not re-execute
   the original detector code.

Usage (from repo root):
    python continuation/repro/tier_a.py [--out results_continuation/tier_a]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RTOL = 1e-9
ATOL = 1e-12
SEVERITIES = [0, 15, 30, 45, 60, 75, 90]
TRIALS = [1, 2, 3, 4, 5]


def cond(sev: int) -> str:
    return "clear" if sev == 0 else f"fog{sev}"


def rec_name(sev: int, trial: int) -> str:
    w = "clear_0" if sev == 0 else f"fog_{sev}"
    return f"stop3_{w}_drift_0p75_trial_{trial}"


# --------------------------------------------------------------------------
# Original-code steps, executed in dependency order.
# inputs: glob patterns relative to repo root (copied into the sandbox)
# outputs: CSVs the script writes, compared against the originals
# --------------------------------------------------------------------------
STEPS = [
    {
        "name": "recover_final_yolo",
        "script": "recover_final_yolo.py",
        "inputs": ["results/final/stop_yolo/*_frames.csv"],
        "outputs": ["results/final/stop_yolo/final_per_trial.csv",
                    "results/final/stop_yolo/final_summary.csv"],
    },
    {
        "name": "recover_final_rfdetr",
        "script": "recover_final_rfdetr.py",
        "inputs": ["results/final/stop_rfdetr/*_frames.csv"],
        "outputs": ["results/final/stop_rfdetr/final_per_trial.csv",
                    "results/final/stop_rfdetr/final_summary.csv"],
    },
    {
        "name": "split_lane_range_metrics",
        "script": "analysis/split_lane_range_metrics.py",
        "inputs": ["results/final/lane_ufld_range/final_per_trial.csv"],
        "outputs": ["results/final/lane_ufld_range/posthoc_split_metrics_per_trial.csv",
                    "results/final/lane_ufld_range/posthoc_split_metrics_summary.csv",
                    "results/final/lane_ufld_range/posthoc_formal_split_table.csv"],
    },
    {
        "name": "preregister_stop_25m_match",
        "script": "analysis/preregister_stop_25m_match.py",
        "inputs": ["results/final/stop_hsv/*_per_frame.csv",
                   "results/final/stop_template/*_per_frame.csv",
                   "results/final/stop_yolo/*_frames.csv",
                   "results/final/stop_rfdetr/*_frames.csv",
                   "data/recordings/*/frames.csv"],
        "outputs": ["results/final/stop_matched_25m/preregistered_25m_frames.csv"],
    },
    {
        # consumes the sandbox outputs of the two previous lane/STOP steps
        "name": "analyze_stop_25m_match",
        "script": "analysis/analyze_stop_25m_match.py",
        "inputs": [],
        "outputs": ["results/final/stop_matched_25m/matched_25m_per_frame.csv",
                    "results/final/stop_matched_25m/matched_25m_per_trial.csv",
                    "results/final/stop_matched_25m/matched_25m_summary.csv",
                    "results/final/stop_matched_25m/matched_25m_lane_stop_comparison.csv"],
    },
    {
        "name": "compare_same_frames_25m_intersection",
        "script": "analysis/compare_same_frames_25m_intersection.py",
        "inputs": ["results/final/lane_ufld_range/final_per_frame.csv"],
        "outputs": ["results/final/same_frame_25m/frozen_same_frame_intersection.csv",
                    "results/final/same_frame_25m/intersection_lane_per_trial.csv",
                    "results/final/same_frame_25m/intersection_lane_summary.csv",
                    "results/final/same_frame_25m/intersection_stop_per_trial.csv",
                    "results/final/same_frame_25m/intersection_stop_summary.csv",
                    "results/final/same_frame_25m/intersection_lane_stop_comparison.csv"],
    },
]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def is_lfs_pointer(p: Path) -> bool:
    with p.open("rb") as fh:
        return fh.read(40).startswith(b"version https://git-lfs")


def compare_frames(orig: pd.DataFrame, new: pd.DataFrame) -> dict:
    res = {"shape_orig": list(orig.shape), "shape_new": list(new.shape),
           "columns_equal": list(orig.columns) == list(new.columns),
           "max_abs_diff": 0.0, "max_rel_diff": 0.0, "mismatched_columns": []}
    if orig.shape != new.shape or not res["columns_equal"]:
        res["pass"] = False
        res["mismatched_columns"] = sorted(set(orig.columns) ^ set(new.columns))
        return res
    for c in orig.columns:
        a, b = orig[c], new[c]
        an = pd.to_numeric(a, errors="coerce")
        bn = pd.to_numeric(b, errors="coerce")
        numeric = (an.notna() == a.notna()).all() and (bn.notna() == b.notna()).all()
        if numeric:
            av, bv = an.to_numpy(float), bn.to_numpy(float)
            if not np.array_equal(np.isnan(av), np.isnan(bv)):
                res["mismatched_columns"].append(c)
                continue
            m = ~np.isnan(av)
            if m.any():
                d = np.abs(av[m] - bv[m])
                res["max_abs_diff"] = max(res["max_abs_diff"], float(d.max()))
                rel = d / np.maximum(np.abs(av[m]), 1e-300)
                res["max_rel_diff"] = max(res["max_rel_diff"], float(rel.max()))
                if not np.allclose(av[m], bv[m], rtol=RTOL, atol=ATOL):
                    res["mismatched_columns"].append(c)
        else:
            if not (a.astype(str).fillna("") == b.astype(str).fillna("")).all():
                res["mismatched_columns"].append(c)
    res["pass"] = not res["mismatched_columns"]
    return res


# --------------------------------------------------------------------------
# Part 1: original code in a mirror sandbox
# --------------------------------------------------------------------------
def run_original_steps(sandbox: Path, logs: Path) -> list[dict]:
    rows = []
    for step in STEPS:
        src = REPO / step["script"]
        dst = sandbox / step["script"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if sha256(src) != sha256(dst):
            raise RuntimeError(f"copy of {src} is not byte-identical")
        n_in = 0
        for pat in step["inputs"]:
            matches = sorted(REPO.glob(pat))
            if not matches:
                raise RuntimeError(f"no inputs match {pat}")
            for p in matches:
                if is_lfs_pointer(p):
                    raise RuntimeError(f"input is an LFS pointer: {p}")
                q = sandbox / p.relative_to(REPO)
                q.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, q)
                n_in += 1
        # outputs must not pre-exist in the sandbox (prove they are regenerated)
        for o in step["outputs"]:
            if (sandbox / o).exists() and step["name"] != "analyze_stop_25m_match":
                raise RuntimeError(f"output pre-exists in sandbox: {o}")
        proc = subprocess.run([sys.executable, step["script"]], cwd=sandbox,
                              capture_output=True, text=True,
                              env={**_env(), "PYTHONDONTWRITEBYTECODE": "1"})
        (logs / f"{step['name']}.log").write_text(
            proc.stdout + "\n--- STDERR ---\n" + proc.stderr, encoding="utf-8")
        for o in step["outputs"]:
            row = {"check": "original_code", "step": step["name"],
                   "script_sha256": sha256(src)[:16], "inputs_copied": n_in,
                   "returncode": proc.returncode, "output": o}
            newp = sandbox / o
            if proc.returncode != 0 or not newp.exists():
                row.update(pass_=False, note="script failed or output missing")
            else:
                r = compare_frames(pd.read_csv(REPO / o), pd.read_csv(newp))
                row.update(pass_=r.pop("pass"), **r)
            rows.append(row)
    return rows


def _env() -> dict:
    import os
    return dict(os.environ)


# --------------------------------------------------------------------------
# Part 2: independent re-derivations (new code)
# --------------------------------------------------------------------------
def rederive_classical(det: str) -> pd.DataFrame:
    rows = []
    for sev in SEVERITIES:
        for t in TRIALS:
            f = pd.read_csv(REPO / f"results/final/{det}/{cond(sev)}_trial_{t}_per_frame.csv")
            ev = f[f.gt_available == 1].sort_values("sample_id")
            corr = ev[ev.correct_detection == 1]
            rows.append({"severity": sev, "trial": t,
                         "evaluable_approach_frames": len(ev),
                         "correct_detection_rate": ev.correct_detection.mean(),
                         "false_positive_count": int(ev.false_positive.sum()),
                         "first_correct_detection_distance_m":
                             float(corr.distance_to_sign_m.iloc[0]) if len(corr) else 0.0})
    df = pd.DataFrame(rows)
    d0 = df[df.severity == 0].set_index("trial").first_correct_detection_distance_m
    df["R_sign"] = [min(1.0, max(0.0, d) / d0[t]) for d, t in
                    zip(df.first_correct_detection_distance_m, df.trial)]
    return df


def rederive_lane_range() -> pd.DataFrame:
    pf = pd.read_csv(REPO / "results/final/lane_ufld_range/final_per_frame.csv")
    eps_m = 0.013552  # EPSILON_M in final_ufld_range_trials.py
    g = pf.groupby(["severity", "trial", "row_label"])
    out = g.apply(lambda x: pd.Series({
        "n_eligible": len(x),
        "n_success": int(x.success.sum()),
        "availability_pct": 100.0 * x.success.mean(),
        "conditional_center_mae_px": x.loc[x.success == 1, "conditional_error_px"].mean(),
        "conditional_center_mae_m": x.loc[x.success == 1, "conditional_error_m"].mean(),
        "fail_aware_center_mae_px": x.fail_aware_error_px.mean(),
        "fail_aware_center_mae_m": x.fail_aware_error_m.mean(),
    }), include_groups=False).reset_index()
    e0 = out[out.severity == 0].set_index(["trial", "row_label"]).fail_aware_center_mae_m
    out["R_lane"] = [min(1.0, (e0[(t, r)] + eps_m) / (e + eps_m)) for t, r, e in
                     zip(out.trial, out.row_label, out.fail_aware_center_mae_m)]
    return out


def compare_subset(orig: pd.DataFrame, new: pd.DataFrame, keys: list[str], cols: list[str]) -> dict:
    m = orig.merge(new, on=keys, suffixes=("_orig", "_new"), how="outer", indicator=True)
    if (m["_merge"] != "both").any():
        return {"pass_": False, "note": f"key mismatch rows={int((m['_merge'] != 'both').sum())}"}
    worst, bad = 0.0, []
    for c in cols:
        a = m[f"{c}_orig"].to_numpy(float)
        b = m[f"{c}_new"].to_numpy(float)
        both = ~(np.isnan(a) | np.isnan(b))
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            bad.append(c)
            continue
        if both.any():
            worst = max(worst, float(np.abs(a[both] - b[both]).max()))
            if not np.allclose(a[both], b[both], rtol=RTOL, atol=ATOL):
                bad.append(c)
    return {"pass_": not bad, "mismatched_columns": bad, "max_abs_diff": worst,
            "shape_orig": list(orig.shape), "shape_new": list(new.shape)}


def run_rederivations() -> list[dict]:
    rows = []
    for det in ["stop_hsv", "stop_template"]:
        new = rederive_classical(det)
        orig = pd.read_csv(REPO / f"results/final/{det}/final_per_trial.csv")
        cols = ["evaluable_approach_frames", "correct_detection_rate",
                "false_positive_count", "first_correct_detection_distance_m", "R_sign"]
        r = compare_subset(orig, new, ["severity", "trial"], cols)
        rows.append({"check": "independent", "step": f"{det}_per_trial",
                     "output": f"results/final/{det}/final_per_trial.csv", **r})
        # summary means
        summ = pd.read_csv(REPO / f"results/final/{det}/final_summary.csv")
        agg = new.groupby("severity").agg(
            correct_detection_rate_mean_pct=("correct_detection_rate", lambda s: 100 * s.mean()),
            first_correct_distance_mean_m=("first_correct_detection_distance_m", "mean"),
            false_positive_mean=("false_positive_count", "mean"),
            R_sign_mean=("R_sign", "mean"), R_sign_std=("R_sign", lambda s: s.std(ddof=1))).reset_index()
        r = compare_subset(summ, agg, ["severity"], list(agg.columns[1:]))
        rows.append({"check": "independent", "step": f"{det}_summary",
                     "output": f"results/final/{det}/final_summary.csv", **r})
    lane = rederive_lane_range()
    orig = pd.read_csv(REPO / "results/final/lane_ufld_range/final_per_trial.csv")
    r = compare_subset(orig, lane, ["severity", "trial", "row_label"],
                       ["n_eligible", "n_success", "availability_pct",
                        "conditional_center_mae_px", "conditional_center_mae_m",
                        "fail_aware_center_mae_px", "fail_aware_center_mae_m", "R_lane"])
    rows.append({"check": "independent", "step": "lane_range_per_trial",
                 "output": "results/final/lane_ufld_range/final_per_trial.csv", **r})
    # Table 2 lane row (y=504) also lives in results/final/lane/ufld_final_summary.csv
    p504 = lane[lane.row_label == "primary_504"].groupby("severity").agg(
        availability_mean_pct=("availability_pct", "mean"),
        conditional_center_mae_mean_px=("conditional_center_mae_px", "mean"),
        R_lane_mean=("R_lane", "mean")).reset_index()
    orig504 = pd.read_csv(REPO / "results/final/lane/ufld_final_summary.csv")
    # different runner/epsilon unit; compare loosely (documented tolerance)
    m = orig504.merge(p504, on="severity", suffixes=("_orig", "_new"))
    dmae = float((m.conditional_center_mae_mean_px_orig - m.conditional_center_mae_mean_px_new).abs().max())
    dR = float((m.R_lane_mean_orig - m.R_lane_mean_new).abs().max())
    rows.append({"check": "independent_loose", "step": "lane_y504_vs_ufld_final_summary",
                 "output": "results/final/lane/ufld_final_summary.csv",
                 "pass_": dmae < 1e-3 and dR < 1e-3,
                 "max_abs_diff": max(dmae, dR),
                 "note": "range-runner y=504 vs original y=504 runner; tolerance 1e-3 (px / R)"})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_continuation/tier_a")
    args = ap.parse_args()
    out = (REPO / args.out).resolve()
    if (REPO / "results").resolve() in out.parents or out == (REPO / "results").resolve():
        raise SystemExit("refusing to write inside the original results/ tree")
    sandbox, logs = out / "sandbox", out / "logs"
    if sandbox.exists():
        shutil.rmtree(sandbox)
    sandbox.mkdir(parents=True)
    logs.mkdir(parents=True, exist_ok=True)

    rows = run_original_steps(sandbox, logs) + run_rederivations()
    rep = pd.DataFrame(rows).rename(columns={"pass_": "pass"})
    rep.to_csv(out / "tier_a_comparison.csv", index=False)
    meta = {"python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__,
            "rtol": RTOL, "atol": ATOL, "n_checks": len(rep),
            "n_pass": int(rep["pass"].sum()), "all_pass": bool(rep["pass"].all())}
    (out / "tier_a_meta.json").write_text(json.dumps(meta, indent=2))
    show = [c for c in ["check", "step", "output", "pass", "max_abs_diff", "mismatched_columns", "note"] if c in rep]
    with pd.option_context("display.width", 250, "display.max_colwidth", 70):
        print(rep[show].to_string(index=False))
    print(json.dumps(meta, indent=2))
    sys.exit(0 if meta["all_pass"] else 1)


if __name__ == "__main__":
    main()
