#!/usr/bin/env python3
"""STOP re-evaluation from saved predictions (continuation plan section 3).

Stages (each later stage implies the earlier ones):
  inputs     load + validate saved CSVs, parity check against the manuscript
             numbers at the original thresholds. Writes nothing but a manifest.
  calibrate  select operating points on the PILOT clear recording only and
             write thresholds_frozen.json.
  all        evaluate every frozen operating point on the 35 recordings,
             sweeps, persistence filter, distance coverage, figures.

Usage (from repo root):
  python -m continuation.stop_eval.run_stop_reeval --stage all --run v1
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
from . import data, metrics, plots
from .calibrate import coarse_grid, select_operating_points, sweep_counts, threshold_grid

REPO = Path(__file__).resolve().parents[2]
PRIMARY_SUS = "D_sus_cont_w{window_m:g}_q{min_fraction:g}_m".format(**C.SUSTAINED_PRIMARY)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def accept(boxes: pd.DataFrame, det: str, thr: float) -> pd.DataFrame:
    b = boxes[boxes.detector == det]
    if det in C.CLASSICAL:
        return b
    if thr < C.SCORE_FLOOR[det] - 1e-12:
        raise ValueError(f"{det} threshold {thr} below complete-data floor {C.SCORE_FLOOR[det]}")
    return b[b.conf >= thr]


# ------------------------------------------------------------------ parity gate
def parity_check(frames, boxes) -> pd.DataFrame:
    """Recompute the manuscript per-trial quantities at the original operating
    points with this framework's code and compare with results/final."""
    rows = []
    for det in ("hsv", "template", "yolo", "rfdetr"):
        thr = C.ORIGINAL_THRESHOLDS.get(det, np.nan)
        fr = frames[(frames.detector == det) & (frames.role == "eval")]
        fo = metrics.frame_outcomes(fr, accept(boxes[boxes.role == "eval"], det, thr), C.IOU_THRESHOLD)
        rs = metrics.recording_summary(fo, [])
        orig = pd.read_csv(REPO / C.EVAL_DIRS[det] / "final_per_trial.csv")
        fp_col = "false_positive_boxes" if det in C.DEEP else "false_positive_count"
        m = rs.merge(orig, on=["severity", "trial"])
        if len(m) != 35:
            raise RuntimeError(f"{det}: parity join produced {len(m)} rows")
        checks = {
            "coverage": (m.recall, m.correct_detection_rate),
            "D_first": (m.D_first_m, m.first_correct_detection_distance_m.fillna(0.0)),
            "fp_lenient": (m.fp_lenient, m[fp_col]),
        }
        for name, (a, b) in checks.items():
            d = float(np.abs(a.astype(float) - b.astype(float)).max())
            rows.append({"detector": det, "quantity": name, "max_abs_diff": d, "pass": d < 1e-9})
        rows.append({"detector": det, "quantity": "fp_one_to_one_minus_lenient(total)",
                     "max_abs_diff": float((m.fp - m.fp_lenient).sum()), "pass": True})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ evaluation
def evaluate_op(frames, boxes, det, op) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fr = frames[(frames.detector == det) & (frames.role == "eval")]
    acc = accept(boxes[boxes.role == "eval"], det, op["threshold"])
    fo = metrics.frame_outcomes(fr, acc, C.IOU_THRESHOLD)
    rs = metrics.recording_summary(fo, C.SUSTAINED_GRID)
    cov = metrics.distance_coverage(fo, C.DISTANCE_BIN_EDGES)
    pers = []
    for p in C.PERSISTENCE_GRID:
        keep = metrics.persistence_keep(acc, fr, **p)
        fo_f = metrics.frame_outcomes(fr, acc.reset_index(drop=True)[keep], C.IOU_THRESHOLD)
        rs_f = metrics.recording_summary(fo_f, [C.SUSTAINED_PRIMARY])
        lost = fo.merge(fo_f[["recording", "sample_id", "tp"]], on=["recording", "sample_id"],
                        suffixes=("", "_f"))
        lost = lost.assign(tp_removed=((lost.tp == 1) & (lost.tp_f == 0)).astype(int))
        lost = lost.groupby("recording").tp_removed.sum()
        x = rs[["recording", "severity", "trial", "fp", "tp", "D_first_m", PRIMARY_SUS]].merge(
            rs_f[["recording", "fp", "tp", "D_first_m", PRIMARY_SUS]], on="recording",
            suffixes=("_before", "_after"))
        x["tp_frames_removed"] = x.recording.map(lost).fillna(0).astype(int)
        for k, v in p.items():
            x[f"persist_{k}"] = v
        x["persist_primary"] = p == C.PERSISTENCE_PRIMARY
        pers.append(x)
    tag = {"detector": det, "op_id": op["op_id"], "threshold": op["threshold"]}
    return (rs.assign(**tag), cov.assign(**tag), pd.concat(pers).assign(**tag))


def summarize(df: pd.DataFrame, by: list[str], cols: list[str]) -> pd.DataFrame:
    """Mean and min/max over the 5 trials. Trials are lateral-phase variants of
    one route, so no confidence interval is reported (they are not independent)."""
    g = df.groupby(by, dropna=False)[cols]  # classical rows have threshold = NaN
    out = g.mean().add_suffix("_mean").join(g.min().add_suffix("_min")).join(g.max().add_suffix("_max"))
    return out.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["inputs", "calibrate", "all"], default="inputs")
    ap.add_argument("--run", default="v1")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out = REPO / "results_continuation" / "stop_reeval" / args.run
    if (REPO / "results") in out.resolve().parents:
        raise SystemExit("refusing to write inside results/")
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite or choose a new --run")
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()

    # ---------------- inputs
    frames, boxes = data.load_all(REPO)
    inputs = sorted({*REPO.glob("results/final/stop_*/*_frames.csv"),
                     *REPO.glob("results/final/stop_*/*_raw_boxes.csv"),
                     *REPO.glob("results/final/stop_hsv/*_per_frame.csv"),
                     *REPO.glob("results/final/stop_template/*_per_frame.csv"),
                     *[Path(str(REPO / p) + s) for p in C.CALIBRATION_SOURCES.values()
                       for s in ("_frames.csv", "_raw_boxes.csv")]})
    pd.DataFrame({"path": [str(p.relative_to(REPO)) for p in inputs],
                  "sha256": [sha(p) for p in inputs]}).to_csv(out / "input_manifest.csv", index=False)
    parity = parity_check(frames, boxes)
    parity.to_csv(out / "parity_check.csv", index=False)
    print(parity.to_string(index=False))
    if not parity["pass"].all():
        raise SystemExit("PARITY FAILED: framework does not reproduce manuscript numbers")
    counts = frames.groupby(["detector", "role"]).size().rename("frames").to_frame().join(
        boxes.groupby(["detector", "role"]).size().rename("boxes"))
    print(counts.to_string())
    meta = {"started_utc": started, "stage": args.stage, "git_commit": git_commit(),
            "command": " ".join([Path(sys.executable).name, "-m",
                                 "continuation.stop_eval.run_stop_reeval", *sys.argv[1:]]),
            "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__, "config": C.as_dict()}
    if args.stage == "inputs":
        (out / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
        return

    # ---------------- calibrate (pilot clear only), then freeze
    ops = []
    for det in C.DEEP:
        cf = frames[(frames.detector == det) & (frames.role == "calib")]
        cb = boxes[(boxes.detector == det) & (boxes.role == "calib")]
        assert set(cf.recording) == {"pilot_clear"}
        ops += select_operating_points(det, cf, cb)
    for det in C.CLASSICAL:
        ops.append({"detector": det, "op_id": "original", "family": "original", "target": None,
                    "threshold": np.nan, "note": "fixed pipeline output; not sweepable from saved data",
                    "calib_recall": np.nan, "calib_fp_per_frame": np.nan})
    frozen = {"frozen_utc": datetime.now(timezone.utc).isoformat(),
              "calibration_data": C.CALIBRATION_SOURCES,
              "calibration_inputs_sha256": {
                  p: sha(Path(str(REPO / p) + "_raw_boxes.csv")) for p in C.CALIBRATION_SOURCES.values()},
              "warning": "pilot shares the evaluation route: development data, not independent",
              "operating_points": ops}
    (out / "thresholds_frozen.json").write_text(json.dumps(frozen, indent=2, default=str))
    pd.DataFrame(ops).to_csv(out / "operating_points.csv", index=False)
    print(pd.DataFrame(ops).to_string(index=False))
    if args.stage == "calibrate":
        (out / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
        return

    # ---------------- evaluate frozen operating points on the 35 recordings
    rs_all, cov_all, pers_all = [], [], []
    for op in ops:
        if op["detector"] in C.DEEP and np.isnan(op["threshold"]):
            continue
        rs, cov, pers = evaluate_op(frames, boxes, op["detector"], op)
        rs_all.append(rs), cov_all.append(cov), pers_all.append(pers)
    rs_all, cov_all, pers_all = (pd.concat(x, ignore_index=True) for x in (rs_all, cov_all, pers_all))
    rs_all.to_csv(out / "per_recording_metrics.csv", index=False)
    cov_all.to_csv(out / "distance_coverage_per_recording.csv", index=False)
    pers_all.to_csv(out / "persistence_per_recording.csv", index=False)

    sus_cols = [c for c in rs_all.columns if c.startswith("D_sus_")]
    main_cols = ["recall", "precision", "fp", "fp_lenient", "fp_per_frame", "D_first_m", *sus_cols]
    summ = summarize(rs_all, ["detector", "op_id", "threshold", "severity"], main_cols)
    summ.to_csv(out / "summary_by_operating_point.csv", index=False)
    summarize(cov_all, ["detector", "op_id", "severity", "bin_lo"],
              ["coverage", "fp_per_frame", "n_frames"]).to_csv(out / "distance_coverage_summary.csv", index=False)
    pc = [c for c in pers_all.columns if c.endswith(("_before", "_after"))] + ["tp_frames_removed"]
    summarize(pers_all, ["detector", "op_id", "persist_window_m", "persist_min_hits", "severity"], pc
              ).to_csv(out / "persistence_summary.csv", index=False)

    # comparison table: original vs calibrated (wide by severity)
    keep = ["recall_mean", "fp_mean", "D_first_m_mean", f"{PRIMARY_SUS}_mean"]
    comp = summ.pivot_table(index=["detector", "op_id"], columns="severity", values=keep)
    comp.columns = [f"{m}@{s}" for m, s in comp.columns]
    thr = summ.drop_duplicates(["detector", "op_id"])[["detector", "op_id", "threshold"]]
    comp = thr.merge(comp.reset_index(), on=["detector", "op_id"])
    if len(comp) != summ[["detector", "op_id"]].drop_duplicates().shape[0]:
        raise RuntimeError("operating points lost while pivoting")
    comp.to_csv(out / "operating_point_comparison.csv", index=False)

    # ---------------- descriptive sweeps on evaluation data (no selection)
    pr_rows, rc_rows = [], []
    for det in C.DEEP:
        ef = frames[(frames.detector == det) & (frames.role == "eval")]
        eb = boxes[(boxes.detector == det) & (boxes.role == "eval")]
        s = sweep_counts(ef, eb, threshold_grid(det))
        g = s.groupby(["severity", "threshold"])[["n_frames", "tp", "fp", "fp_lenient"]].sum().reset_index()
        g["recall"] = g.tp / g.n_frames
        g["precision"] = np.where(g.tp + g.fp > 0, g.tp / (g.tp + g.fp).clip(lower=1), np.nan)
        pr_rows.append(g.assign(detector=det))
        for t in coarse_grid(det):
            fo = metrics.frame_outcomes(ef, eb[eb.conf >= t], C.IOU_THRESHOLD)
            r = metrics.recording_summary(fo, [C.SUSTAINED_PRIMARY])
            rc_rows.append(r.assign(detector=det, threshold=t))
    pr = pd.concat(pr_rows, ignore_index=True)
    pr.to_csv(out / "pr_sweep_eval.csv", index=False)
    rc = pd.concat(rc_rows, ignore_index=True)
    rc.to_csv(out / "range_fp_sweep_per_recording.csv", index=False)
    curve = rc.groupby(["detector", "severity", "threshold"]).agg(
        fp_per_trial_mean=("fp", "mean"), D_first_m=("D_first_m", "mean"),
        D_sus_m=(PRIMARY_SUS, "mean"), recall=("recall", "mean")).reset_index()
    cls = rs_all[rs_all.detector.isin(C.CLASSICAL)].groupby(["detector", "severity"]).agg(
        fp_per_trial_mean=("fp", "mean"), D_first_m=("D_first_m", "mean"),
        D_sus_m=(PRIMARY_SUS, "mean")).reset_index()

    # ---------------- figures
    fig_dir = out / "figures"
    pts = rs_all.groupby(["detector", "op_id", "severity"])[["tp", "fp", "n_frames"]].sum().reset_index()
    pts["recall"] = pts.tp / pts.n_frames
    pts["precision"] = pts.tp / (pts.tp + pts.fp).clip(lower=1)
    plots.pr_curves(pr, pts, fig_dir)
    plots.range_vs_fp(curve, cls, fig_dir, "D_first_m", "range_first_vs_fp")
    plots.range_vs_fp(curve, cls, fig_dir, "D_sus_m", "range_sustained_vs_fp")
    covs = summarize(cov_all, ["detector", "op_id", "severity", "bin_lo"], ["coverage"])
    covs = covs.rename(columns={"coverage_mean": "coverage_mean"})
    for op_id in sorted(set(covs.op_id)):
        sel = covs[(covs.op_id == op_id) | (covs.detector.isin(C.CLASSICAL) & (covs.op_id == "original"))]
        plots.distance_coverage(sel, fig_dir, f"deep detectors at '{op_id}', classical at original",
                                f"distance_coverage_{op_id}")

    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
