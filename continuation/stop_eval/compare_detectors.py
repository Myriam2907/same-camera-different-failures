#!/usr/bin/env python3
"""Post-hoc YOLO-vs-RF-DETR comparison tables from a finished STOP re-evaluation run.

Reads only results_continuation/stop_reeval/<run>/ (never results/) and writes to
results_continuation/stop_reeval/<run>_analysis/. No thresholds are selected here:
operating points come from thresholds_frozen.json (calibrated on the pilot only).
The matched-FP table is DESCRIPTIVE: it reads the evaluation sweep and must not be
used to choose an operating point.

Usage (from repo root):
    python -m continuation.stop_eval.compare_detectors --run server_v1 --primary-op fpb_0.05
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SEV = [0, 15, 30, 45, 60, 75, 90]
SUS = ["D_sus_cont_w2_q0.8_m", "D_sus_cont_w2_q1_m", "D_sus_cont_w5_q0.8_m", "D_sus_cont_w5_q1_m",
       "D_sus_first_w2_q0.8_m"]
PRIMARY_SUS = "D_sus_cont_w2_q0.8_m"
CAL_TWIN = 3  # clear trial with the same poses/GT as the pilot calibration recording


def fmt(m, lo, hi, d=1):
    return f"{m:.{d}f} [{lo:.{d}f}-{hi:.{d}f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--primary-op", default="fpb_0.05")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    src = REPO / "results_continuation" / "stop_reeval" / a.run
    out = src.parent / f"{a.run}_analysis"
    if out.exists() and any(out.iterdir()) and not a.overwrite:
        raise SystemExit(f"{out} exists; choose another run or pass --overwrite")
    out.mkdir(parents=True, exist_ok=True)

    rec = pd.read_csv(src / "per_recording_metrics.csv")
    ops = pd.read_csv(src / "operating_points.csv")
    P = a.primary_op

    # ---------------------------------------------------------------- 1. primary table
    def at(det, op):
        return rec[(rec.detector == det) & (rec.op_id == op)]
    rows = []
    for det, op in [("yolo", P), ("rfdetr", P), ("yolo", "original"), ("rfdetr", "original"),
                    ("hsv", "original"), ("template", "original")]:
        r = at(det, op)
        for s in SEV:
            x = r[r.severity == s]
            if x.empty:
                continue
            rows.append({"detector": det, "op_id": op, "threshold": x.threshold.iloc[0], "severity": s,
                         "recall": fmt(x.recall.mean(), x.recall.min(), x.recall.max(), 3),
                         "fp_boxes_per_trial": fmt(x.fp.mean(), x.fp.min(), x.fp.max()),
                         "fp_per_frame": round(x.fp_per_frame.mean(), 3),
                         "D_first_m": fmt(x.D_first_m.mean(), x.D_first_m.min(), x.D_first_m.max()),
                         "D_sus_primary_m": fmt(x[PRIMARY_SUS].mean(), x[PRIMARY_SUS].min(), x[PRIMARY_SUS].max())})
    t1 = pd.DataFrame(rows)
    t1.to_csv(out / "table_primary_and_original.csv", index=False)

    # ---------------------------------------------------------------- 2. paired deltas, all ops x sustained defs
    deep_ops = sorted(set(rec[rec.detector == "yolo"].op_id) & set(rec[rec.detector == "rfdetr"].op_id))
    sens = []
    for op in deep_ops:
        y, r = at("yolo", op).set_index(["severity", "trial"]), at("rfdetr", op).set_index(["severity", "trial"])
        for s in SEV:
            yy, rr = y.loc[s], r.loc[s]
            row = {"op_id": op, "thr_yolo": y.threshold.iloc[0], "thr_rfdetr": r.threshold.iloc[0], "severity": s,
                   "recall_diff_mean": (rr.recall - yy.recall).mean(),
                   "recall_rf_better_trials": int((rr.recall > yy.recall).sum()),
                   "fp_yolo_mean": yy.fp.mean(), "fp_rfdetr_mean": rr.fp.mean(),
                   "fp_ratio_rf_over_yolo": rr.fp.mean() / yy.fp.mean() if yy.fp.mean() > 0 else np.inf,
                   "D_first_diff_mean": (rr.D_first_m - yy.D_first_m).mean()}
            for c in SUS:
                d = rr[c] - yy[c]
                row[f"{c}_diff_mean"] = d.mean()
                row[f"{c}_rf_better_trials"] = int((d > 0).sum())
                row[f"{c}_yolo_better_trials"] = int((d < 0).sum())
            sens.append(row)
    sens = pd.DataFrame(sens)
    sens.to_csv(out / "sensitivity_paired_differences.csv", index=False)

    # ---------------------------------------------------------------- 3. matched-FP (descriptive, eval sweep)
    rc = pd.read_csv(src / "range_fp_sweep_per_recording.csv")
    cur = rc.groupby(["detector", "severity", "threshold"]).agg(
        fp=("fp", "mean"), recall=("recall", "mean"), D_sus=(PRIMARY_SUS, "mean"),
        D_first=("D_first_m", "mean")).reset_index()
    mf = []
    for s in SEV:
        for B in (1, 2, 5, 10, 20, 50):
            row = {"severity": s, "fp_boxes_per_trial_max": B}
            for det in ("yolo", "rfdetr"):
                c = cur[(cur.detector == det) & (cur.severity == s) & (cur.fp <= B)]
                if c.empty:
                    row.update({f"{det}_thr": np.nan, f"{det}_recall": np.nan, f"{det}_D_sus": np.nan})
                    continue
                b = c.loc[c.D_sus.idxmax()]
                row.update({f"{det}_thr": b.threshold, f"{det}_recall": round(b.recall, 3),
                            f"{det}_D_sus": round(b.D_sus, 1), f"{det}_fp": round(b.fp, 1)})
            mf.append(row)
    mf = pd.DataFrame(mf)
    mf.to_csv(out / "matched_fp_descriptive_eval_sweep.csv", index=False)

    # ---------------------------------------------------------------- 4. clear without calibration twin
    cl = []
    for op in ("original", P):
        for det in ("yolo", "rfdetr"):
            x = at(det, op)
            x = x[x.severity == 0]
            for lab, xx in (("all5", x), (f"excl_trial{CAL_TWIN}", x[x.trial != CAL_TWIN]),
                            (f"trial{CAL_TWIN}_only", x[x.trial == CAL_TWIN])):
                cl.append({"op_id": op, "detector": det, "subset": lab, "recall": round(xx.recall.mean(), 3),
                           "fp": round(xx.fp.mean(), 1), "D_sus": round(xx[PRIMARY_SUS].mean(), 1)})
    pd.DataFrame(cl).to_csv(out / "clear_with_without_calibration_twin.csv", index=False)

    # ---------------------------------------------------------------- 5. persistence (primary op, primary filter)
    ps = pd.read_csv(src / "persistence_summary.csv")
    ps = ps[(ps.op_id.isin([P, "original"])) & (ps.persist_window_m == 2.0) & (ps.persist_min_hits == 2)]
    keep = ["detector", "op_id", "severity", "fp_before_mean", "fp_after_mean", "tp_before_mean", "tp_after_mean",
            f"{PRIMARY_SUS}_before_mean", f"{PRIMARY_SUS}_after_mean", "tp_frames_removed_mean"]
    ps[[k for k in keep if k in ps.columns]].round(2).to_csv(out / "persistence_primary.csv", index=False)

    # ---------------------------------------------------------------- 6. distance coverage (primary op)
    dc = pd.read_csv(src / "distance_coverage_summary.csv")
    dc = dc[((dc.op_id == P) & dc.detector.isin(["yolo", "rfdetr"])) |
            ((dc.op_id == "original") & dc.detector.isin(["hsv", "template"]))]
    w = dc.pivot_table(index=["severity", "bin_lo"], columns="detector", values="coverage_mean").round(2)
    w.to_csv(out / "distance_coverage_primary_wide.csv")

    # ---------------------------------------------------------------- 7. console summary
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400)
    print("=== operating points (calibrated on pilot only)")
    print(ops[["detector", "op_id", "threshold", "calib_recall", "calib_fp_per_frame", "note"]].to_string(index=False))
    print(f"\n=== primary ({P}) and original, mean [min-max] over 5 trials")
    print(t1.to_string(index=False))
    print(f"\n=== paired RF-DETR minus YOLO, sustained {PRIMARY_SUS} (trials RF better / YOLO better)")
    v = sens.assign(D=lambda d: d[f"{PRIMARY_SUS}_diff_mean"].round(1).astype(str) + " (" +
                    d[f"{PRIMARY_SUS}_rf_better_trials"].astype(str) + "/" +
                    d[f"{PRIMARY_SUS}_yolo_better_trials"].astype(str) + ")")
    print(v.pivot(index="op_id", columns="severity", values="D").to_string())
    print("\n=== paired recall difference RF-DETR minus YOLO")
    print(sens.pivot(index="op_id", columns="severity", values="recall_diff_mean").round(3).to_string())
    print("\n=== FP-box ratio RF-DETR / YOLO (mean per trial)")
    print(sens.pivot(index="op_id", columns="severity", values="fp_ratio_rf_over_yolo").round(2).to_string())
    print("\n=== sustained-definition sensitivity at primary op: RF minus YOLO, mean m")
    sp = sens[sens.op_id == P].set_index("severity")[[f"{c}_diff_mean" for c in SUS]].round(1)
    sp.columns = [c.replace("_diff_mean", "") for c in sp.columns]
    print(sp.T.to_string())
    print("\n=== matched-FP (DESCRIPTIVE, evaluation sweep): best sustained range with mean FP boxes/trial <= B")
    print(mf[["severity", "fp_boxes_per_trial_max", "yolo_thr", "yolo_recall", "yolo_D_sus",
              "rfdetr_thr", "rfdetr_recall", "rfdetr_D_sus"]].to_string(index=False))
    print("\n=== clear: with / without the calibration twin (trial 3)")
    print(pd.DataFrame(cl).to_string(index=False))
    print("\n=== persistence filter (2 m, >=2 hits)")
    print(pd.read_csv(out / "persistence_primary.csv").to_string(index=False))
    print("\n=== distance coverage at primary (deep) / original (classical)")
    print(w.loc[[0, 30, 45, 90]].to_string())
    json.dump({"run": a.run, "primary_op": P, "primary_sustained": PRIMARY_SUS,
               "calibration_twin_trial": CAL_TWIN}, open(out / "analysis_meta.json", "w"), indent=2)
    print(f"\nwritten -> {out}")


if __name__ == "__main__":
    main()
