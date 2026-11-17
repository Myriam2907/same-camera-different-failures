#!/usr/bin/env python3
"""Compare manuscript (results/final), server_v1 and server_v2 STOP evaluations.

Read-only on every input; writes only results_continuation/stop_reeval/<out>/.
server_v2 applies a POST-HOC, GT-only eligibility rule (see eligibility.py).

Adds one diagnostic not produced by the runs themselves: v2 frames evaluated at the
v1 frozen thresholds ("v2@v1thr"). It separates the effect of the eligibility rule
from the threshold shift that removing one pilot frame causes in calibration.

Usage (from repo root):
    python -m continuation.stop_eval.compare_versions --v1 server_v1 --v2 server_v2 \
        --v2-sens server_v2_sens_aspect --out server_v2_report
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import data, eligibility as E, metrics

REPO = Path(__file__).resolve().parents[2]
SR = REPO / "results_continuation" / "stop_reeval"
SUS = "D_sus_cont_w2_q0.8_m"
SUS_ALL = ["D_sus_cont_w2_q0.8_m", "D_sus_cont_w2_q1_m", "D_sus_cont_w5_q0.8_m", "D_sus_cont_w5_q1_m"]
DETS = ["yolo", "rfdetr", "hsv", "template"]
COND = {0: "clear", 15: "fog15", 30: "fog30", 45: "fog45", 60: "fog60", 75: "fog75", 90: "fog90"}


def per_rec(run: str) -> pd.DataFrame:
    return pd.read_csv(SR / run / "per_recording_metrics.csv")


def ops(run: str) -> pd.DataFrame:
    return pd.read_csv(SR / run / "operating_points.csv")


def eval_at(frames, boxes, det, thr):
    fr = frames[(frames.detector == det) & (frames.role == "eval")]
    b = boxes[(boxes.detector == det) & (boxes.role == "eval")]
    if det in C.DEEP:
        b = b[b.conf >= thr]
    return metrics.recording_summary(metrics.frame_outcomes(fr, b, C.IOU_THRESHOLD), C.SUSTAINED_GRID)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default="server_v1")
    ap.add_argument("--v2", default="server_v2")
    ap.add_argument("--v2-sens", default="server_v2_sens_aspect")
    ap.add_argument("--out", default="server_v2_report")
    a = ap.parse_args()
    out = SR / a.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists; never overwritten")
    out.mkdir(parents=True)
    pd.set_option("display.width", 260, "display.max_columns", 60, "display.max_rows", 500)

    # ------------------------------------------------------------ thresholds
    th = []
    for lab, run in (("v1", a.v1), ("v2", a.v2), ("v2_sens_aspect", a.v2_sens)):
        o = ops(run)
        o = o[o.detector.isin(C.DEEP)][["detector", "op_id", "threshold", "calib_recall", "calib_fp_per_frame"]]
        th.append(o.assign(version=lab))
    th = pd.concat(th)
    thw = th.pivot_table(index=["detector", "op_id"], columns="version", values="threshold").reset_index()
    thw.to_csv(out / "thresholds_by_version.csv", index=False)

    # ------------------------------------------------------------ v2 frames at v1 thresholds
    frames, boxes = data.load_all(REPO)
    kept, kept_boxes, _ = E.apply(frames, boxes, E.PRIMARY_RULE)
    v1o = ops(a.v1)
    fixed = []
    for _, o in v1o.iterrows():
        if o.detector in C.DEEP and not np.isnan(o.threshold):
            fixed.append(eval_at(kept, kept_boxes, o.detector, o.threshold).assign(op_id=o.op_id, threshold=o.threshold))
    fixed = pd.concat(fixed, ignore_index=True)
    fixed.to_csv(out / "v2frames_at_v1thresholds_per_recording.csv", index=False)

    # ------------------------------------------------------------ long table across versions
    src = {"v1": per_rec(a.v1), "v2": per_rec(a.v2), "v2_sens_aspect": per_rec(a.v2_sens), "v2@v1thr": fixed}
    long = []
    for lab, r in src.items():
        r = r.copy()
        if "op_id" not in r:
            continue
        r = r[r.op_id.isin(["original", "fpb_0.05"])]
        long.append(r.assign(version=lab))
    long = pd.concat(long, ignore_index=True)
    cols = ["recall", "fp", "fp_per_frame", "D_first_m", *SUS_ALL, "n_frames"]
    g = long.groupby(["version", "detector", "op_id", "severity"])[cols]
    summ = g.mean().add_suffix("_mean").join(g.min().add_suffix("_min")).join(g.max().add_suffix("_max")).reset_index()
    summ.to_csv(out / "summary_versions.csv", index=False)

    # manuscript (results/final)
    man = []
    for det in DETS:
        s = pd.read_csv(REPO / C.EVAL_DIRS[det] / "final_summary.csv")
        fp = s["false_positive_boxes_mean"] if det in C.DEEP else s["false_positive_mean"]
        man.append(pd.DataFrame({"detector": det, "severity": s.severity,
                                 "manuscript_coverage": s.correct_detection_rate_mean_pct / 100,
                                 "manuscript_D_first_m": s.first_correct_distance_mean_m,
                                 "manuscript_fp": fp}))
    man = pd.concat(man)
    man.to_csv(out / "manuscript_reference.csv", index=False)

    # ------------------------------------------------------------ per-trial v2 table
    v2 = per_rec(a.v2)
    pt = v2[(v2.op_id.isin(["original", "fpb_0.05"]))][
        ["detector", "op_id", "threshold", "severity", "trial", "n_frames", "tp", "recall", "fp", "fp_lenient",
         "fp_per_frame", "D_first_m", *SUS_ALL]].sort_values(["detector", "op_id", "severity", "trial"])
    pt.to_csv(out / "per_trial_v2.csv", index=False)

    # ------------------------------------------------------------ paired RF-DETR minus YOLO, all versions
    pair = []
    for lab, r in src.items():
        for op_id in sorted(set(r[r.detector == "yolo"].op_id) & set(r[r.detector == "rfdetr"].op_id)):
            y = r[(r.detector == "yolo") & (r.op_id == op_id)].set_index(["severity", "trial"])
            f = r[(r.detector == "rfdetr") & (r.op_id == op_id)].set_index(["severity", "trial"])
            for m in ["recall", "fp", "D_first_m", *SUS_ALL]:
                d = (f[m] - y[m])
                for s, dd in d.groupby(level=0):
                    pair.append({"version": lab, "op_id": op_id, "metric": m, "severity": s,
                                 "diff_mean": dd.mean(), "rf_better": int((dd > 0).sum()),
                                 "yolo_better": int((dd < 0).sum()), "ties": int((dd == 0).sum())})
    pair = pd.DataFrame(pair)
    pair.to_csv(out / "paired_rf_minus_yolo_all_versions.csv", index=False)

    # ============================================================ console report
    print("=== A. frozen thresholds (calibrated on pilot only)")
    print(thw.to_string(index=False))
    o2 = ops(a.v2).set_index(["detector", "op_id"])
    o1 = ops(a.v1).set_index(["detector", "op_id"])
    print("\n   calibration at primary fpb_0.05: v1 n=120 frames, v2 n=119 frames")
    for det in C.DEEP:
        print(f"   {det}: v1 thr {o1.loc[(det,'fpb_0.05'),'threshold']} calib FP/frame {o1.loc[(det,'fpb_0.05'),'calib_fp_per_frame']:.4f}"
              f" | v2 thr {o2.loc[(det,'fpb_0.05'),'threshold']} calib FP/frame {o2.loc[(det,'fpb_0.05'),'calib_fp_per_frame']:.4f}")

    def cell(df, m, d=3):
        return (df[f"{m}_mean"].round(d).astype(str) + " [" + df[f"{m}_min"].round(d).astype(str) + "-"
                + df[f"{m}_max"].round(d).astype(str) + "]")

    for m, d, title in (("recall", 3, "B. coverage (recall)"), ("fp", 1, "C. false-positive boxes per trial (one-to-one)"),
                        ("D_first_m", 1, "D. first-detection range D_first (m)"),
                        (SUS, 1, "E. sustained range 2 m / 80 % (m)")):
        x = summ.assign(v=cell(summ, m, d))
        x = x[x.version.isin(["v1", "v2", "v2@v1thr"])]
        p = x.pivot_table(index=["detector", "op_id", "version"], columns="severity", values="v", aggfunc="first")
        print(f"\n=== {title}: mean [min-max] over 5 trials")
        if m in ("recall", "D_first_m", "fp"):
            mc = {"recall": "manuscript_coverage", "D_first_m": "manuscript_D_first_m", "fp": "manuscript_fp"}[m]
            mm = man.pivot(index="detector", columns="severity", values=mc).round(d).astype(str)
            mm.index = pd.MultiIndex.from_tuples([(i, "manuscript", "results/final") for i in mm.index])
            p = pd.concat([p, mm]).sort_index()
        print(p.to_string())

    print("\n=== F. paired RF-DETR minus YOLO, sustained 2 m/80 % (mean m; trials RF better/YOLO better)")
    q = pair[(pair.metric == SUS)]
    q = q.assign(v=q.diff_mean.round(1).astype(str) + " (" + q.rf_better.astype(str) + "/" + q.yolo_better.astype(str) + ")")
    print(q.pivot_table(index=["version", "op_id"], columns="severity", values="v", aggfunc="first").to_string())

    print("\n=== G. paired RF-DETR minus YOLO, recall (mean; trials RF better/YOLO better)")
    q = pair[(pair.metric == "recall") & pair.op_id.isin(["original", "fpb_0.05"])]
    q = q.assign(v=q.diff_mean.round(3).astype(str) + " (" + q.rf_better.astype(str) + "/" + q.yolo_better.astype(str) + ")")
    print(q.pivot_table(index=["version", "op_id"], columns="severity", values="v", aggfunc="first").to_string())

    print("\n=== H. sign tally of mean RF-minus-YOLO sustained range over 4 sustained definitions x 7 severities")
    t = pair[pair.metric.isin(SUS_ALL)].groupby(["version", "op_id"]).diff_mean.agg(
        rf_longer=lambda s: int((s > 0).sum()), yolo_longer=lambda s: int((s < 0).sum()),
        equal=lambda s: int((s == 0).sum()))
    print(t.to_string())

    print("\n=== I. per-trial v2 (primary fpb_0.05 for deep; fixed outputs for classical): recall / FP boxes / D_sus")
    pp = pt[((pt.detector.isin(C.DEEP)) & (pt.op_id == "fpb_0.05")) | (pt.detector.isin(C.CLASSICAL))]
    pp = pp.assign(v=pp.recall.round(3).astype(str) + " / " + pp.fp.astype(int).astype(str) + " / " + pp[SUS].round(1).astype(str))
    print(pp.pivot_table(index=["detector", "severity"], columns="trial", values="v", aggfunc="first").to_string())
    print("\n=== I'. per-trial v2 at the ORIGINAL manuscript thresholds (deep): recall / FP boxes / D_sus")
    pp = pt[(pt.detector.isin(C.DEEP)) & (pt.op_id == "original")]
    pp = pp.assign(v=pp.recall.round(3).astype(str) + " / " + pp.fp.astype(int).astype(str) + " / " + pp[SUS].round(1).astype(str))
    print(pp.pivot_table(index=["detector", "severity"], columns="trial", values="v", aggfunc="first").to_string())

    print("\n=== J. eligibility-rule sensitivity (v2 primary rule vs aspect rule), sustained 2 m/80 % mean")
    x = summ[summ.version.isin(["v1", "v2", "v2_sens_aspect"]) & summ.detector.isin(DETS)]
    print(x.pivot_table(index=["detector", "op_id", "version"], columns="severity", values=f"{SUS}_mean").round(1).to_string())

    # distance coverage v2 primary
    dc = pd.read_csv(SR / a.v2 / "distance_coverage_summary.csv")
    dc = dc[((dc.op_id == "fpb_0.05") & dc.detector.isin(C.DEEP)) | ((dc.op_id == "original") & dc.detector.isin(C.CLASSICAL))]
    dcw = dc.pivot_table(index=["detector", "bin_lo"], columns="severity", values="coverage_mean").round(2)
    dcw.to_csv(out / "distance_coverage_v2_primary.csv")
    print("\n=== K. v2 distance-binned coverage (deep at fpb_0.05, classical fixed), mean over trials; rows = bin start (m)")
    print(dcw.to_string())

    dco = pd.read_csv(SR / a.v2 / "distance_coverage_summary.csv")
    dco = dco[(dco.op_id == "original") & dco.detector.isin(C.DEEP)]
    print("\n=== K'. v2 distance-binned coverage, deep at ORIGINAL thresholds")
    print(dco.pivot_table(index=["detector", "bin_lo"], columns="severity", values="coverage_mean").round(2).to_string())

    ps = pd.read_csv(SR / a.v2 / "persistence_summary.csv")
    ps = ps[(ps.persist_window_m == 2.0) & (ps.persist_min_hits == 2) &
            (((ps.op_id == "fpb_0.05") & ps.detector.isin(C.DEEP)) | (ps.op_id == "original"))]
    ps = ps[["detector", "op_id", "severity", "fp_before_mean", "fp_after_mean", "tp_frames_removed_mean",
             f"{SUS}_before_mean", f"{SUS}_after_mean"]].round(1)
    ps.to_csv(out / "persistence_v2_primary.csv", index=False)
    print("\n=== L. v2 persistence filter (2 m, >=2 hits)")
    print(ps.to_string(index=False))

    ex = pd.read_csv(SR / a.v2 / "excluded_frames.csv")
    print("\n=== M. excluded frames (primary rule):", len(ex), "| by detector/role:",
          ex.groupby(["detector", "role"]).size().to_dict(),
          "| distance", round(ex.distance_m.min(), 2), "-", round(ex.distance_m.max(), 2), "m",
          "| per eval recording:", ex[ex.role == "eval"].groupby(["detector", "recording"]).size().value_counts().to_dict())
    json.dump({"v1": a.v1, "v2": a.v2, "v2_sens": a.v2_sens, "label": "server_v2 = POST-HOC eligibility correction",
               "evidence": "development scene only; no independent validation"},
              open(out / "report_meta.json", "w"), indent=2)
    print(f"\nwritten -> {out}")


if __name__ == "__main__":
    main()
