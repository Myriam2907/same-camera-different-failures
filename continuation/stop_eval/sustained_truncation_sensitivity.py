#!/usr/bin/env python3
"""POST-HOC sensitivity: sustained range when border-truncated GT frames are excluded.

Finding that motivates it (server_v1): the "continuous" sustained range is anchored
on the nearest evaluable frame. In several recordings the nearest frames have a GT
box clipped by the image border (e.g. x = 1277-1279, 2 px wide), which no detector
can hit; one such miss in the last 2 m window (4 frames -> 3/4 = 0.75 < 0.8) sets
the continuous range of the whole recording to 0.

This script re-evaluates the FROZEN operating points (thresholds_frozen.json of the
given run; nothing is re-selected) on evaluable frames whose GT box lies fully
inside the image with a margin. It is a deviation from the frozen protocol and is
reported as a sensitivity analysis, not as the primary result.

Usage (from repo root):
    python -m continuation.stop_eval.sustained_truncation_sensitivity --run server_v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import data, metrics

REPO = Path(__file__).resolve().parents[2]
IMG_W, IMG_H = 1280, 720


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--margin-px", type=float, default=1.0,
                    help="GT box must be at least this far from every image border")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    src = REPO / "results_continuation" / "stop_reeval" / a.run
    out = src.parent / f"{a.run}_truncation_sensitivity"
    if out.exists() and any(out.iterdir()) and not a.overwrite:
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True, exist_ok=True)

    frozen = json.loads((src / "thresholds_frozen.json").read_text())
    ops = [o for o in frozen["operating_points"]
           if o["detector"] in C.CLASSICAL or (o["threshold"] is not None and not np.isnan(o["threshold"]))]
    frames, boxes = data.load_all(REPO)
    m = a.margin_px
    inside = ((frames.gt_x1 >= m) & (frames.gt_y1 >= m) &
              (frames.gt_x2 <= IMG_W - 1 - m) & (frames.gt_y2 <= IMG_H - 1 - m))
    ev = frames[(frames.role == "eval")]
    excl = ev[~inside.loc[ev.index]]
    excl_summary = excl.groupby(["detector", "recording"]).agg(
        n_excluded=("sample_id", "size"), min_dist_excluded=("distance_m", "min"),
        max_dist_excluded=("distance_m", "max")).reset_index()
    excl_summary.to_csv(out / "excluded_frames_per_recording.csv", index=False)
    kept = frames[inside & (frames.role == "eval")]

    rows = []
    for op in ops:
        det = op["detector"]
        fr = kept[kept.detector == det]
        b = boxes[(boxes.detector == det) & (boxes.role == "eval")]
        if det in C.DEEP:
            b = b[b.conf >= op["threshold"]]
        b = b.merge(fr[["recording", "sample_id"]], on=["recording", "sample_id"])
        fo = metrics.frame_outcomes(fr, b, C.IOU_THRESHOLD)
        rs = metrics.recording_summary(fo, C.SUSTAINED_GRID)
        rows.append(rs.assign(op_id=op["op_id"], threshold=op["threshold"]))
    rs = pd.concat(rows, ignore_index=True)
    rs.to_csv(out / "per_recording_metrics_border_excluded.csv", index=False)

    sus = [c for c in rs.columns if c.startswith("D_sus_cont")]
    g = rs.groupby(["detector", "op_id", "severity"])[["recall", "fp", "D_first_m", *sus]]
    summ = g.mean().add_suffix("_mean").join(g.min().add_suffix("_min")).join(g.max().add_suffix("_max")).reset_index()
    summ.to_csv(out / "summary_border_excluded.csv", index=False)

    # paired RF-DETR minus YOLO, every frozen deep op x every sustained definition
    pr = []
    for op_id in sorted(set(rs[rs.detector == "yolo"].op_id)):
        y = rs[(rs.detector == "yolo") & (rs.op_id == op_id)].set_index(["severity", "trial"])
        r = rs[(rs.detector == "rfdetr") & (rs.op_id == op_id)].set_index(["severity", "trial"])
        for c in sus:
            d = (r[c] - y[c]).groupby(level=0)
            for s, dd in d:
                pr.append({"op_id": op_id, "sustained": c, "severity": s, "diff_mean": dd.mean(),
                           "rf_better": int((dd > 0).sum()), "yolo_better": int((dd < 0).sum()),
                           "ties": int((dd == 0).sum())})
    pr = pd.DataFrame(pr)
    pr.to_csv(out / "paired_rf_minus_yolo_border_excluded.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400)
    print("excluded (border-truncated GT) frames per recording, deep detectors:",
          excl_summary[excl_summary.detector == "yolo"].n_excluded.describe()[["min", "mean", "max"]].to_dict(),
          "| distances", round(excl.distance_m.min(), 1), "-", round(excl.distance_m.max(), 1), "m")
    prim = "D_sus_cont_w2_q0.8_m"
    v = summ[summ.op_id.isin(["original", "fpb_0.05"])]
    v = v.assign(D=v[f"{prim}_mean"].round(1).astype(str) + " [" + v[f"{prim}_min"].round(1).astype(str)
                 + "-" + v[f"{prim}_max"].round(1).astype(str) + "]")
    print(f"\n=== {prim}, border-truncated GT frames excluded: mean [min-max] over 5 trials")
    print(v.pivot(index=["detector", "op_id"], columns="severity", values="D").to_string())
    pp = pr[pr.sustained == prim].assign(
        D=lambda d: d.diff_mean.round(1).astype(str) + " (" + d.rf_better.astype(str) + "/" + d.yolo_better.astype(str) + ")")
    print(f"\n=== paired RF-DETR minus YOLO {prim} (trials RF better / YOLO better)")
    print(pp.pivot(index="op_id", columns="severity", values="D").to_string())
    print("\n=== sign consistency over all ops x 4 sustained definitions x 7 severities:")
    print(" cells RF-DETR mean > YOLO:", int((pr.diff_mean > 0).sum()), "| YOLO > RF:", int((pr.diff_mean < 0).sum()),
          "| equal:", int((pr.diff_mean == 0).sum()))
    for op_id in ("original", "fpb_0.05"):
        q = pr[pr.op_id == op_id]
        print(f" {op_id}: RF>YOLO {int((q.diff_mean > 0).sum())}/{len(q)}, YOLO>RF {int((q.diff_mean < 0).sum())}/{len(q)}")
    json.dump({"run": a.run, "margin_px": m, "status": "post-hoc sensitivity; not the frozen primary protocol"},
              open(out / "meta.json", "w"), indent=2)
    print(f"\nwritten -> {out}")


if __name__ == "__main__":
    main()
