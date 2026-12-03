#!/usr/bin/env python3
"""Collaborator-review audit A1 (READ-ONLY on frozen evidence; writes only to results_continuation/collaborator_review/data).

Item 1: STOP matching rules, duplicate boxes, IoU 0.1-0.5 boxes, ego-irrelevant signs.
Decomposes accepted boxes into mutually exclusive classes, on (a) the independent encounters (session A, SG2-kept 14,
all 7 fogs, both frozen operating points) and (b) the development route (all eligible frames, fpb_0.05 + original), and
compares three false-positive definitions:
  SPUR    = accepted box with IoU(ego GT) < 0.1           (manuscript "spurious"; analyze_stop_v21a.labels / m0.stop_labels)
  CONV    = accepted - 1[any accepted box with IoU>=0.5]   (calibration definition 'fp' of continuation/stop_eval/calibrate.py)
  LENIENT = accepted boxes with IoU < 0.5                  (calibrate_deep_stop_v2.py false_positive_boxes; 'fp_lenient')
Run: ~/miniconda3/envs/scdf-ufld/bin/python -I a1_stop_fp_definitions.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.home() / "Do_with_collected_data/scdf"
RC = REPO / "results_continuation"
OUT = RC / "collaborator_review/data"
ACQ = RC / "m1v2_1_stop_acq"
OPS = {"yolo": {"original": 0.041, "fpb_0.05": 0.034}, "rfdetr": {"original": 0.043, "fpb_0.05": 0.292}}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def iou(b, g):
    ix = max(0, min(b[2], g[2]) - max(b[0], g[0])); iy = max(0, min(b[3], g[3]) - max(b[1], g[1])); i = ix * iy
    u = (b[2] - b[0]) * (b[3] - b[1]) + (g[2] - g[0]) * (g[3] - g[1]) - i
    return i / u if u > 0 else 0.0


# ----------------------------------------------------------------------------- (a) independent encounters
def independent():
    res = json.loads((ACQ / "analysis/stop_results.json").read_text())
    keep = res["after_SG2"]["encounters"]
    F = pd.read_csv(ACQ / "frozen/acq_frames.csv")
    O = pd.read_csv(ACQ / "frozen/acq_other_signs.csv")
    Og = {k: [(r.x1, r.y1, r.x2, r.y2) for r in g.itertuples()] for k, g in O.groupby(["unit", "pose"])}
    lab = pd.read_csv(ACQ / "analysis/stop_labels_v21a.csv.gz")
    rows, frames = [], []
    for det in ("yolo", "rfdetr"):
        Bx = pd.read_csv(ACQ / f"inference/stop_{det}_pass1.csv")
        Bx = Bx[Bx.session == "A"]
        Bg = {k: g for k, g in Bx.groupby(["unit", "fog", "pose"])}
        for r in F[F.unit.isin(keep)].itertuples():
            g = (r.gt_x1, r.gt_y1, r.gt_x2, r.gt_y2)
            ob = Og.get((r.unit, int(r.pose)), [])
            for fog in (0, 15, 30, 45, 60, 75, 90):
                b = Bg.get((r.unit, fog, int(r.pose)))
                for op, t in OPS[det].items():
                    acc = b[b.confidence >= t] if b is not None else None
                    ious = [iou((x.x1, x.y1, x.x2, x.y2), g) for x in acc.itertuples()] if acc is not None else []
                    oious = [max([iou((x.x1, x.y1, x.x2, x.y2), o) for o in ob] or [0.0]) for x in acc.itertuples()] if acc is not None else []
                    ious = np.array(ious); oious = np.array(oious)
                    n = len(ious); hit = int((ious >= 0.5).sum()); part = int(((ious >= 0.1) & (ious < 0.5)).sum())
                    spur = int((ious < 0.1).sum()); spur_sig = int(((ious < 0.1) & (oious >= 0.1)).sum())
                    part_sig = int(((ious >= 0.1) & (ious < 0.5) & (oious >= 0.1)).sum())
                    frames.append({"detector": det, "op": op, "unit": r.unit, "fog": fog, "pose": int(r.pose), "n_acc": n, "n_hit": hit,
                                   "n_partial_0.1_0.5": part, "n_spur": spur, "n_spur_signage": spur_sig, "n_partial_on_other_sign": part_sig})
    P = pd.DataFrame(frames)
    P["dup_extra_hits"] = (P.n_hit - 1).clip(lower=0)
    P["conv_fp"] = P.n_acc - (P.n_hit > 0).astype(int)
    P["lenient_fp"] = P.n_acc - P.n_hit
    # exact reproduction of the frozen labels
    chk = P.merge(lab[(lab.session == "A")].melt(id_vars=["detector", "unit", "fog", "pose"], value_vars=["n_spur_original", "n_spur_fpb_0.05"], var_name="o", value_name="n_spur_frozen")
                  .assign(op=lambda d: d.o.str.replace("n_spur_", "")).drop(columns="o"), on=["detector", "unit", "fog", "pose", "op"], how="left")
    repro = {"rows": int(len(chk)), "n_spur_mismatch": int((chk.n_spur != chk.n_spur_frozen).sum()), "n_spur_frozen_missing": int(chk.n_spur_frozen.isna().sum())}
    P.to_csv(OUT / "A1_independent_box_decomposition_per_frame.csv.gz", index=False)
    g = P.groupby(["detector", "op"]).agg(frames=("n_acc", "size"), accepted=("n_acc", "sum"), hit_boxes=("n_hit", "sum"),
                                          frames_with_hit=("n_hit", lambda s: int((s > 0).sum())), dup_extra_hits=("dup_extra_hits", "sum"),
                                          frames_with_dup=("n_hit", lambda s: int((s > 1).sum())),
                                          partial_0p1_0p5=("n_partial_0.1_0.5", "sum"), spurious_lt0p1=("n_spur", "sum"),
                                          spurious_on_other_sign=("n_spur_signage", "sum"), partial_on_other_sign=("n_partial_on_other_sign", "sum"),
                                          conv_fp=("conv_fp", "sum"), lenient_fp=("lenient_fp", "sum"),
                                          spur_frames=("n_spur", lambda s: int((s > 0).sum())), conv_fp_frames=("conv_fp", lambda s: int((s > 0).sum()))).reset_index()
    for c in ("accepted", "dup_extra_hits", "partial_0p1_0p5", "spurious_lt0p1", "spurious_on_other_sign", "conv_fp", "lenient_fp"):
        g[c + "_per_frame"] = g[c] / g.frames
    g["spur_frame_rate"] = g.spur_frames / g.frames
    g["spurious_nonsignage"] = g.spurious_lt0p1 - g.spurious_on_other_sign
    g["spurious_nonsignage_per_frame"] = g.spurious_nonsignage / g.frames
    g["conv_fp_excl_real_other_signs"] = g.conv_fp - g.spurious_on_other_sign - g.partial_on_other_sign
    g["conv_fp_excl_real_other_signs_per_frame"] = g.conv_fp_excl_real_other_signs / g.frames
    g.to_csv(OUT / "A1_independent_fp_definitions_summary.csv", index=False)
    return repro, g, keep


# ----------------------------------------------------------------------------- (b) development route
def dev_route():
    sys.path.insert(0, str(REPO))
    from continuation.monitoring import m0 as M0  # frozen, unmodified; read-only functions
    F, B, thr = M0.stop_tables()
    out = []
    for det in ("yolo", "rfdetr"):
        fe = F[(F.detector == det) & (F.eligible == 1)]
        b = B[B.detector == det]
        for op, t in OPS[det].items():
            a = b[b.confidence >= t].copy()
            a["cls"] = np.select([a.iou_re >= 0.5, a.iou_re >= 0.1], ["hit", "partial"], "spur")
            k = ["severity", "trial", "sample_id"]
            cnt = a.groupby(k + ["cls"]).size().unstack(fill_value=0).reset_index()
            x = fe[k].merge(cnt, on=k, how="left").fillna(0)
            for c in ("hit", "partial", "spur"):
                if c not in x:
                    x[c] = 0
            n = len(x); nacc = int(x[["hit", "partial", "spur"]].sum().sum())
            conv = int((x.hit + x.partial + x.spur - (x.hit > 0)).sum())
            out.append({"detector": det, "op": op, "threshold": t, "eligible_frames": n, "accepted": nacc, "hit_boxes": int(x.hit.sum()),
                        "frames_with_hit": int((x.hit > 0).sum()), "dup_extra_hits": int((x.hit - 1).clip(lower=0).sum()),
                        "partial_0.1_0.5": int(x.partial.sum()), "spurious_lt0.1": int(x.spur.sum()), "conv_fp": conv,
                        "lenient_fp": int((x.partial + x.spur).sum()), "spur_frames": int((x.spur > 0).sum()),
                        "conv_fp_per_frame": conv / n, "spurious_per_frame": float(x.spur.sum()) / n})
    D = pd.DataFrame(out)
    D.to_csv(OUT / "A1_dev_route_fp_definitions_summary.csv", index=False)
    # calibration pilot facts
    tf = json.loads((REPO / "results_continuation/stop_reeval/server_v2/thresholds_frozen.json").read_text())
    cal = [{k: o[k] for k in ("detector", "op_id", "threshold", "calib_recall", "calib_fp_per_frame")} for o in tf["operating_points"] if o["op_id"] in ("original", "fpb_0.05")]
    return D, cal, tf


def main():
    repro, g, keep = independent()
    D, cal, tf = dev_route()
    meta = {"A1_label_reproduction_vs_stop_labels_v21a": repro, "kept_encounters": len(keep),
            "calibration_operating_points": cal, "calibration_data": tf["calibration_data"],
            "inputs_sha256": {"stop_results.json": sha(ACQ / "analysis/stop_results.json"), "acq_frames.csv": sha(ACQ / "frozen/acq_frames.csv"),
                              "acq_other_signs.csv": sha(ACQ / "frozen/acq_other_signs.csv"), "stop_labels_v21a.csv.gz": sha(ACQ / "analysis/stop_labels_v21a.csv.gz"),
                              "stop_yolo_pass1.csv": sha(ACQ / "inference/stop_yolo_pass1.csv"), "stop_rfdetr_pass1.csv": sha(ACQ / "inference/stop_rfdetr_pass1.csv"),
                              "thresholds_frozen.json": sha(RC / "stop_reeval/server_v2/thresholds_frozen.json")}}
    (OUT / "A1_meta.json").write_text(json.dumps(meta, indent=1))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    print(json.dumps(repro)); print(g.T.to_string()); print(D.to_string()); print(json.dumps(cal, indent=0))


if __name__ == "__main__":
    main()
