#!/usr/bin/env python3
"""F1/F2 detector check on original vs re-rendered development frames (20 poses).
  ufld  (scdf-ufld env, read-only use): lane slots 1/2 at rows 504 and 410, success flag
  yolo  (scdf-det env): STOP raw boxes as sign/yolo_stop.py (imgsz 1280, conf 0.001, iou 0.7, classes [11], max_det 50)
Writes results_continuation/m1_feasibility/f2/detect_<mode>.csv (refuses to overwrite)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
R = REPO / "results_continuation" / "m1_feasibility"
SETS = {"orig_clear": ("data/recordings/stop3_clear_0_drift_0p75_trial_1/frames", "stop3_clear_0_drift_0p75_trial_1"),
        "orig_fog30": ("data/recordings/stop3_fog_30_drift_0p75_trial_1/frames", "stop3_fog_30_drift_0p75_trial_1"),
        "render_a_clear": ("results_continuation/m1_feasibility/f1_session_a_clear", "stop3_clear_0_drift_0p75_trial_1"),
        "render_b_clear": ("results_continuation/m1_feasibility/f1_session_b_clear", "stop3_clear_0_drift_0p75_trial_1"),
        "render_a_fog30": ("results_continuation/m1_feasibility/f2_session_a_fog30", "stop3_fog_30_drift_0p75_trial_1")}


def iou(b, g):
    ix = max(0.0, min(b[2], g[2]) - max(b[0], g[0])); iy = max(0.0, min(b[3], g[3]) - max(b[1], g[1]))
    u = (b[2] - b[0]) * (b[3] - b[1]) + (g[2] - g[0]) * (g[3] - g[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["ufld", "yolo"]); a = ap.parse_args()
    out = R / "f2" / f"detect_{a.mode}.csv"
    if out.exists():
        raise SystemExit(f"{out} exists")
    sids = json.loads((R / "f1_session_a_clear/render_meta.json").read_text())["sids"]
    rows = []
    if a.mode == "ufld":
        from continuation.lane_eval import run_ufld_l1 as U
        ufld = Path.home() / "Do_with_collected_data/third_party/Ultra-Fast-Lane-Detection-v2"
        net, cfg, s1 = U.s1_model(ufld)
        assert s1["S1_pass"]
        tr = U.make_transform(cfg)
        for name, (d, rec) in SETS.items():
            for s in sids:
                pred, w, h = U.infer(net, cfg, tr, REPO / d / f"{s:04d}.png")
                L = U.decode_lane(pred, 1, cfg.row_anchor, w, h); Rr = U.decode_lane(pred, 2, cfg.row_anchor, w, h)
                for y in (504, 410):
                    lx, rx = U.x_at_y(L, float(y)), U.x_at_y(Rr, float(y))
                    rows.append({"set": name, "sample_id": s, "row_y": y, "left_x": lx, "right_x": rx,
                                 "success": int(lx is not None and rx is not None and lx < rx)})
    else:
        import cv2
        from ultralytics import YOLO
        model = YOLO(str(REPO / "yolo26s.pt"))
        assert model.names[11] == "stop sign"
        for name, (d, rec) in SETS.items():
            fr = pd.read_csv(REPO / f"data/recordings/{rec}/frames.csv").set_index("sample_id")
            for s in sids:
                img = cv2.imread(str(REPO / d / f"{s:04d}.png"), cv2.IMREAD_COLOR)
                p = model.predict(img, imgsz=1280, conf=0.001, iou=0.7, classes=[11], max_det=50, device=0, verbose=False)[0]
                bx = p.boxes.xyxy.cpu().numpy(); cf = p.boxes.conf.cpu().numpy()
                g = fr.loc[s, ["sign_bbox_x1", "sign_bbox_y1", "sign_bbox_x2", "sign_bbox_y2"]].to_numpy(float)
                ious = [iou(b, g) for b in bx] if np.isfinite(g).all() else [0.0] * len(bx)
                hit = [c for c, i in zip(cf, ious) if i >= 0.5]
                rows.append({"set": name, "sample_id": s, "n_boxes": len(cf), "max_conf": float(cf.max()) if len(cf) else 0.0,
                             "max_conf_on_sign": float(max(hit)) if hit else 0.0,
                             "correct_at_0.034": int(any(c >= 0.034 for c in hit)), "correct_at_0.041": int(any(c >= 0.041 for c in hit)),
                             "spurious_at_0.034": int(any(c >= 0.034 and i < 0.1 for c, i in zip(cf, ious)))})
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{a.mode}: {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
