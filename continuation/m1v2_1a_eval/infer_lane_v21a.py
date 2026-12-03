"""M1 v2.1a-Lane inference (CPU). Approved 2026-11-21. Frozen protocol M1V2_1_LANE_PROTOCOL.json (models, 2 passes) +
amendment M1V2_1A_LANE_AMENDMENT.json (renders). Identical model wrappers / ego rule / x-at-row read-out as the pilot
(continuation/m1v2/infer_lane.py, via continuation/lane_baselines/diag_lane.predictor); the only difference is the row
source: per-pose GT rows at 9/15/21/25/30/35 m (r1 fix, protocol "labels.rows") from the frozen GT cell table
results_continuation/m1v2_1a_lane_eval/frozen/lane_gt_cells.csv.gz (written by freeze_eval.py, GT only).

Reads renders READ-ONLY from results_continuation/m1v2_1a_lane/renders (all 252 batches, both sessions).
Writes results_continuation/m1v2_1a_lane_eval/inference/lane_<model>_pass<k>.csv (atomic; existing file -> skip).
No correctness, label or gate is computed here.
Usage: python infer_lane_v21a.py {ufld,clrnet,laneatt} <pass>   (env scdf-ufld / scdf-laneatt / scdf-laneatt)"""
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.home() / "Do_with_collected_data/scdf"
sys.path.insert(0, str(REPO / "continuation/lane_baselines"))
import diag_lane as DL  # noqa: E402

RENDERS = REPO / "results_continuation/m1v2_1a_lane/renders"
MANIFEST = REPO / "results_continuation/m1v2_1a_lane/frozen/route_manifest.csv"
OUT = REPO / "results_continuation/m1v2_1a_lane_eval"
FOGS = [0, 15, 30, 45, 60, 75, 90]
REPEAT = [0, 60]


def log(*a):
    print(f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}]", *a, flush=True)


def main(model, k):
    out = OUT / "inference" / f"lane_{model}_pass{k}.csv"
    if out.exists():
        log("exists", out); return
    import cv2
    M = pd.read_csv(MANIFEST)
    cells = pd.read_csv(OUT / "frozen" / "lane_gt_cells.csv.gz")
    cells = cells[cells.row_y.notna()]
    f, H = DL.predictor(model)
    rows, t0, n = [], time.time(), 0
    for route in sorted(M.route):
        cr = cells[cells.unit == route]
        rows_by_pose = {int(p): sorted({(int(t), int(y)) for t, y in zip(g.target_m, g.row_y)}) for p, g in cr.groupby("pose")}
        for fog in FOGS:
            for ses in (["A", "B"] if fog in REPEAT else ["A"]):
                d = RENDERS / route / f"fog{fog:02d}" / f"session_{ses}"
                if not (d / "DONE").exists():
                    raise SystemExit(f"missing batch {d}")
                pngs = sorted(d.glob("[0-9][0-9][0-9].png"))
                if len(pngs) != 50:
                    raise SystemExit(f"{d}: {len(pngs)} PNGs")
                for i in range(0, len(pngs), 16):
                    ch = pngs[i:i + 16]
                    res = f([cv2.imread(str(p)) for p in ch])
                    for p, r in zip(ch, res):
                        if model == "ufld":
                            Lp, Rp = r[1], r[2]
                        else:
                            li, ri = H.select_ego(r)
                            Lp = r[li] if li is not None else []
                            Rp = r[ri] if ri is not None else []
                        for t, y in rows_by_pose.get(int(p.stem), []):
                            lx, rx = H.x_at_y(Lp, float(y)), H.x_at_y(Rp, float(y))
                            rows.append({"model": model, "unit": route, "fog": fog, "session": ses, "pose": int(p.stem), "target_m": t,
                                         "row_y": y, "left_x": np.nan if lx is None else lx, "right_x": np.nan if rx is None else rx,
                                         "n_lanes": (2 if model == "ufld" else len(r))})
                    n += len(ch)
        log(f"{model} pass {k}: {route} done ({n} frames so far)")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp"); pd.DataFrame(rows).to_csv(tmp, index=False); tmp.rename(out)
    log(f"{model} pass {k}: {n} frames, {(time.time() - t0) / max(n, 1):.3f} s/frame")


if __name__ == "__main__":
    import torch
    torch.set_num_threads(16)
    main(sys.argv[1], sys.argv[2])
