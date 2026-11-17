"""Synthetic tests for the STOP metric definitions. No project data is read.

Run: python -m pytest continuation/tests -q   (or: python continuation/tests/test_stop_eval.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from continuation.stop_eval import metrics as M  # noqa: E402
from continuation.stop_eval.calibrate import select_operating_points, sweep_counts  # noqa: E402
from continuation.stop_eval.data import iou_xyxy  # noqa: E402


def make_frames(n=20, step=0.5, start=-30.0, rec="r", det="yolo", role="eval"):
    s = start + step * np.arange(n)
    return pd.DataFrame({"detector": det, "role": role, "recording": rec, "severity": 0, "trial": 1,
                         "sample_id": np.arange(1, n + 1), "route_s_m": s, "distance_m": -s + 5.0,
                         "gt_x1": 100.0, "gt_y1": 100.0, "gt_x2": 120.0, "gt_y2": 120.0})


def box(sid, conf, iou, x=100.0, w=20.0, rec="r", det="yolo", role="eval"):
    return {"detector": det, "role": role, "recording": rec, "severity": 0, "trial": 1, "sample_id": sid,
            "conf": conf, "x1": x, "y1": 100.0, "x2": x + w, "y2": 100.0 + w, "iou": iou}


def test_iou():
    a = np.array([[0, 0, 10, 10.0]]); b = np.array([[5, 0, 15, 10.0]])
    assert np.isclose(iou_xyxy(a, b)[0], 50 / 150)
    assert iou_xyxy(a, np.array([[20, 20, 30, 30.0]]))[0] == 0


def test_one_to_one_counts_duplicates_as_fp():
    f = make_frames(3)
    b = pd.DataFrame([box(1, .9, .8), box(1, .8, .7), box(1, .5, .0), box(2, .4, .1)])
    fo = M.frame_outcomes(f, b, 0.5).set_index("sample_id")
    assert fo.loc[1, "tp"] == 1 and fo.loc[1, "fp"] == 2 and fo.loc[1, "fp_lenient"] == 1
    assert fo.loc[2, "tp"] == 0 and fo.loc[2, "fp"] == 1
    assert fo.loc[3, "n_accepted"] == 0 and fo.loc[3, "fp"] == 0


def test_first_and_sustained_ranges():
    f = make_frames(20)  # route -30.0 .. -20.5, distance 35.0 .. 25.5
    tp = np.zeros(20, int)
    tp[0] = 1           # isolated far hit at 35 m
    tp[8:] = 1          # continuous from frame 9 (distance 31.0 m) to the end
    fo = f.assign(tp=tp, fp=0, fp_lenient=0)
    assert M.first_correct_distance(fo) == 35.0
    r = M.sustained_ranges(fo, window_m=2.0, min_fraction=1.0)
    assert r["first_window"] == 31.0 and r["continuous"] == 31.0
    # a single miss near the end breaks the continuous definition only
    tp2 = tp.copy(); tp2[17] = 0
    r2 = M.sustained_ranges(fo.assign(tp=tp2), 2.0, 1.0)
    assert r2["first_window"] == 31.0 and r2["continuous"] < 31.0
    # with q = 0.75 a 1-in-4 miss is tolerated; the window starting one pose
    # before the true onset (3/4 correct) also qualifies, so q < 1 can credit up
    # to (1 - q) * window metres before the onset (here 0.5 m -> 31.5 m).
    r3 = M.sustained_ranges(fo.assign(tp=tp2), 2.0, 0.75)
    assert r3["continuous"] == 31.5


def test_sustained_zero_when_never_correct():
    fo = make_frames(10).assign(tp=0, fp=0, fp_lenient=0)
    r = M.sustained_ranges(fo, 2.0, 0.8)
    assert r == {"first_window": 0.0, "continuous": 0.0}


def test_persistence_is_causal_and_gt_free():
    f = make_frames(6)
    # persistent object in frames 1-6 at x=100; one-off clutter in frame 4 at x=600
    rows = [box(i, .9, 0.0) for i in range(1, 7)] + [box(4, .9, 0.0, x=600.0)]
    b = pd.DataFrame(rows)
    keep = M.persistence_keep(b, f, window_m=2.0, min_hits=2, centre_gate=1.5, size_ratio=2.0)
    # frames 1-2 have < 2 prior hits -> removed; frames 3-6 kept; clutter removed
    assert keep.tolist() == [False, False, True, True, True, True, False]
    # IoU (ground truth) must not influence the decision
    keep2 = M.persistence_keep(b.assign(iou=1.0), f, 2.0, 2, 1.5, 2.0)
    assert (keep == keep2).all()


def test_sweep_and_calibration_guard():
    f = make_frames(4, det="yolo", role="calib", rec="pilot_clear")
    b = pd.DataFrame([box(1, .9, .8, rec="pilot_clear", role="calib"),
                      box(2, .3, .8, rec="pilot_clear", role="calib"),
                      box(2, .2, 0.0, rec="pilot_clear", role="calib"),
                      box(3, .05, 0.0, rec="pilot_clear", role="calib")])
    s = sweep_counts(f, b, np.array([0.01, 0.25, 0.5])).set_index("threshold")
    assert s.loc[0.01, "tp"] == 2 and s.loc[0.01, "fp"] == 2
    assert s.loc[0.25, "tp"] == 2 and s.loc[0.25, "fp"] == 0
    assert s.loc[0.5, "tp"] == 1 and s.loc[0.5, "fp"] == 0
    ops = {o["op_id"]: o for o in select_operating_points("yolo", f, b)}
    assert ops["fpb_0.01"]["threshold"] == 0.201  # lowest grid threshold above the 0.2 FP box
    assert ops["rec_0.5"]["threshold"] == 0.3     # highest threshold keeping 2/4 recall
    try:
        select_operating_points("yolo", f.assign(role="eval"), b)
    except RuntimeError:
        pass
    else:
        raise AssertionError("calibration accepted evaluation data")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
