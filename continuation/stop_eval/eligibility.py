"""STOP frame-eligibility rules for the v2 re-evaluation (POST-HOC correction).

Why: server_v1 showed that the nearest evaluable frames of some recordings carry a
ground-truth box cut by the right image border (down to 2 px wide). No detector
can match such a box at IoU >= 0.5, and the continuous sustained range is
anchored on the nearest frame, so one such frame can zero a whole recording.

The rules below use ONLY the saved ground-truth box and the image size. They never
look at detector outputs, confidences, IoUs or fog level, so they select the same
(recording pose, sample_id) frames for every detector and every severity.

PRIMARY rule  "gt_touches_border":
    a frame is INELIGIBLE iff its GT box touches any image border, i.e.
    gt_x1 <= 0 or gt_y1 <= 0 or gt_x2 >= W-1 or gt_y2 >= H-1 (pixel coords, W=1280, H=720).
    Rationale: the saved GT is clamped to the image; a box on the border may extend
    beyond it, so the visible sign is not guaranteed complete.
SENSITIVITY rule  "gt_border_and_aspect":
    INELIGIBLE iff it touches a border AND its width/height < 0.90.
    Rationale: unclipped STOP boxes in this data have width/height >= 1.0, so a
    border box below 0.90 has lost at least ~10 % of its width (substantial clipping);
    border boxes with an intact aspect ratio stay eligible.
"none": every frame eligible (= server_v1 definition).

Both rules were fixed and written to eligibility_v2_frozen.json before server_v2
was run. They are a post-hoc correction prompted by the v1 results.
"""
from __future__ import annotations

import pandas as pd

IMAGE_W = 1280
IMAGE_H = 720
ASPECT_MIN = 0.90
PRIMARY_RULE = "gt_touches_border"
RULES = ("none", "gt_touches_border", "gt_border_and_aspect")


def touches_border(f: pd.DataFrame) -> pd.Series:
    return ((f.gt_x1 <= 0) | (f.gt_y1 <= 0) |
            (f.gt_x2 >= IMAGE_W - 1) | (f.gt_y2 >= IMAGE_H - 1))


def eligible(frames: pd.DataFrame, rule: str) -> pd.Series:
    """Boolean mask aligned with `frames`; uses GT geometry only."""
    if rule not in RULES:
        raise ValueError(rule)
    if rule == "none":
        return pd.Series(True, index=frames.index)
    t = touches_border(frames)
    if rule == "gt_touches_border":
        return ~t
    aspect = (frames.gt_x2 - frames.gt_x1) / (frames.gt_y2 - frames.gt_y1)
    return ~(t & (aspect < ASPECT_MIN))


def apply(frames: pd.DataFrame, boxes: pd.DataFrame, rule: str):
    """Drop ineligible frames and every box saved on them (all detectors alike)."""
    m = eligible(frames, rule)
    kept = frames[m].copy()
    key = ["detector", "recording", "sample_id"]
    b = boxes.merge(kept[key], on=key, how="inner")
    return kept, b, frames[~m].copy()
