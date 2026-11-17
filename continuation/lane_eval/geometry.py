"""Numpy port of the CARLA projection used by the original lane scripts (no CARLA needed).

Matches common/projection.py (pinhole K from W, H, FOV), carla.Transform.get_matrix()
(LibCarla Transform::GetMatrix, UE left-handed, degrees), the camera mount used by
final_lane_mask_and_reliability.py / analysis/select_lane_range_rows.py
(ego pose + (1.5, 0, 1.7) m, zero relative rotation), and the "first crossing along
the route" rule of crossing_at_row / find_row_target / interpolate_x_at_row.
Validated against saved CARLA-derived values in run_lane_v1 --stage eligibility.
"""
from __future__ import annotations

import math

import numpy as np

from . import config as C


def camera_matrix() -> np.ndarray:
    f = C.IMAGE_W / (2.0 * math.tan(math.radians(C.FOV_DEG) / 2.0))
    return np.array([[f, 0, C.IMAGE_W / 2.0], [0, f, C.IMAGE_H / 2.0], [0, 0, 1.0]])


K = camera_matrix()
FX = float(K[0, 0])


def carla_matrix(x, y, z, pitch, yaw, roll) -> np.ndarray:
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    return np.array([
        [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr, x],
        [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr, y],
        [sp, -cp * sr, cp * cr, z],
        [0.0, 0.0, 0.0, 1.0]])


def world_to_camera(frame) -> tuple[np.ndarray, np.ndarray]:
    v2w = carla_matrix(frame["ego_x"], frame["ego_y"], frame["ego_z"],
                       frame["ego_pitch"], frame["ego_yaw"], frame["ego_roll"])
    c2v = carla_matrix(*C.CAMERA_XYZ, 0.0, 0.0, 0.0)
    c2w = v2w @ c2v
    return np.linalg.inv(c2w), c2w[:3, 3].copy()


def project(xyz: np.ndarray, w2c: np.ndarray):
    """xyz (n,3) world -> u, v, depth (NaN where depth <= 0)."""
    h = np.c_[xyz, np.ones(len(xyz))] @ w2c.T
    cam = np.c_[h[:, 1], -h[:, 2], h[:, 0]]
    depth = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        img = cam @ K.T
        u, v = img[:, 0] / img[:, 2], img[:, 1] / img[:, 2]
    bad = ~(depth > 0)
    u[bad] = v[bad] = depth[bad] = np.nan
    return u, v, depth


def right_vector(pitch_deg, yaw_deg, roll_deg) -> np.ndarray:
    """carla Transform.get_right_vector(): second column of the rotation matrix."""
    p, y, r = (np.radians(np.asarray(a, float)) for a in (pitch_deg, yaw_deg, roll_deg))
    cy, sy, cr, sr, cp, sp = np.cos(y), np.sin(y), np.cos(r), np.sin(r), np.cos(p), np.sin(p)
    return np.c_[cy * sp * sr - sy * cr, sy * sp * sr + cy * cr, -cp * sr]


def first_crossing(u, v, row_y, extra: dict | None = None):
    """First segment (in route order, after dropping invalid points) whose v-range contains
    row_y (inclusive). Returns dict with t, index pair and interpolated u (and extras)."""
    ok = np.isfinite(u) & np.isfinite(v)
    idx = np.where(ok)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        va, vb = v[a], v[b]
        if abs(vb - va) < 1e-12:
            continue
        if not (min(va, vb) <= row_y <= max(va, vb)):
            continue
        t = (row_y - va) / (vb - va)
        if not (0.0 <= t <= 1.0):
            continue
        out = {"a": int(a), "b": int(b), "t": float(t), "u": float(u[a] + t * (u[b] - u[a]))}
        for k, arr in (extra or {}).items():
            out[k] = float(arr[a] + t * (arr[b] - arr[a]))
        return out
    return None
