"""Curve-aware lane geometry for r1 (numpy only; uses the frozen camera model continuation.lane_eval.geometry).

- gt_for_frame: identical algorithm to the frozen continuation.m1.lane_pilot.gt_for_pose, but for an arbitrary camera
  frame (used for offset poses); with the zero-offset frame it must reproduce the frozen GT exactly (checked in freeze).
- backproject_row: image point (u, row) -> 3-D point on the local road plane through the GT centre crossing (normal =
  up vector of the interpolated waypoint transform, so longitudinal slope and banking are honoured).
- lateral: signed perpendicular distance (m, + = right of travel) of xy points to the route centreline polyline.
- heading_rel: lane tangent heading at the GT crossing minus camera yaw (deg), wrapped to (-180, 180].
"""
import numpy as np

from continuation.lane_eval import geometry as G


def pose_frame(r, lat=0.0, dyaw=0.0):
    """frozen pose_frame (ego z = waypoint z + 0.25) with optional lateral offset (m, + = right) and yaw offset (deg)."""
    yaw = float(r.yaw)
    rv = G.right_vector(np.array([r.pitch]), np.array([yaw]), np.array([r.roll]))[0]
    return {"ego_x": float(r.x + lat * rv[0]), "ego_y": float(r.y + lat * rv[1]), "ego_z": float(r.z + 0.25 + lat * rv[2]),
            "ego_pitch": float(r.pitch), "ego_yaw": yaw + dyaw, "ego_roll": float(r.roll)}


def gt_for_frame(route, k, frame, rows_y):
    w2c, cam = G.world_to_camera(frame)
    sel = route.iloc[k:]
    xyz = sel[["x", "y", "z"]].to_numpy(float)
    rv = G.right_vector(sel.pitch.to_numpy(float), sel.yaw.to_numpy(float), sel.roll.to_numpy(float))
    half = sel.lane_width.to_numpy(float)[:, None] / 2
    u, v, d = G.project(xyz, w2c)
    ua, va, _ = G.project(xyz - half * rv, w2c)
    ub, vb, _ = G.project(xyz + half * rv, w2c)
    yawc = np.unwrap(np.radians(sel.yaw.to_numpy(float)))
    out = []
    for y in rows_y:
        cr = G.first_crossing(u, v, float(y), extra={"depth": d, "X": xyz[:, 0], "Y": xyz[:, 1], "Z": xyz[:, 2],
                                                     "s": sel.s_m.to_numpy(float), "yawr": yawc,
                                                     "w": sel.lane_width.to_numpy(float), "pitch": sel.pitch.to_numpy(float),
                                                     "roll": sel.roll.to_numpy(float)})
        if cr is None:
            out.append({"row_y": y, "crossing": 0}); continue
        pa, pb = G.first_crossing(ua, va, float(y)), G.first_crossing(ub, vb, float(y))
        a_, b_ = sel.iloc[cr["a"]], sel.iloc[cr["b"]]
        xa = pa["u"] if pa else np.nan; xb = pb["u"] if pb else np.nan
        hr = (np.degrees(cr["yawr"]) - frame["ego_yaw"] + 180.0) % 360.0 - 180.0
        out.append({"row_y": y, "crossing": 1, "gt_x": cr["u"], "gt_left_x": min(xa, xb), "gt_right_x": max(xa, xb),
                    "camera_range_m": float(np.linalg.norm(np.array([cr["X"], cr["Y"], cr["Z"]]) - cam)),
                    "m_per_px": cr["depth"] / G.FX, "target_s_m": cr["s"],
                    "target_junction": int(a_.is_junction or b_.is_junction),
                    "target_markings": int(a_.markings_present and b_.markings_present),
                    "heading_rel_deg": float(hr), "cross_x": cr["X"], "cross_y": cr["Y"], "cross_z": cr["Z"],
                    "cross_pitch": cr["pitch"], "cross_roll": cr["roll"], "cross_yaw": float(np.degrees(cr["yawr"])),
                    "lane_width_m": cr["w"]})
    return out


def eligible(g, target):
    """frozen E1-E4 rule (continuation.m1lane.pipeline.gt_table)."""
    return int(g["crossing"] == 1 and 0 <= g.get("gt_x", -1) < 1280 and g.get("target_junction", 1) == 0
               and g.get("target_markings", 0) == 1 and abs(g.get("camera_range_m", 1e9) - target) <= 0.5)


def road_plane(g):
    """(point, unit normal) of the local road plane at a GT crossing record (dict/Series with cross_* fields)."""
    q = np.array([g["cross_x"], g["cross_y"], g["cross_z"]], float)
    n = G.carla_matrix(0, 0, 0, g["cross_pitch"], g["cross_yaw"], g["cross_roll"])[:3, 2]
    return q, n / np.linalg.norm(n)


def backproject_row(u, row_y, frame, plane):
    """u: array of image x (may contain NaN); returns (n,3) world points on the plane (q, n) (NaN where invalid)."""
    q, nrm = plane
    u = np.asarray(u, float)
    w2c, _ = G.world_to_camera(frame)
    c2w = np.linalg.inv(w2c)
    K = G.K
    dx = (u - K[0, 2]) / K[0, 0]; dy = (float(row_y) - K[1, 2]) / K[1, 1]
    ue = np.c_[np.ones_like(u), dx, -np.full_like(u, dy)]          # UE camera local: x fwd, y right, z up
    dw = ue @ c2w[:3, :3].T
    o = c2w[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((q - o) @ nrm) / (dw @ nrm)
    P = o + t[:, None] * dw
    P[~(t > 0)] = np.nan
    return P


def lateral(route, P):
    """signed perpendicular distance (m) of points P[:, :2] to the centreline polyline (route x, y); + = right."""
    X = route[["x", "y"]].to_numpy(float)
    A, B = X[:-1], X[1:]
    AB = B - A; L2 = (AB ** 2).sum(1)
    out = np.full(len(P), np.nan)
    for i, p in enumerate(np.asarray(P)[:, :2]):
        if not np.all(np.isfinite(p)):
            continue
        t = np.clip(((p - A) * AB).sum(1) / L2, 0, 1)
        Q = A + t[:, None] * AB
        d2 = ((p - Q) ** 2).sum(1)
        j = int(np.argmin(d2))
        f = AB[j] / np.sqrt(L2[j]); r = np.array([-f[1], f[0]])    # UE left-handed: right = (-fy, fx)
        out[i] = float((p - Q[j]) @ r)
    return out
