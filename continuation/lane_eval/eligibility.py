"""Detector-independent lane eligibility from route/map metadata (no CARLA server).

Inputs (all saved CARLA metadata, no detector output):
  * data/recordings/<pose set>/frames.csv : ego pose, ego is_junction, lane_gt_x (y=504)
  * data/routes/stop3_route.csv            : route centreline, yaw, is_junction, road_id
  * saved CARLA waypoint queries used ONLY as a map lookup table indexed by road and route
    position: left/right marking type and lane_width from results/final/lane/
    trial_*_y504_geometry_mask.csv (target_* columns) and marking types from
    results/lane_marking_lookahead_audit.csv. Their eligible/reason columns and frame
    lists are never read.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import geometry as G

POSE_SETS = {**{f"trial_{t}": f"stop3_clear_0_drift_0p75_trial_{t}" for t in C.TRIALS},
             "pilot": "stop3_clear_0_drift_0p75"}


def load_route(repo: Path) -> pd.DataFrame:
    r = pd.read_csv(repo / C.ROUTE_CSV).sort_values("route_s_m").reset_index(drop=True)
    if not np.allclose(np.diff(r.route_s_m), 0.5):
        raise RuntimeError("route spacing is not 0.5 m")
    return r


def road_at(route: pd.DataFrame, s: float) -> int:
    """road_id of the route segment containing s; -1 if its endpoints differ."""
    i = int(np.clip(np.searchsorted(route.route_s_m.values, s, side="right") - 1, 0, len(route) - 2))
    a, b = int(route.road_id.iat[i]), int(route.road_id.iat[i + 1])
    if abs(route.route_s_m.iat[i] - s) < 1e-9:
        return a
    return a if a == b else -1


def map_samples(repo: Path, route: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for p in sorted((repo / "results/final/lane").glob("trial_*_y504_geometry_mask.csv")):
        m = pd.read_csv(p).dropna(subset=["target_route_s_m"])
        for _, r in m.iterrows():
            rows.append({"source": p.name, "s": float(r.target_route_s_m),
                         "road": road_at(route, float(r.target_route_s_m)),
                         "left": str(r.left_marking_type), "right": str(r.right_marking_type),
                         "lane_width_m": float(r.lane_width_m)})
    a = pd.read_csv(repo / "results/lane_marking_lookahead_audit.csv")
    for _, r in a.iterrows():
        rows.append({"source": "lane_marking_lookahead_audit.csv", "s": float(r.lookahead_route_s_m),
                     "road": int(r.lookahead_road_id), "left": str(r.left_marking_type),
                     "right": str(r.right_marking_type), "lane_width_m": np.nan})
    df = pd.DataFrame(rows)
    df["present"] = (df.left.str.upper() != "NONE") & (df.right.str.upper() != "NONE")
    return df.sort_values(["road", "s"]).reset_index(drop=True)


def lane_widths(samples: pd.DataFrame) -> dict[int, float]:
    out = {}
    for road, g in samples.dropna(subset=["lane_width_m"]).groupby("road"):
        u = np.unique(np.round(g.lane_width_m, 6))
        if road >= 0 and len(u) == 1:
            out[int(road)] = float(u[0])
    return out


def marking_state(samples: pd.DataFrame, road: int, s: float) -> str:
    g = samples[samples.road == road]
    if road < 0 or g.empty:
        return "UNDETERMINED"
    tol = C.MARKING_S_TOL_M
    lo, hi = g[g.s <= s + tol], g[g.s >= s - tol]
    if lo.empty or hi.empty:
        return "UNDETERMINED"
    a, b = lo.iloc[-1], hi.iloc[0]
    if (s - a.s > C.MARKING_MAX_GAP_M + tol) or (b.s - s > C.MARKING_MAX_GAP_M + tol):
        return "UNDETERMINED"
    if bool(a.present) != bool(b.present):
        return "UNDETERMINED"
    return "PRESENT" if a.present else "NONE"


def build(repo: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    route = load_route(repo)
    samples = map_samples(repo, route)
    widths = lane_widths(samples)
    s_all = route.route_s_m.to_numpy()
    xyz_all = route[["lane_x", "lane_y", "lane_z"]].to_numpy(float)
    rv_all = G.right_vector(route.pitch.to_numpy(float), route.yaw.to_numpy(float), route.roll.to_numpy(float))
    half_all = np.array([widths.get(int(r), np.nan) for r in route.road_id]) / 2.0
    jun_all = route.is_junction.to_numpy(int)
    road_all = route.road_id.to_numpy(int)
    out = []
    for pose_set, rec in POSE_SETS.items():
        frames = pd.read_csv(repo / "data/recordings" / rec / "frames.csv")
        trial = 0 if pose_set == "pilot" else int(pose_set.split("_")[1])
        for _, f in frames.iterrows():
            w2c, cam = G.world_to_camera(f)
            cur = float(f.route_s_m)
            sel = (s_all >= cur - 1e-6) & (s_all <= cur + C.LOOK_FORWARD_M)
            xyz, s, jun, road = xyz_all[sel], s_all[sel], jun_all[sel], road_all[sel]
            u, v, d = G.project(xyz, w2c)
            ea, eb = xyz - half_all[sel, None] * rv_all[sel], xyz + half_all[sel, None] * rv_all[sel]
            ua, va, _ = G.project(ea, w2c)
            ub, vb, _ = G.project(eb, w2c)
            for row_y in C.ROWS:
                rec_row = {"pose_set": pose_set, "trial": trial, "sample_id": int(f.sample_id),
                           "route_s_m": cur, "row_y": row_y, "ego_junction": int(f.is_junction)}
                cr = G.first_crossing(u, v, row_y, extra={"s": s, "depth": d,
                                                          "X": xyz[:, 0], "Y": xyz[:, 1], "Z": xyz[:, 2]})
                if cr is None:
                    rec_row.update(crossing=0)
                else:
                    pa = G.first_crossing(ua, va, row_y)
                    pb = G.first_crossing(ub, vb, row_y)
                    xa = pa["u"] if pa else np.nan
                    xb = pb["u"] if pb else np.nan
                    tgt = np.array([cr["X"], cr["Y"], cr["Z"]])
                    seg_road = int(road[cr["a"]]) if road[cr["a"]] == road[cr["b"]] else -1
                    rec_row.update(
                        crossing=1, gt_x=cr["u"], gt_left_x=np.nanmin([xa, xb]) if np.isfinite([xa, xb]).all() else np.nan,
                        gt_right_x=np.nanmax([xa, xb]) if np.isfinite([xa, xb]).all() else np.nan,
                        target_s_m=cr["s"], depth_m=cr["depth"], m_per_px=cr["depth"] / G.FX,
                        camera_range_m=float(np.linalg.norm(tgt - cam)),
                        seg_junction_a=int(jun[cr["a"]]), seg_junction_b=int(jun[cr["b"]]),
                        target_road=seg_road, marking=marking_state(samples, seg_road, cr["s"]))
                out.append(rec_row)
    el = pd.DataFrame(out)
    el["gt_width_px"] = el.gt_right_x - el.gt_left_x
    reason = np.select(
        [el.ego_junction == 1, el.crossing != 1,
         ~((el.gt_x >= 0) & (el.gt_x < C.IMAGE_W)),
         (el.seg_junction_a == 1) | (el.seg_junction_b == 1),
         el.marking == "UNDETERMINED", el.marking == "NONE"],
        ["EGO_JUNCTION", "NO_ROW_CROSSING", "CROSSING_OUTSIDE_IMAGE", "TARGET_JUNCTION",
         "MARKING_UNDETERMINED", "MARKING_NONE"], default="ELIGIBLE")
    el["reason"] = reason
    el["eligible"] = (reason == "ELIGIBLE").astype(int)
    # sensitivity masks (for reporting only)
    el["eligible_ego_only"] = ((el.ego_junction == 0) & (el.crossing == 1) &
                               (el.gt_x >= 0) & (el.gt_x < C.IMAGE_W)).astype(int)
    return el, samples


def validate(repo: Path, el: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    """Compare the numpy reconstruction with every saved CARLA-derived value."""
    v = []
    route = load_route(repo)
    # (1) y=504 centre GT vs frames.csv lane_gt_x, all pose sets and all severities
    for pose_set, rec in POSE_SETS.items():
        e = el[(el.pose_set == pose_set) & (el.row_y == 504)].set_index("sample_id")
        for sev in C.SEVERITIES:
            name = rec.replace("clear_0", "clear_0" if sev == 0 else f"fog_{sev}")
            f = pd.read_csv(repo / "data/recordings" / name / "frames.csv").set_index("sample_id")
            j = f.dropna(subset=["lane_gt_x"]).join(e[["gt_x"]], how="left")
            pose = pd.read_csv(repo / "data/recordings" / rec / "frames.csv").set_index("sample_id")
            dpose = float(np.abs(f[["ego_x", "ego_y", "ego_z", "ego_yaw"]] - pose[["ego_x", "ego_y", "ego_z", "ego_yaw"]]).to_numpy().max())
            v.append({"check": "gt_x@504 vs frames.csv lane_gt_x", "set": f"{pose_set}/sev{sev}",
                      "n": len(j), "max_abs_diff": float((j.gt_x - j.lane_gt_x).abs().max()),
                      "note": f"pose diff vs clear {dpose:.1e}"})
    # (2) other rows vs results/final/lane/range_geometry (centre GT, range, m/px, eligible)
    for t in C.TRIALS:
        rg = pd.read_csv(repo / f"results/final/lane/range_geometry/trial_{t}_range_geometry.csv")
        e = el[el.pose_set == f"trial_{t}"]
        j = rg.merge(e, on=["sample_id", "row_y"], suffixes=("_orig", ""))
        je = j[j.eligible_orig == 1]
        v.append({"check": "range_geometry lane_gt_x", "set": f"trial_{t}", "n": len(je),
                  "max_abs_diff": float((je.lane_gt_x - je.gt_x).abs().max())})
        v.append({"check": "range_geometry camera_range_m", "set": f"trial_{t}", "n": len(je),
                  "max_abs_diff": float((je.camera_range_m_orig - je.camera_range_m).abs().max())})
        v.append({"check": "range_geometry m_per_px", "set": f"trial_{t}", "n": len(je),
                  "max_abs_diff": float((je.m_per_px_orig - je.m_per_px).abs().max())})
    # (3) boundary GT vs CARLA lane_boundary_gt_clear.csv (pilot)
    b = pd.read_csv(repo / "results/lane_boundary_gt_clear.csv")
    e = el[(el.pose_set == "pilot") & (el.row_y == 504)]
    j = b.merge(e, on="sample_id")
    for a_, b_ in (("gt_left_edge_x", "gt_left_x"), ("gt_right_edge_x", "gt_right_x"), ("gt_lane_width_px", "gt_width_px")):
        v.append({"check": f"boundary {a_} vs CARLA", "set": "pilot clear", "n": len(j),
                  "max_abs_diff": float((j[a_] - j[b_]).abs().max())})
    # (4) target position and junction vs the CARLA waypoint answers of the original y=504 mask
    for t in C.TRIALS:
        m = pd.read_csv(repo / f"results/final/lane/trial_{t}_y504_geometry_mask.csv")
        e = el[(el.pose_set == f"trial_{t}") & (el.row_y == 504)]
        j = m.merge(e, on="sample_id", suffixes=("_orig", ""))
        v.append({"check": "target route_s vs original", "set": f"trial_{t}", "n": len(j),
                  "max_abs_diff": float((j.target_route_s_m - j.target_s_m).abs().max())})
        tj = ((j.seg_junction_a == 1) | (j.seg_junction_b == 1)).astype(int)
        v.append({"check": "target junction vs CARLA waypoint.is_junction (disagreements)", "set": f"trial_{t}",
                  "n": len(j), "max_abs_diff": float((tj != j.target_is_junction.astype(int)).sum())})
    return pd.DataFrame(v)


def compare_original(repo: Path, el: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t in C.TRIALS:
        e = el[el.pose_set == f"trial_{t}"]
        m = pd.read_csv(repo / f"results/final/lane/trial_{t}_y504_geometry_mask.csv")
        new = set(e[(e.row_y == 504) & (e.eligible == 1)].sample_id)
        old = set(m[m.eligible == 1].sample_id)
        rows.append({"trial": t, "row_y": 504, "original": "y504_geometry_mask (CARLA waypoint)",
                     "n_orig": len(old), "n_new": len(new), "only_orig": sorted(old - new), "only_new": sorted(new - old)})
        rg = pd.read_csv(repo / f"results/final/lane/range_geometry/trial_{t}_range_geometry.csv")
        for y in C.ROWS:
            if y == 504:
                continue
            new = set(e[(e.row_y == y) & (e.eligible == 1)].sample_id)
            old = set(rg[(rg.row_y == y) & (rg.eligible == 1)].sample_id)
            rows.append({"trial": t, "row_y": y, "original": "range_geometry (route is_junction, no marking check)",
                         "n_orig": len(old), "n_new": len(new), "only_orig": sorted(old - new), "only_new": sorted(new - old)})
    e = el[(el.pose_set == "pilot") & (el.row_y == 504)]
    a = pd.read_csv(repo / "results/lane_marking_lookahead_audit.csv")
    vr = pd.read_csv(repo / "results/lane_valid_region/ufld_clear_per_frame.csv")
    new = set(e[e.eligible == 1].sample_id)
    old = set(vr.sample_id) if "sample_id" in vr else set()
    rows.append({"trial": 0, "row_y": 504, "original": "lane_valid_region (pilot, 88-frame mask)",
                 "n_orig": len(old), "n_new": len(new), "only_orig": sorted(old - new), "only_new": sorted(new - old)})
    return pd.DataFrame(rows)
