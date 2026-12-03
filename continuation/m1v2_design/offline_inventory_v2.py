"""M1 v2 design: OFFLINE route and STOP-approach inventory from OpenDRIVE (no CARLA server, no GPU).
Same tracing as continuation/m1/inventory2.py (POSE_M 50 m + LOOK_M 45 m at 0.5 m; marking = both lane markings
present; lane width 2.8-4.0 m; independence = 60 m exclusion; Town10HD development junction excluded within 120 m),
extended with heading-change tiers and junction-approach routes. Env scdf-carla.
Outputs: results_continuation/m1v2_design/inventory/
"""
import json
from pathlib import Path

import carla
import numpy as np
import pandas as pd

REPO = Path.home() / "Do_with_collected_data/scdf"
XODR = REPO.parent / "third_party/carla_0.9.16/CARLA/CarlaUE4/Content/Carla/Maps/OpenDrive"
OUT = REPO / "results_continuation/m1v2_design/inventory"
POSE_M, LOOK_M, STEP, EXCL_M = 50.0, 45.0, 0.5, 60.0
DEV_XY = np.array([26.10, 75.15])
TOWNS = ["Town03", "Town04", "Town05", "Town06", "Town07", "Town10HD"]
TIERS = [("straight", 0, 10), ("mild_curve", 10, 20), ("curve", 20, 60), ("strong_curve", 60, 120)]


def marked(wp):
    t = lambda mk: mk is not None and "NONE" not in str(mk.type).upper()
    return t(wp.left_lane_marking) and t(wp.right_lane_marking)


def yaw_span(pts):
    y = np.unwrap(np.radians([p.transform.rotation.yaw for p in pts]))
    return float(np.degrees(y.max() - y.min()))


def trace(wp0, n, allow_junction_after=None):
    pts, cur = [wp0], wp0
    for i in range(n):
        nx = cur.next(STEP)
        if not nx:
            return None, None
        cur = nx[0]
        if cur.is_junction:
            if allow_junction_after is not None and i >= allow_junction_after:
                return pts, i
            return None, None
        pts.append(cur)
    return pts, None


def select(cands):
    chosen = []
    for c in sorted(cands, key=lambda d: (d["road_id"], d["lane_id"], d["x"])):
        if all(np.min(np.hypot(*(c["xy"][:, None, :] - ch["xy"][None, ::10, :]).transpose(2, 0, 1))) > EXCL_M for ch in chosen):
            chosen.append(c)
    return chosen


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    v1 = pd.read_csv(REPO / "results_continuation/m1_lane/frozen/route_screen.csv")
    counts, sel = [], []
    n_pose, n_all = int(POSE_M / STEP), int((POSE_M + LOOK_M) / STEP)
    for town in TOWNS:
        m = carla.Map(town, (XODR / f"{town}.xodr").read_text())
        curves, junc = [], []
        for wp0 in m.generate_waypoints(5.0):
            if wp0.is_junction or wp0.lane_type != carla.LaneType.Driving or not (2.8 <= wp0.lane_width <= 4.0):
                continue
            pts, _ = trace(wp0, n_all)
            if pts is not None:                                    # full 95 m junction-free: curvature tiers
                mk = float(np.mean([marked(p) for p in pts]))
                if mk >= 0.95:
                    xy = np.array([[p.transform.location.x, p.transform.location.y] for p in pts])
                    if not (town == "Town10HD" and np.hypot(*(xy - DEV_XY).T).min() < 120):
                        curves.append({"town": town, "road_id": wp0.road_id, "lane_id": wp0.lane_id, "x": xy[0, 0], "y": xy[0, 1],
                                       "yaw_span": yaw_span(pts), "marked_frac": mk, "xy": xy})
                continue
            pts, jstep = trace(wp0, n_all, allow_junction_after=n_pose + int(10 / STEP))     # pose span clear; junction 10-45 m ahead
            if pts is not None and jstep is not None:
                mk = float(np.mean([marked(p) for p in pts[:n_pose]]))
                if mk >= 0.95:
                    xy = np.array([[p.transform.location.x, p.transform.location.y] for p in pts])
                    if not (town == "Town10HD" and np.hypot(*(xy - DEV_XY).T).min() < 120):
                        junc.append({"town": town, "road_id": wp0.road_id, "lane_id": wp0.lane_id, "x": xy[0, 0], "y": xy[0, 1],
                                     "yaw_span": yaw_span(pts), "marked_frac": mk, "junction_ahead_m": (jstep + 1) * STEP - POSE_M, "xy": xy})
        for name, lo, hi in TIERS:
            pool = [c for c in curves if lo < c["yaw_span"] <= hi or (lo == 0 and c["yaw_span"] <= hi)]
            ch = select(pool)
            counts.append({"town": town, "tier": name, "candidates": len(pool), "independent_routes": len(ch),
                           "distinct_roads": len({c["road_id"] for c in ch})})
            sel += [{k: v for k, v in c.items() if k != "xy"} | {"tier": name} for c in ch]
        ch = select(junc)
        counts.append({"town": town, "tier": "junction_approach", "candidates": len(junc), "independent_routes": len(ch),
                       "distinct_roads": len({c["road_id"] for c in ch})})
        sel += [{k: v for k, v in c.items() if k != "xy"} | {"tier": "junction_approach"} for c in ch]
        print(town, [c for c in counts if c["town"] == town], flush=True)
    C, S = pd.DataFrame(counts), pd.DataFrame(sel)
    # overlap with M1 v1 frozen routes (start points within 60 m)
    S["near_m1v1_route"] = [bool(((v1.town == r.town.replace("Town10HD", "Town10HD_Opt")) & (np.hypot(v1.x - r.x, v1.y - r.y) < EXCL_M)).any())
                            for r in S.itertuples()]
    C.to_csv(OUT / "lane_route_counts_v2.csv", index=False)
    S.to_csv(OUT / "lane_routes_selected_v2.csv", index=False)
    # ---- STOP approaches (physical signs from the AdditionalMaps inventory)
    st = pd.read_csv(REPO / "results_continuation/m1_inventory/stops/stop_inventory_all_towns.csv")
    st = st[st.physical.astype(str) == "True"]
    rows = []
    for r in st.itertuples():
        town = r.town.replace("_Opt", "")
        m = carla.Map(town, (XODR / f"{town}.xodr").read_text())
        wp = m.get_waypoint(carla.Location(x=float(r.x), y=float(r.y)), project_to_road=True, lane_type=carla.LaneType.Driving)
        pts, cur, free = [wp], wp, 0.0
        for _ in range(int(60 / STEP)):
            pv = cur.previous(STEP)
            if not pv:
                break
            cur = pv[0]
            if cur.is_junction:
                break
            pts.append(cur); free += STEP
        rows.append({"town": r.town, "stop_id": r.stop_id, "junction_id": r.junction_id, "approach_junction_free_m": free,
                     "yaw_span_approach": yaw_span(pts), "marked_frac_approach": float(np.mean([marked(p) for p in pts])),
                     "dev_junction": bool(town == "Town10HD" and np.hypot(r.x - DEV_XY[0], r.y - DEV_XY[1]) < 60)})
    A = pd.DataFrame(rows)
    A.to_csv(OUT / "stop_approaches_v2.csv", index=False)
    summ = {"lane_counts": C.pivot_table(index="town", columns="tier", values="independent_routes").to_dict(),
            "stop": {"physical_signs": len(A), "independent_junctions": int(A.junction_id.nunique()),
                     "excluding_dev_junction": int(A[~A.dev_junction].junction_id.nunique()),
                     "junctions_with_>=40m_free_approach": int(A[(A.approach_junction_free_m >= 40) & ~A.dev_junction].junction_id.nunique()),
                     "junctions_with_>=25m_free_approach": int(A[(A.approach_junction_free_m >= 25) & ~A.dev_junction].junction_id.nunique())}}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
