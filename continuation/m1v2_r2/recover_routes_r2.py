"""r2 audit of the inventory routes that LP.route_points could not reconstruct offline (CPU, no server).

The offline inventory (continuation/m1v2_design/offline_inventory_v2.py) took start points from m.generate_waypoints(5.0)
and stored (town, road_id, lane_id, x, y, yaw_span, marked_frac). LP.route_points re-finds the start with
m.get_waypoint(x, y, z) and requires the same road/lane within 0.5 m. This script:
  1. diagnoses what get_waypoint returns at the stored xy (which road/lane wins and why);
  2. recovers the start as the identical generate_waypoints(5.0) waypoint (same road, lane, xy within 1 cm);
  3. accepts the recovery only if the inventory descriptors are reproduced exactly (yaw_span within 0.01 deg and
     marked_frac within 1e-9 over the inventory's own 95 m trace, junction-free) - i.e. same route, selection rules unchanged;
  4. computes the same per-route geometry fields as audit_r1 part H (route_cells), so the route enters the r2 pool
     through the unchanged rules.
Outputs: OUT2/analysis/route_recovery.csv, OUT2/analysis/recovered_route_cells.csv.gz
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_common as C  # noqa: E402
import carla
import audit_r1 as AR
from continuation.m1 import lane_pilot as LP

STEP, N95 = 0.5, int(95 / 0.5)


def marked(wp):
    t = lambda mk: mk is not None and "NONE" not in str(mk.type).upper()
    return t(wp.left_lane_marking) and t(wp.right_lane_marking)


def yaw_span(pts):
    y = np.unwrap(np.radians([p.transform.rotation.yaw for p in pts]))
    return float(np.degrees(y.max() - y.min()))


def route_from_wp(wp):
    pts, cur = [wp], wp
    for _ in range(int(LP.ROUTE_M / LP.STEP)):
        cur = cur.next(LP.STEP)[0]
        pts.append(cur)
    rows = []
    for i, p in enumerate(pts):
        t = p.transform
        rows.append({"idx": i, "s_m": i * LP.STEP, "x": t.location.x, "y": t.location.y, "z": t.location.z,
                     "pitch": t.rotation.pitch, "yaw": t.rotation.yaw, "roll": t.rotation.roll,
                     "is_junction": int(p.is_junction), "road_id": p.road_id, "lane_id": p.lane_id,
                     "lane_width": p.lane_width, "left_marking": str(p.left_lane_marking.type).split(".")[-1],
                     "right_marking": str(p.right_lane_marking.type).split(".")[-1],
                     "markings_present": int(LP.marked(p.left_lane_marking) and LP.marked(p.right_lane_marking))})
    return pd.DataFrame(rows)


def main():
    G1 = pd.read_csv(C.R1 / "analysis/audit/inventory_route_geometry.csv")
    S = pd.read_csv(C.INV / "lane_routes_selected_v2.csv").reset_index(drop=True)
    bad = G1[G1["error"].notna()]
    maps, rows, cells = {}, [], []
    for b in bad.itertuples():
        i = int(b.route[1:4])
        r = S.iloc[i]
        assert f"I{i:03d}_{r.town}_{r.tier}" == b.route
        if r.town not in maps:
            maps[r.town] = carla.Map(r.town, C.xodr(r.town).read_text())
        m = maps[r.town]
        rec = {"route": b.route, "town": r.town, "tier": r.tier, "road_id": int(r.road_id), "lane_id": int(r.lane_id),
               "x": r.x, "y": r.y, "original_error": b.error}
        # 1. diagnosis: what get_waypoint returns at the stored xy
        diag = []
        for z in (-20.0, 0.0, 5.0, 10.0, 20.0, 40.0, 59.5):
            c_ = m.get_waypoint(carla.Location(x=float(r.x), y=float(r.y), z=z), project_to_road=True, lane_type=carla.LaneType.Driving)
            if c_ is not None:
                diag.append(f"z{z:g}:road{c_.road_id}/lane{c_.lane_id}/d{np.hypot(c_.transform.location.x - r.x, c_.transform.location.y - r.y):.2f}m/zr{c_.transform.location.z:.1f}")
        rec["get_waypoint_returns"] = "; ".join(diag)
        # 2. recovery from the identical generate_waypoints(5.0) waypoint
        cand = [w for w in m.generate_waypoints(5.0) if w.road_id == int(r.road_id) and w.lane_id == int(r.lane_id)
                and np.hypot(w.transform.location.x - r.x, w.transform.location.y - r.y) < 0.01]
        rec["generate_waypoints_matches"] = len(cand)
        if len(cand) != 1:
            rec["recovered"] = False; rec["reason"] = f"{len(cand)} identical inventory waypoints"; rows.append(rec); continue
        wp = cand[0]
        rec["start_z"] = wp.transform.location.z
        rec["start_is_junction"] = bool(wp.is_junction)
        rec["lane_width"] = wp.lane_width
        # 3. descriptor reproduction over the inventory's own 95 m trace
        pts, cur, ok = [wp], wp, True
        for _ in range(N95):
            nx = cur.next(STEP)
            if not nx:
                ok = False; break
            cur = nx[0]
            if cur.is_junction and r.tier != "junction_approach":
                ok = False; break
            pts.append(cur)
        if r.tier == "junction_approach":
            k = next((j for j, p in enumerate(pts) if p.is_junction), len(pts))
            pts = pts[:k]
            mk = float(np.mean([marked(p) for p in pts[:100]]))
        else:
            mk = float(np.mean([marked(p) for p in pts]))
        ys = yaw_span(pts)
        rec["yaw_span_inventory"], rec["yaw_span_recomputed"] = r.yaw_span, ys
        rec["marked_inventory"], rec["marked_recomputed"] = r.marked_frac, mk
        same = ok and abs(mk - r.marked_frac) < 1e-9 and abs(ys - r.yaw_span) < 0.01
        rec["descriptors_reproduced"] = bool(same)
        if not same:
            rec["recovered"] = False; rec["reason"] = "inventory descriptors not reproduced"; rows.append(rec); continue
        # 4. geometry through the unchanged audit code
        route = route_from_wp(wp)
        cs = pd.DataFrame(AR.route_cells(route, C.C1.LANE_POSES, C.C1.TARGETS, b.route))
        cells.append(cs)
        for t in C.C1.TARGETS:
            rec[f"elig_{t}"] = float(cs[cs.target_m == t].eligible.mean())
        e25 = cs[(cs.target_m == 25) & (cs.eligible == 1)]
        rec["abs_heading25_median"] = float(e25.heading_rel_deg.abs().median()) if len(e25) else np.nan
        bb = cs[(cs.target_m == 25) & cs.b3_fail_perp.notna()]
        rec["gt_b3_fail_perp_share"] = float(bb.b3_fail_perp.mean()) if len(bb) else np.nan
        rec["gt_b3_n"] = int(len(bb))
        rec["recovered"] = True
        rec["reason"] = "start = identical inventory waypoint; get_waypoint lookup picked another lane/road at that xy"
        rows.append(rec)
        C.log(b.route, "recovered", rec.get("elig_25"))
    C.AN2.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(C.AN2 / "route_recovery.csv", index=False)
    if cells:
        pd.concat(cells, ignore_index=True).to_csv(C.AN2 / "recovered_route_cells.csv.gz", index=False)
    C.log("recovered", sum(r_["recovered"] for r_ in rows), "of", len(rows))


if __name__ == "__main__":
    main()
