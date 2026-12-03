"""r2 offline STOP-approach inventory from OpenDRIVE (CPU, no server). Usage: python stop_inventory_r2.py <Town>

For every STOP landmark (OpenDRIVE signal type 206) and every driving lane on the landmark's road whose forward walk
enters a junction within 20 m of the landmark ("controlled approach"), records:
  junction id and centre, junction-free approach length behind the junction entry (capped at 60 m), marked fraction
  and yaw span over that approach, lane width.
Geometry only. Physical sign presence and render stability must be confirmed online (carla_r2.py survey / screen).
Output: OUT2/stop_inventory/<Town>_approaches.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_common as C  # noqa: E402
import carla  # noqa: E402

STEP, CAP, AHEAD = 0.5, 60.0, 20.0


def marked(wp):
    t = lambda mk: mk is not None and "NONE" not in str(mk.type).upper()
    return t(wp.left_lane_marking) and t(wp.right_lane_marking)


def yaw_span(pts):
    y = np.unwrap(np.radians([p.transform.rotation.yaw for p in pts]))
    return float(np.degrees(y.max() - y.min()))


def main(town):
    out = C.OUT2 / "stop_inventory" / f"{town}_approaches.csv"
    if out.exists():
        C.log("exists", out); return
    t0 = time.time()
    m = carla.Map(town, C.xodr(town).read_text())
    C.log(town, f"map parsed in {time.time() - t0:.0f} s")
    lms = m.get_all_landmarks_of_type("206")
    C.log(town, "STOP landmarks", len(lms))
    rows = []
    for lm in lms:
        base = lm.waypoint
        lanes = {}
        for lid in range(-8, 9):
            if lid == 0:
                continue
            try:
                wp = m.get_waypoint_xodr(lm.road_id, lid, lm.s)
            except RuntimeError:
                wp = None
            if wp is not None and wp.lane_type == carla.LaneType.Driving:
                lanes[lid] = wp
        for lid, wp in lanes.items():
            if wp.is_junction:
                # landmark referenced on a junction connector: the approach is the incoming road behind it
                jn, cur, d = wp.get_junction(), wp, 0.0
                while cur.is_junction and d <= CAP:
                    pv = cur.previous(STEP)
                    if not pv:
                        break
                    cur, d = pv[0], d + STEP
                if cur.is_junction:
                    continue
                a_end, entry, d = cur, wp, -d
            else:
                # landmark on an ordinary road: does this lane enter a junction within AHEAD m?
                cur, d, jn = wp, 0.0, None
                while d <= AHEAD:
                    nx = cur.next(STEP)
                    if not nx:
                        break
                    cur, d = nx[0], d + STEP
                    if cur.is_junction:
                        jn = cur.get_junction(); break
                if jn is None:
                    continue
                a_end, entry = wp, cur
            # backward from the last pre-junction point: junction-free approach
            pts, cur, free = [a_end], a_end, 0.0
            while free < CAP:
                b = cur.previous(STEP)
                if not b or b[0].is_junction:
                    break
                cur = b[0]; pts.append(cur); free += STEP
            bb = jn.bounding_box
            rows.append({"town": town, "landmark_id": lm.id, "road_id": lm.road_id, "lane_id": lid, "s": lm.s,
                         "on_connector": bool(wp.is_junction), "approach_road": a_end.road_id, "approach_lane": a_end.lane_id,
                         "approach_end_x": a_end.transform.location.x, "approach_end_y": a_end.transform.location.y,
                         "approach_end_z": a_end.transform.location.z, "approach_end_yaw": a_end.transform.rotation.yaw,
                         "lm_x": lm.transform.location.x, "lm_y": lm.transform.location.y, "lm_z": lm.transform.location.z,
                         "junction_id": jn.id, "junction_x": bb.location.x, "junction_y": bb.location.y,
                         "entry_x": entry.transform.location.x, "entry_y": entry.transform.location.y,
                         "dist_lm_to_entry_m": d, "approach_junction_free_m": free,
                         "marked_frac_approach": float(np.mean([marked(p) for p in pts])), "yaw_span_approach": yaw_span(pts),
                         "lane_width": wp.lane_width})
    out.parent.mkdir(parents=True, exist_ok=True)
    D = pd.DataFrame(rows)
    if len(D):   # several connectors / landmark references share one incoming lane: one row per (junction, approach lane)
        D = D.sort_values(["junction_id", "approach_road", "approach_lane", "landmark_id"]).drop_duplicates(
            ["junction_id", "approach_road", "approach_lane"]).reset_index(drop=True)
    D.to_csv(out, index=False)
    C.log(town, "controlled approaches", len(D), "junctions", D.junction_id.nunique() if len(D) else 0, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1])
