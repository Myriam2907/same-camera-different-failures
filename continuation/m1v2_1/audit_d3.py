"""Audit of r2 deviation D-3 (SG4b offline lane check). CPU only (OpenDRIVE via carla.Map, no server). Read-only on r2.
Writes STOP_OUT/d3_audit/: d3_code_diff.patch, pre_post.csv, positive_checks.csv, negative_control.csv, audit.json.

Checks
  1 wording : the frozen SG4b text (frozen_r2/diag_plan.json gates) - quoted verbatim.
  2 diff    : exact unified diff of analyze_r2_stop.py before/after D-3 (pre-D3 copy saved at patch time).
  3 pre/post: per-encounter class and SG4b before/after (analysis/stop_r2_encounters.preD3.csv vs current).
  4 independent positive checks (different method from D-3), per Town05/07 encounter:
      a construction - re-generate the approach from the matched STOP trigger with the r1/r2 GT procedure
        (RN.walk_back 70 m from the trigger waypoint) and measure every route pose's distance to it (route lies on the
        trigger lane chain if max <= 0.05 m);
      b heading      - route pose nearest the sign vs trigger-lane heading (<= 30 deg);
      c reverse walk - the road/lane of the route pose nearest the sign is among the non-junction road/lanes visited
        walking BACK from the trigger waypoint (previous(), 70 m).
  5 negative control: the D-3 function (and the pre-D3 function) applied to every OTHER STOP actor's trigger at the
    same junction (identity survey). A correct lane check must reject them all.
"""
import difflib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v21_common as V  # noqa: E402
import r2_common as C  # noqa: E402
import analyze_r2_stop as A  # noqa: E402  (current = post-D3, frozen sha)
import carla  # noqa: E402
from continuation.m1 import render as RN  # noqa: E402

PRE = Path("/tmp/analyze_r2_stop.before_D3.py")


def load_pre():
    spec = importlib.util.spec_from_file_location("analyze_r2_stop_preD3", PRE)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def yawdiff(a, b):
    d = abs(((a - b) + 180.0) % 360.0 - 180.0)
    return d


def main():
    out = V.STOP_OUT / "d3_audit"
    out.mkdir(parents=True, exist_ok=True)
    plan = C.read_json(C.FROZEN2 / "diag_plan.json")
    gate = plan["gates"]["SG4b_lane"]
    cur = V.R2CODE / "analyze_r2_stop.py"
    pre_txt, cur_txt = PRE.read_text().splitlines(keepends=True), cur.read_text().splitlines(keepends=True)
    diff = "".join(difflib.unified_diff(pre_txt, cur_txt, "analyze_r2_stop.py (pre-D3, post-D2)", "analyze_r2_stop.py (post-D3, frozen)"))
    (out / "d3_code_diff.patch").write_text(diff)
    # 3 pre/post
    P0 = pd.read_csv(C.AN2 / "stop_r2_encounters.preD3.csv")
    P1 = pd.read_csv(C.AN2 / "stop_r2_encounters.csv")
    pp = P0[["unit", "group", "class", "SG4b_lane", "failed", "counts_as_encounter"]].merge(
        P1[["unit", "class", "SG4b_lane", "failed", "counts_as_encounter"]], on="unit", suffixes=("_preD3", "_postD3"))
    pp["changed"] = (pp.class_preD3 != pp.class_postD3) | (pp.SG4b_lane_preD3.astype(str) != pp.SG4b_lane_postD3.astype(str))
    pp.to_csv(out / "pre_post.csv", index=False)
    # 4/5
    pre = load_pre()
    meta = {u["unit"]: u for u in C.read_json(A.SG / "stop_units_online.json")["units"]}
    surv = pd.read_csv(A.SG / "identity_survey_town05_07.csv")
    pos, neg = [], []
    maps = {}
    for u in plan["groups"]["P3"] + plan["groups"]["ALT"]:
        m = meta[u["unit"]]
        if u["town"] not in maps:
            maps[u["town"]] = carla.Map(u["town"], C.xodr(u["town"]).read_text())
        mp = maps[u["town"]]
        rp = (C.R1 / "frozen_r1/d2/routes" if u["group"] == "P3" else A.SG / "routes") / f"{u['unit']}_route.csv"
        R = pd.read_csv(rp)
        s = surv[(surv.unit == u["unit"]) & surv.matched].iloc[0]
        twp = mp.get_waypoint(carla.Location(x=float(s.trigger_x), y=float(s.trigger_y)), project_to_road=True, lane_type=carla.LaneType.Driving)
        wb = RN.walk_back(mp, twp, 70.0)
        P = np.array([[p.transform.location.x, p.transform.location.y] for p in wb])
        dmin = np.array([np.min(np.hypot(P[:, 0] - x, P[:, 1] - y)) for x, y in zip(R.x, R.y)])
        sx, sy = u["stop_xy"]
        k = int(np.argmin(np.hypot(R.x - sx, R.y - sy)))
        r0 = R.iloc[k]
        w0 = mp.get_waypoint(carla.Location(x=float(r0.x), y=float(r0.y), z=float(r0.z)), project_to_road=True, lane_type=carla.LaneType.Driving)
        back = {(p.road_id, p.lane_id) for p in wb if not p.is_junction}
        post_ok, seen = A.lane_check_offline(u, m)
        pre_ok, _ = pre.lane_check_offline(u, m)
        pos.append({"unit": u["unit"], "group": u["group"], "trigger_wp": tuple(m["trigger_wp"][:2]),
                    "trigger_wp_reproduced": (twp.road_id, twp.lane_id) == tuple(m["trigger_wp"][:2]),
                    "a_construction_max_dev_m": float(dmin.max()), "a_on_trigger_chain": bool(dmin.max() <= 0.05),
                    "b_heading_diff_deg": float(yawdiff(float(r0.yaw), twp.transform.rotation.yaw)),
                    "b_heading_ok": bool(yawdiff(float(r0.yaw), twp.transform.rotation.yaw) <= 30),
                    "c_nearest_pose_wp": (w0.road_id, w0.lane_id), "c_reverse_walk_ok": bool((w0.road_id, w0.lane_id) in back),
                    "nearest_pose_dist_to_sign_m": float(np.hypot(r0.x - sx, r0.y - sy)),
                    "SG4b_preD3_fn": pre_ok, "SG4b_postD3_fn": post_ok, "postD3_seen": seen})
        for o in surv[(surv.unit == u["unit"]) & ~surv.matched].itertuples():
            ow = mp.get_waypoint(carla.Location(x=float(o.trigger_x), y=float(o.trigger_y)), project_to_road=True, lane_type=carla.LaneType.Driving)
            mm = dict(m); mm["trigger_wp"] = [ow.road_id, ow.lane_id, bool(ow.is_junction)]
            same = (ow.road_id, ow.lane_id) == tuple(m["trigger_wp"][:2])
            neg.append({"unit": u["unit"], "other_actor": int(o.actor), "other_trigger_wp": (ow.road_id, ow.lane_id),
                        "other_trigger_dist_m": float(o.trigger_to_unit_trigger_m), "same_lane_as_true_trigger": same,
                        "postD3_accepts": A.lane_check_offline(u, mm)[0], "preD3_accepts": pre.lane_check_offline(u, mm)[0]})
    POS, NEG = pd.DataFrame(pos), pd.DataFrame(neg)
    POS.to_csv(out / "positive_checks.csv", index=False); NEG.to_csv(out / "negative_control.csv", index=False)
    distinct = NEG[~NEG.same_lane_as_true_trigger]
    res = {"utc": V.now(), "frozen_SG4b_text": gate,
           "diff_lines_changed": sum(1 for ln in diff.splitlines() if ln[:1] in "+-" and not ln.startswith(("+++", "---"))),
           "changed_encounters": pp[pp.changed][["unit", "class_preD3", "class_postD3", "SG4b_lane_preD3", "SG4b_lane_postD3"]].to_dict("records"),
           "positive": {"n": len(POS), "all_on_trigger_chain": bool(POS.a_on_trigger_chain.all()), "all_heading_ok": bool(POS.b_heading_ok.all()),
                        "all_reverse_walk_ok": bool(POS.c_reverse_walk_ok.all()), "postD3_pass": int(POS.SG4b_postD3_fn.sum()),
                        "preD3_pass": int(POS.SG4b_preD3_fn.sum()),
                        "postD3_agrees_with_independent": bool((POS.SG4b_postD3_fn == (POS.a_on_trigger_chain & POS.b_heading_ok & POS.c_reverse_walk_ok)).all())},
           "negative": {"n_other_triggers": len(NEG), "n_distinct_lane": len(distinct),
                        "postD3_false_accepts_distinct_lane": int(distinct.postD3_accepts.sum()),
                        "preD3_false_accepts_distinct_lane": int(distinct.preD3_accepts.sum()),
                        "n_same_lane_as_true_trigger": int(NEG.same_lane_as_true_trigger.sum())}}
    V.write_json(out / "audit.json", res)
    print(diff)
    print(POS.drop(columns=["postD3_seen"]).to_string(index=False))
    print(NEG.to_string(index=False))
    print(res)


if __name__ == "__main__":
    main()
