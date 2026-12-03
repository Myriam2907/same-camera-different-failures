"""r2 diagnostic plan (CPU). Freezes, BEFORE any r2 render, the encounter list, the selection rules and the new STOP gate
thresholds. Refuses to overwrite. Output: OUT2/frozen_r2/diag_plan.json (+ sha256 of code and inputs).

Encounter groups (pixel / segmentation / geometry only - no detector or lane model is run in r2):
  P3  : the 3 r1 PROVISIONAL_ROI_ONLY encounters, r1-frozen D2 routes and poses reused, ALL 7 fog levels, 2 sessions, seg in
        both sessions (stronger reproducibility + annotation + visibility checks).
  ALT : junction-level fallback for the 4 r1-EXCLUDED Town05/07 evaluation junctions: remaining physical approaches with
        >= 25 m junction-free approach, in the r1 order (longest free approach, highest marked fraction, lowest stop_id).
        At most ONE encounter per junction may enter any protocol (the first passing in this order); others are not
        added - no sample inflation.
  LM  : large-map feasibility sample (Town15, Town12, Town13; never used before in this project). Candidate junction =
        has an approach with >= 40 m junction-free, yaw span <= 30 deg, lane width 2.5-4.0 m. Approach per junction by
        the r1 order (landmark id as tie-break). Spatial independence: greedy in seeded random junction order, junction
        centres >= 150 m apart. Sample: all Town15 candidates, first 6 of Town12 and of Town13 in the seeded order; fog 0 only
        (feasibility pass-rate estimate; large maps render ~10x slower per tick - the protocol G1 would also test fog 60).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_common as C  # noqa: E402

LM_N = {"Town15": None, "Town12": 6, "Town13": 6}
LM_SEP_M = 150.0
ALT_MIN_FREE_M = 25.0

GATES = {
    "SG1g": "global p95 over poses of mean |dGrey| <= 1e-3 (per fog, every fog rendered) - informational for STOP (r1)",
    "SG1r": "ego-box ROI (x2, min 32 px) p95 over poses of mean |dGrey| <= 1e-3 in EVERY rendered fog",
    "SG1s": "segmentation tags identical between sessions in >= 99.5 % of ROI pixels at >= 95 % of poses",
    "SG3": "ego sign box <= 5 m from the STOP actor; coverage median >= 0.2 and > 0 at >= 90 % of poses (r1)",
    "SG4a_identity": "matched STOP actor's TRIGGER within 1.0 m of the encounter's inventory trigger (Town05/07) or trigger waypoint on the approach lane within 25 m of the approach end (large maps)",
    "SG4b_lane": "trigger waypoint road/lane == route's last pre-junction road/lane (sign governs the ego lane)",
    "SG4c_face": "median over poses <= 30 m (fog 0, session A) of the red fraction of TrafficSign-tagged pixels in the GT box >= 0.20 (HSV H<=10 or >=170, S>=100, V>=50; front face of a STOP sign is red, the back is grey)",
    "SG4d_align": "median over poses of (TrafficSign-tagged px inside the GT box) / (TrafficSign-tagged px inside the x2 ROI) >= 0.5 (box sits on the visible sign)",
    "SG4e_face_geometry": "informational: angle between the sign box's thin axis and the approach heading at the stop line (0 = facing along the road)",
    "SG5_visibility": "pose visible = >= 20 TrafficSign-tagged px inside the GT box and box height >= 8 px; >= 80 % of selected poses visible",
    "classes": "PRIMARY = SG1g+SG1r+SG1s+SG3+SG4+SG5 (SG2 deferred, blind); ROI_ONLY = all except SG1g; EXCLUDED otherwise",
    "LANE_G1": "per route and fog (0, 60): p95 over 20 poses of mean |dGrey| between fresh sessions A and B <= 1e-3 in both fogs; failing evaluation routes replaced by same-tier reserves in rank order (pass G1, town cap, >= 60 m from the final set)",
}


def order(df, free="approach_junction_free_m", mk="marked_frac_approach", tie="stop_id"):
    return df.sort_values([free, mk, tie], ascending=[False, False, True])


def main():
    out = C.FROZEN2 / "diag_plan.json"
    if out.exists():
        raise SystemExit("diag plan already frozen")
    r1g = json.loads((C.R1 / "analysis/gates_r1.json").read_text())["gates"]["STOP_SG_pilot_and_D2"]["encounters"]
    r1m = {u["unit"]: u for u in json.loads((C.R1 / "frozen_r1/d2/stop_units_online.json").read_text())["units"]}
    P3 = [{"unit": e["encounter"], "group": "P3", "town": r1m[e["encounter"]]["town"], "junction_id": r1m[e["encounter"]]["junction_id"],
           "stop_id": r1m[e["encounter"]]["stop_id"], "stop_xy": r1m[e["encounter"]]["stop_xy"], "gt_source": "r1 frozen D2",
           "fogs": C.STOP_FOGS_FULL} for e in r1g if e["class"] == "PROVISIONAL_ROI_ONLY"]
    excl = [r1m[e["encounter"]] for e in r1g if e["source"].startswith("D2") and e["class"] == "EXCLUDED"]
    A = pd.read_csv(C.INV / "stop_approaches_v2.csv")
    ALT = []
    for u in excl:
        g = order(A[(A.town == u["town"]) & (A.junction_id == u["junction_id"]) & (A.approach_junction_free_m >= ALT_MIN_FREE_M)])
        rank = 0
        inv = pd.read_csv(C.REPO / "results_continuation/m1_inventory/stops/stop_inventory_all_towns.csv")
        for r in g.itertuples():
            if int(r.stop_id) == int(u["stop_id"]):
                continue
            rank += 1
            s = inv[(inv.town == r.town) & (inv.stop_id == r.stop_id)].iloc[0]
            ALT.append({"unit": f"ALT_{r.town}_j{r.junction_id}_s{r.stop_id}", "group": "ALT", "town": r.town, "junction_id": int(r.junction_id),
                        "stop_id": int(r.stop_id), "stop_xy": [float(s.x), float(s.y)], "fallback_rank": rank,
                        "replaces": u["unit"], "offline_free_approach_m": float(r.approach_junction_free_m), "gt_source": "r2 online",
                        "fogs": [0, 60]})
    LM, lm_pool = [], {}
    rng = np.random.default_rng(C.SEED)
    for town, n in LM_N.items():
        D = pd.read_csv(C.OUT2 / "stop_inventory" / f"{town}_approaches.csv")
        ok = D[(D.approach_junction_free_m >= 40) & (D.yaw_span_approach <= 30) & D.lane_width.between(2.5, 4.0)]
        best = order(ok, tie="landmark_id").groupby("junction_id", sort=False).head(1)
        jids = sorted(best.junction_id.unique())
        perm = [jids[i] for i in rng.permutation(len(jids))]
        chosen = []
        for j in perm:
            r = best[best.junction_id == j].iloc[0]
            if all(np.hypot(r.junction_x - c.junction_x, r.junction_y - c.junction_y) >= LM_SEP_M for c in chosen):
                chosen.append(r)
        lm_pool[town] = {"approaches": int(len(D)), "junctions": int(D.junction_id.nunique()), "candidate_junctions": int(len(jids)),
                         "independent_candidates_150m": int(len(chosen))}
        for r in chosen[: (n or len(chosen))]:
            LM.append({"unit": f"LM_{town}_j{int(r.junction_id)}", "group": "LM", "town": town, "junction_id": int(r.junction_id),
                       "landmark_id": int(r.landmark_id), "approach_road": int(r.approach_road), "approach_lane": int(r.approach_lane),
                       "approach_end_xyz": [float(r.approach_end_x), float(r.approach_end_y), float(r.approach_end_z)],
                       "approach_end_yaw": float(r.approach_end_yaw), "offline_free_approach_m": float(r.approach_junction_free_m),
                       "marked_frac": float(r.marked_frac_approach), "yaw_span": float(r.yaw_span_approach), "gt_source": "r2 online",
                       "fogs": [0]})
    code = {p.name: C.sha(p) for p in sorted(Path(__file__).resolve().parent.glob("*.py"))}
    code["run_r2.sh"] = C.sha(Path(__file__).resolve().parent / "run_r2.sh")
    plan = {"utc": C.now(), "seed": C.SEED, "purpose": "r2 diagnostic (pixel/seg/geometry only); not the full experiment",
            "lane_g1_screen": "all evaluation, reserve and calibration routes of lane_design/selection.csv; 20 poses (summary.json g1_poses); fog 0/60; sessions A/B",
            "groups": {"P3": P3, "ALT": ALT, "LM": LM}, "lm_pool": lm_pool, "gates": GATES,
            "rules": {"ALT_MIN_FREE_M": ALT_MIN_FREE_M, "LM_SEP_M": LM_SEP_M, "LM_N": LM_N, "poses_per_encounter": C.D3_POSES,
                      "pose_rule": "evenly spaced (index linspace) over eligible poses, 8-60 m (r1 D2 rule)",
                      "sessions": "A and B, fresh CARLA servers, opposite GPUs when both idle", "rig": "frozen P1 rig + role_name=hero (tile streaming); seg camera in both sessions"},
            "inputs": {"r1_gates": C.sha(C.R1 / "analysis/gates_r1.json"), "r1_d2_units": C.sha(C.R1 / "frozen_r1/d2/stop_units_online.json"),
                       "stop_approaches_v2": C.sha(C.INV / "stop_approaches_v2.csv"),
                       **{f"inv_{t}": C.sha(C.OUT2 / "stop_inventory" / f"{t}_approaches.csv") for t in LM_N},
                       "lane_selection": C.sha(C.OUT2 / "lane_design/selection.csv"), "lane_summary": C.sha(C.OUT2 / "lane_design/summary.json"),
                       "route_recovery": C.sha(C.AN2 / "route_recovery.csv")},
            "code_sha256": code}
    C.FROZEN2.mkdir(parents=True, exist_ok=True)
    C.write_json(out, plan)
    C.log("plan frozen:", {k: len(v) for k, v in plan["groups"].items()}, lm_pool)


if __name__ == "__main__":
    main()
