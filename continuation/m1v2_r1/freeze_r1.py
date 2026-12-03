"""r1 freeze (CPU, offline; env scdf-carla). Writes results_continuation/m1v2_r1/frozen_r1/ BEFORE any r1 rendering or
inference; refuses to overwrite. Records a sha256 manifest of the original pilot tree (read-only) so analysis can prove
it is unchanged. D1 offsets are seeded draws; D2 encounters are chosen by a fixed geometric rule from the offline
inventory (never from model outputs)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.home() / "Do_with_collected_data/scdf"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_common as C  # noqa: E402
import geom_r1 as GR  # noqa: E402

GATES = {
    "PG1r_freeze": "original pilot freeze unchanged (PG1 as before) AND r1 protocol frozen before any r1 render/inference AND "
                   "the original results_continuation/m1v2 tree is byte-identical (sha256 manifest) to the pre-r1 manifest",
    "PG2r_render_complete": "original PG2 result carried over; every r1 diagnostic batch present with the planned PNG count; "
                            "camera position error <= 1e-3 m vs the frozen frame",
    "PG3r_lane_render_reproducibility": "UNCHANGED G1 pixel rule (p95 over poses of mean |dGrey| A vs B <= 1e-3 at fog 0 and 60), "
                                        "applied to EVERY lane unit individually; no town is excluded a priori. A failing unit "
                                        "is excluded by rule (G1); the gate passes if every unit passes, and each failing unit "
                                        "is listed",
    "PG4r_lane_gt_consistency": "(a) every lane unit has eligible cells at 9 and 15 m (unchanged); (b) NEW, implemented: GT recomputed "
                                "from the frozen route CSVs with the frozen gt_table code equals lane_gt.csv (max |d| <= 1e-6 px, "
                                "identical eligibility); (c) curve-aware width: GT left/right image points back-projected to the "
                                "plane z = z(GT centre crossing); perpendicular width to the route centreline / lane width within "
                                "0.5-1.5 (UNCHANGED bounds) for every eligible cell. The original row-chord ratio is reported "
                                "alongside, as is the share of cells within 0.95-1.05 (diagnostic only)",
    "PG5r_lane_label_stability": "UNCHANGED rule (0 flips, or <= 1 if >= 100 eligible cells), every lane unit individually, "
                                 "frozen labels; flips under the curve-aware label reported alongside",
    "PG6r_lane_model_sanity": "frozen lane_eval GATE, ALL thresholds UNCHANGED (availability >= 0.90, centre MAE < trivial x=640 MAE, "
                              "|bias| <= 10 % GT width, corr(left), corr(right) > 0, straddle >= 0.95, width MAE <= 15 %, width CV "
                              "<= 0.10), evaluated on independent OFFSET-POSE renders (D1) of the straight unit, 9 m row, clear, "
                              "all 3 models. Rationale: on centreline poses GT is constant at x = 640 (std 1.6e-4 px), so the "
                              "trivial-baseline and correlation criteria are undefined, not failed. D1 curve unit informational",
    "PG7r_positivity": "informational: model-free GT-B3 (GT boundaries at the 9/15 m rows extrapolated linearly in row to 25 m) "
                       "corridor-correct share at 25 m on clear curve units; model-based B3 (original PG7) reported alongside",
    "PG8r_stop_gt_quality": "UNCHANGED pooled rule AND per encounter: median semantic coverage >= 0.2, >= 90 % of eligible boxes "
                            "with coverage > 0, ego sign <= 5 m from the matched STOP actor",
    "PG9r_inference": "UNCHANGED (all 5 models, two passes byte-identical) AND D1 lane inference two passes byte-identical",
    "SG1_stop_pixel": "NEW, per STOP encounter: SG1g = p95 over eligible poses of whole-frame mean |dGrey| (A vs B) <= 1e-3 at fog 0 "
                      "and 60 (= G1 rule); SG1r = same statistic inside the ego-sign ROI (projected ego box scaled x2 about its "
                      "centre, at least 32 x 32 px, clipped to the image) <= 1e-3 at fog 0 and 60",
    "SG2_stop_label_stability": "NEW, per encounter x detector (YOLO, RF-DETR) x fog (0, 60) x operating point (original, fpb_0.05): "
                                "A-vs-B flips of the per-pose miss label AND of the per-pose spurious label each 0, or <= 1 if "
                                ">= 100 eligible poses (same G1 rule as lanes)",
    "SG3_stop_gt": "NEW, per encounter: PG8r per-encounter criteria",
    "STOP_encounter_class": "PRIMARY = SG1g AND SG2 AND SG3; ROI_ONLY = SG1r AND SG2 AND SG3 but NOT SG1g -> reported only in a "
                            "pre-declared render-unstable sensitivity analysis, never pooled with PRIMARY; EXCLUDED otherwise "
                            "(published). Every encounter (incl. Town07) is classified individually; no town excluded a priori. "
                            "D2 encounters get a provisional pixel class (SG1g/SG1r + SG3 only); SG2 is applied blind in the full run",
}
LABEL_AUDIT = {
    "frozen_label": "err_row = |(L+R)/2 - gt_x| * m_per_px (along the image row); valid = row width 0.5-1.5 x GT row width and "
                    "L < gt_x < R; fail = NOT(available AND valid AND err <= 0.30 m)",
    "curve_aware_label": "predicted L and R image points back-projected to the plane z = z(GT crossing); err_perp = |mean signed "
                         "perpendicular offset of L and R from the route centreline|; valid_perp = perpendicular width 0.5-1.5 x "
                         "lane width and lateral(L) < 0 < lateral(R); same 0.30 m threshold",
    "use_in_r1": "audit only (flip counts, per unit/target/heading); the label for the full run is decided in the r1 report and "
                 "frozen in the full-run protocol, never chosen from evaluation-route outcomes",
}
ROUTE_POLICY = {
    "inputs": "offline OpenDRIVE GT geometry of inventory routes (no rendering, no model outputs) + pilot units (excluded from "
              "evaluation) for calibration only",
    "rows": "per-pose GT rows: for each pose and target, the integer image row nearest the projection of the first centreline "
            "point at camera range = target (replaces fixed per-route rows, which lose E4 on curves/hills); model x is read "
            "at that row from each model's lane curve",
    "R1_far_coverage": "eligible (E1-E4) on >= 80 % of poses at each of 9, 15, 21, 25 m; 30/35 m shares reported (secondary rows)",
    "R2_positivity_curve_tiers": "model-free GT-B3 fails (|err| > 0.30 m or invalid) at 25 m on >= 50 % of eligible poses",
    "R3_floor_guard": "median |heading_rel| at the 25 m crossing <= H_max, H_max = the upper edge of the largest 10-deg bin up to which "
                      "pooled clear-weather (fog 0, session A) 25 m correctness on PILOT units is >= 50 % for >= 2 of 3 models "
                      "(curve-aware label); computed in r1 from pilot data only, reported with its n",
    "R4_junction_tier": "junction-approach routes: R1 at 9 and 15 m only (far targets fall in the junction by design)",
}


def d2_encounters():
    A = pd.read_csv(C.REPO / "results_continuation/m1v2_design/inventory/stop_approaches_v2.csv")
    st = pd.read_csv(C.REPO / "results_continuation/m1_inventory/stops/stop_inventory_all_towns.csv")
    A = A.merge(st[["town", "stop_id", "x", "y"]], on=["town", "stop_id"])
    pilot = {2062, 169}
    A = A[~A.dev_junction & ~A.junction_id.isin(pilot)]
    out = []
    for (town, j), g in A.groupby(["town", "junction_id"]):
        r = g.sort_values(["approach_junction_free_m", "marked_frac_approach", "stop_id"], ascending=[False, False, True]).iloc[0]
        out.append({"unit": f"D2_{town}_j{int(j)}", "kind": "stop", "town": town, "junction_id": int(j), "stop_id": int(r.stop_id),
                    "stop_xy": [float(r.x), float(r.y)], "offline_free_approach_m": float(r.approach_junction_free_m),
                    "offline_marked_frac": float(r.marked_frac_approach)})
    return out


def main():
    if C.FROZEN.exists():
        raise SystemExit("frozen_r1 exists")
    C.FROZEN.mkdir(parents=True)
    C.write_json(C.FROZEN / "orig_manifest_before.json", C.tree_manifest(C.ORIG))
    P = C.read_json(C.ORIG_FROZEN / "protocol_pilot.json")
    rng = np.random.default_rng(C.SEED)
    fr_rows, gt_rows = [], []
    for u in [x for x in P["lane_units"] if x["unit"] in C.D1_UNITS]:
        route = pd.read_csv(C.ORIG_FROZEN / "routes" / f"{u['unit']}_route.csv")
        inv = {y: int(t) for t, y in u["rows"].items()}
        for k in C.LANE_POSES:
            lat, dy = float(rng.uniform(-C.D1_LAT_M, C.D1_LAT_M)), float(rng.uniform(-C.D1_YAW_DEG, C.D1_YAW_DEG))
            f = GR.pose_frame(route.iloc[k], lat, dy)
            fr_rows.append({"unit": u["unit"], "pose": k, "lat_m": lat, "dyaw_deg": dy, **f})
            for g in GR.gt_for_frame(route, k, f, list(u["rows"].values())):
                t = inv[g["row_y"]]
                gt_rows.append({"unit": u["unit"], "pose": k, "target_m": t, **g, "eligible": GR.eligible(g, t)})
    pd.DataFrame(fr_rows).to_csv(C.FROZEN / "d1_frames.csv", index=False)
    pd.DataFrame(gt_rows).to_csv(C.FROZEN / "d1_lane_gt.csv", index=False)
    d2 = d2_encounters()
    here = Path(__file__).resolve().parent
    proto = {
        "frozen_utc": C.now(), "version": "r1",
        "status": "M1 v2 PILOT REMEDIATION r1 (diagnostic; not the evaluation). The original pilot (results_continuation/m1v2, "
                  "verdict NO-GO) is preserved unchanged and remains the record.",
        "original_record": "original gates and failures stay as recorded in results_continuation/m1v2/analysis/pilot_gates.json",
        "original_protocol_sha256": C.sha(C.ORIG_FROZEN / "protocol_pilot.json"),
        "original_pilot_gates_sha256": C.sha(C.ORIG / "analysis/pilot_gates.json"),
        "seed": C.SEED,
        "revised_gates": GATES, "label_audit": LABEL_AUDIT, "route_selection_policy_proposal": ROUTE_POLICY,
        "diagnostics": {
            "D1_offset_pose_lane": {"units": C.D1_UNITS, "poses": "original LANE_POSES (50)", "lateral_m": f"U(-{C.D1_LAT_M}, {C.D1_LAT_M})",
                                    "yaw_deg": f"U(-{C.D1_YAW_DEG}, {C.D1_YAW_DEG})", "fog": [0], "session": ["A"],
                                    "render": "frozen P1 run_batch", "inference": "UFLD/CLRNet/LaneATT frozen wrappers, CPU, 2 passes",
                                    "renders": 100, "purpose": "PG6r only"},
            "D2_stop_pixel_screen": {"encounters": d2, "selection": "per non-development, non-pilot junction: the STOP approach with "
                                     "the longest offline junction-free approach, then highest marked fraction, then lowest stop_id",
                                     "gt": "same online procedure as the pilot stop_gt stage (ego box, other signs, eligibility)",
                                     "poses": f"{C.D2_POSES} evenly spaced (index linspace) over eligible poses", "fogs": C.D2_FOGS,
                                     "sessions": ["A", "B"], "semantic": "session A fog 0",
                                     "outputs": "SG1g/SG1r and SG3 coverage only. NO detector inference on D2 (these junctions are "
                                                "STOP evaluation encounters; SG2 is applied blind in the full run)",
                                     "renders_max": len(d2) * C.D2_POSES * 5}},
        "gpu_policy": "CARLA starts only on a GPU idle for 3 consecutive checks 20 s apart (util < 10 %, > 20 GB free); waits otherwise; "
                      "other users' processes are never touched",
        "code_sha256": {p.name: C.sha(p) for p in sorted(here.iterdir()) if p.suffix in (".py", ".sh")},
    }
    C.write_json(C.FROZEN / "protocol_r1.json", proto)
    C.write_json(C.FROZEN / "frozen_sha256.json", {p.name: C.sha(p) for p in sorted(C.FROZEN.glob("*")) if p.is_file()})
    C.log("frozen r1:", len(fr_rows), "D1 frames;", len(d2), "D2 encounters:", [e["unit"] for e in d2])


if __name__ == "__main__":
    main()
