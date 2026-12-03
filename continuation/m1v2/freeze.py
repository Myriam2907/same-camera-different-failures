"""M1 v2 pilot freeze (CPU, offline OpenDRIVE map; env scdf-carla). Writes results_continuation/m1v2/frozen/ (refuses
to overwrite). Pilot units are drawn by seed from the offline inventory, never from model results, and are EXCLUDED
from the later evaluation draw."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.home() / "Do_with_collected_data/scdf"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import carla  # noqa: E402

import m1v2_common as CM  # noqa: E402
from continuation.m1 import lane_pilot as LP  # noqa: E402  (route_points, gt_for_pose; frozen v1 code)
from continuation.m1lane import pipeline as PL  # noqa: E402  (gt_table eligibility rule E1-E4; frozen v1 code)

INV = CM.REPO / "results_continuation/m1v2_design/inventory"
PILOT_LANE = [("straight", "Town06"), ("curve", "Town04"), ("strong_curve", "Town05"), ("junction_approach", "Town03"),
              ("curve", "Town07")]


def fixed_rows(route, n):
    cand = list(range(370, 530))
    rng_ = np.array([[g.get("camera_range_m", np.nan) for g in LP.gt_for_pose(route, k, cand)] for k in range(0, n, 6)])
    med = np.nanmedian(rng_, axis=0)
    rows = {t: int(cand[int(np.nanargmin(np.abs(med - t)))]) for t in CM.TARGETS}
    return rows, {t: float(med[cand.index(y)]) for t, y in rows.items()}


def main():
    if CM.FROZEN.exists():
        raise SystemExit("frozen exists")
    (CM.FROZEN / "routes").mkdir(parents=True)
    rng = np.random.default_rng(CM.SEED)
    S = pd.read_csv(INV / "lane_routes_selected_v2.csv")
    lane_units, gts = [], []
    for tier, town in PILOT_LANE:
        pool = S[(S.tier == tier) & (S.town == town)]
        pool = pool[~pool.near_m1v1_route] if (~pool.near_m1v1_route).any() else pool
        r = pool.iloc[int(rng.integers(len(pool)))]
        uid = f"P_{tier}_{town}"
        m = carla.Map(town, (CM.XODR / f"{town}.xodr").read_text())
        route = LP.route_points(m, float(r.x), float(r.y), int(r.road_id), int(r.lane_id))
        route.to_csv(CM.FROZEN / "routes" / f"{uid}_route.csv", index=False)
        rows, rng_med = fixed_rows(route, 100)
        g = pd.DataFrame(PL.gt_table(LP, route, rows, 100, uid, town))
        g = g[g.pose.isin(CM.LANE_POSES)]
        gts.append(g)
        lane_units.append({"unit": uid, "kind": "lane", "tier": tier, "town": town, "road_id": int(r.road_id), "lane_id": int(r.lane_id),
                           "x": float(r.x), "y": float(r.y), "yaw_span_95m": float(r.yaw_span), "rows": rows, "row_median_range_m": rng_med,
                           "eligible_cells": int(g.eligible.sum()), "route_csv_sha256": CM.sha(CM.FROZEN / "routes" / f"{uid}_route.csv")})
        print(uid, "eligible by target:", g.groupby("target_m").eligible.sum().to_dict(), flush=True)
    G = pd.concat(gts)
    G.to_csv(CM.FROZEN / "lane_gt.csv", index=False)
    A = pd.read_csv(INV / "stop_approaches_v2.csv")
    st = pd.read_csv(CM.REPO / "results_continuation/m1_inventory/stops/stop_inventory_all_towns.csv")
    A = A.merge(st[["town", "stop_id", "x", "y"]], on=["town", "stop_id"])
    stop_units = []
    for town in ("Town05", "Town07"):
        pool = A[(A.town == town) & (A.approach_junction_free_m >= 40) & ~A.dev_junction]
        j = sorted(pool.junction_id.unique())[int(rng.integers(pool.junction_id.nunique()))]
        r = pool[pool.junction_id == j].iloc[0]
        stop_units.append({"unit": f"S_{town}_j{j}", "kind": "stop", "town": town, "junction_id": int(j), "stop_xy": [float(r.x), float(r.y)],
                           "offline_free_approach_m": float(r.approach_junction_free_m)})
    protocol = {
        "frozen_utc": CM.now(), "status": "M1 v2 VALIDATION PILOT (not the evaluation); pilot units excluded from the evaluation draw",
        "seed": CM.SEED, "lane_units": lane_units, "stop_units": stop_units,
        "render": {"protocol": "M1 P1 via continuation/m1/lane_pilot.run_batch (settle 60, warmup 60, wind 0, fixed_delta 0.05, histogram exposure)",
                   "lane_fogs": CM.LANE_FOGS, "stop_fogs": CM.STOP_FOGS, "lane_poses": CM.LANE_POSES,
                   "sessions": "A and B = fresh CARLA servers; opposite GPUs when two GPUs are idle, otherwise the same GPU (deviation recorded)",
                   "semantic": "session A, fog 0, STOP units: semantic segmentation camera with identical intrinsics/mount"},
        "lane_gt": "v1 gt_for_pose (route centreline +/- half lane width) and v1 eligibility E1-E4 (pipeline.gt_table); targets " + str(CM.TARGETS),
        "stop_gt": {"ego_sign": "TrafficSigns level bounding box nearest the matched STOP actor (<= 5 m; original collector rule), 8 corners "
                                "projected with lane_eval.geometry (same camera model as lane GT)",
                    "eligible": "all 8 corners in front of camera, box inside image and not touching the border (STOP v2 rule), range 8-60 m",
                    "ego_irrelevant_signs": "every other TrafficSigns level box within 80 m, projected the same way",
                    "occlusion_check": "fraction of the projected ego box covered by TrafficSigns semantic pixels (session A, fog 0)",
                    "labels": "miss = no accepted box with IoU >= 0.5 to the ego box; spurious = accepted box IoU < 0.1 to ego box; "
                              "spurious_signage if that box has IoU >= 0.1 with an ego-irrelevant sign box, else spurious_background"},
        "models": {"lane": ["UFLD-v2 (L1 decode, culane_res18, SHA 9566...f967)", "CLRNet R18 (protocol lane_baselines/clrnet, ckpt 042f0a1e...)",
                            "LaneATT R18 (protocol lane_baselines/laneatt, ckpt fada2fde...)"],
                   "stop": ["YOLO26s (yolo26s.pt; imgsz 1280, conf 0.001, iou 0.7, class 11, max_det 50)",
                            "RF-DETR-L (rfdetr 1.12.1, rf-detr-large-2026.pth, resolution 704, threshold 0.001)"],
                   "stop_thresholds_frozen_from_dev": CM.THR, "no retraining or tuning": True},
        "pilot_gates": {
            "PG1_freeze": "protocol + route/GT hashes written before any rendering or inference",
            "PG2_render_complete": "all planned batches present, PNG count/decoding, camera pose error <= 1e-3 m",
            "PG3_render_reproducibility": "per lane unit: p95 over poses of mean |dGrey| (sessions A vs B) <= 1e-3 at fog 0 and 60 (= G1 pixel rule)",
            "PG4_lane_gt_consistency": "every lane unit has eligible cells at 9 and 15 m; GT width within 0.5-1.5x lane_width/m_per_px; GT recomputation identical",
            "PG5_label_stability": "per lane unit and model: label flips A vs B <= G1 rule (0, or <= 1 if >= 100 eligible cells)",
            "PG6_lane_model_sanity": "frozen lane_eval clear-weather GATE passes for all 3 models on the straight unit (9 m row)",
            "PG7_positivity": "B3 near-continuation corridor-correct <= 50 % at 25 m on clear curve units (G5); informational in the pilot",
            "PG8_stop_gt_quality": "median semantic coverage of eligible ego boxes >= 0.2 and >= 90 % of eligible boxes with coverage > 0; "
                                   "YOLO or RF-DETR best IoU >= 0.5 on >= 80 % of clear eligible frames at 10-30 m",
            "PG9_inference": "all 5 models run on pilot renders; two passes byte-identical"},
        "full_run_stopping_rules": "as M1V2_DESIGN.md section 2 (G1-G7)",
        "code_sha256": {p.name: CM.sha(p) for p in sorted(Path(__file__).resolve().parent.glob("*.py"))}}
    CM.write_json(CM.FROZEN / "protocol_pilot.json", protocol)
    CM.write_json(CM.FROZEN / "lane_gt_sha256.json", {"lane_gt.csv": CM.sha(CM.FROZEN / "lane_gt.csv")})
    print(json.dumps({"lane": [u["unit"] for u in lane_units], "stop": [u["unit"] for u in stop_units]}, indent=1))


if __name__ == "__main__":
    main()
