"""r2 lane design (CPU, geometry only - no model output is read). Builds the M1 v2.1-Lane route lists from the actual
inventory: r1 geometry (inventory_route_geometry.csv) + the 9 recovered routes (route_recovery.csv).

Rules (fixed here, before any evaluation render):
  R0  not a pilot unit; not within 60 m of an M1 v1 frozen route (v1 outcomes were inspected post hoc) - except the straight
      control tier, where 25 of 27 routes overlap v1 (allowed, flagged; ceiling control only).
  R1  per-pose-row eligibility >= 0.8 at 9, 15, 21, 25 m (junction approach: 9 and 15 m)            [r1, unchanged]
  R2  curve / strong curve: model-free near-continuation GT-B3 fails at 25 m on >= 50 % of poses   [r1, unchanged]
  R3  (r1 heading cap) is NOT a selection rule in r2: the 25 m |heading| <= 10 deg band is a preregistered analysis stratum.
  R4  tier targets and per-town caps (below); independence: route polylines >= 60 m apart ACROSS tiers (inventory
      independence was within tier only).
Order: tiers in priority curve (primary), strong_curve, junction_approach, mild_curve, straight (controls last); within a tier a seeded permutation;
greedy accept while town cap and 60 m separation hold; the rest of the permutation (rules satisfied) is the ordered
reserve list used only to replace routes that fail the G1 stability screen (same tier, same rule order).
Calibration: up to 4 routes from straight/mild (v1-overlap allowed), <= 2 per town, >= 60 m from every evaluation route.
Outputs: OUT2/lane_design/{route_pool.csv, selection.csv, polylines.csv.gz, summary.json}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_common as C  # noqa: E402
import carla  # noqa: E402
import recover_routes_r2 as RR  # noqa: E402

TARGET = {"curve": (12, 4), "strong_curve": (6, 2), "junction_approach": (6, 2), "mild_curve": (4, 2), "straight": (4, 2)}
PRIORITY = ["curve", "strong_curve", "junction_approach", "mild_curve", "straight"]   # by scientific role: primary first
SEP_M, N_CAL = 60.0, 4


_WPS = {}


def polyline(m, r):
    if r.town not in _WPS:
        _WPS[r.town] = m.generate_waypoints(5.0)
    cand = [w for w in _WPS[r.town] if w.road_id == int(r.road_id) and w.lane_id == int(r.lane_id)
            and np.hypot(w.transform.location.x - r.x, w.transform.location.y - r.y) < 0.01]
    if len(cand) != 1:
        return None
    rt = RR.route_from_wp(cand[0])
    ROUTES[r.route] = rt
    return rt[["x", "y"]].to_numpy(float)


ROUTES = {}
G1_POSES = [C.C1.LANE_POSES[int(i)] for i in np.unique(np.linspace(0, len(C.C1.LANE_POSES) - 1, 20).round())]   # 20 of the 50 lane poses


def mind(a, b):
    return float(np.min(np.hypot(*(a[:, None, :] - b[None, ::4, :]).transpose(2, 0, 1))))


def main():
    out = C.OUT2 / "lane_design"
    out.mkdir(parents=True, exist_ok=True)
    G = pd.read_csv(C.R1 / "analysis/audit/inventory_route_geometry.csv")
    G = G[G["error"].isna()].copy()
    R = pd.read_csv(C.AN2 / "route_recovery.csv")
    R = R[R.recovered].copy()
    inv = pd.read_csv(C.INV / "lane_routes_selected_v2.csv").reset_index(drop=True)
    R["near_m1v1_route"] = [bool(inv.iloc[int(x[1:4])].near_m1v1_route) for x in R.route]
    R["is_pilot_unit"] = False
    R["recovered_r2"] = True
    G["recovered_r2"] = False
    cols = ["route", "town", "tier", "road_id", "lane_id", "x", "y", "near_m1v1_route", "is_pilot_unit", "recovered_r2",
            "elig_9", "elig_15", "elig_21", "elig_25", "elig_30", "elig_35", "abs_heading25_median", "gt_b3_fail_perp_share"]
    S = pd.concat([G[cols], R[cols]], ignore_index=True)
    # band share from cells (25 m, eligible): fraction with |heading| <= 10 deg (analysis stratum, not a rule)
    cells = pd.concat([pd.read_csv(C.R1 / "analysis/audit/inventory_route_cells.csv.gz"), pd.read_csv(C.AN2 / "recovered_route_cells.csv.gz")])
    cid = "unit" if "unit" in cells.columns else "route"
    c25 = cells[(cells.target_m == 25) & (cells.eligible == 1)]
    band = c25.groupby(cid).heading_rel_deg.apply(lambda s: float((s.abs() <= 10).mean()))
    S["band_le10_share_25m"] = S.route.map(band)
    cf = cells[(cells.eligible == 1) & cells.target_m.isin([21, 25, 30])]
    S["inband_far_cells_21_30"] = S.route.map(cf.assign(ib=cf.heading_rel_deg.abs() <= 10).groupby(cid).ib.sum()).fillna(0).astype(int)
    S["outband_far_cells_21_30"] = S.route.map(cf.assign(ob=cf.heading_rel_deg.abs() > 10).groupby(cid).ob.sum()).fillna(0).astype(int)
    S["disc_cells_25"] = S.route.map(c25.assign(d=(c25.heading_rel_deg.abs() <= 10) & (c25.b3_fail_perp == 1)).groupby(cid).d.sum()).fillna(0).astype(int)
    S["R0"] = ~S.is_pilot_unit.astype(bool) & ((~S.near_m1v1_route.astype(bool)) | (S.tier == "straight"))
    S["R1"] = np.where(S.tier == "junction_approach", (S[["elig_9", "elig_15"]] >= 0.8).all(axis=1),
                       (S[["elig_9", "elig_15", "elig_21", "elig_25"]] >= 0.8).all(axis=1))
    S["R2"] = np.where(S.tier.isin(["curve", "strong_curve"]), S.gt_b3_fail_perp_share >= 0.5, True)
    S["rules_ok"] = S.R0 & S.R1 & S.R2
    maps, poly = {}, {}
    for r in S[S.rules_ok | (S.tier.isin(["straight", "mild_curve"]) & S.R1)].itertuples():
        if r.town not in maps:
            maps[r.town] = carla.Map(r.town, C.xodr(r.town).read_text())
        p = polyline(maps[r.town], r)
        if p is not None:
            poly[r.route] = p
    S["polyline_ok"] = S.route.isin(poly.keys())
    rng = np.random.default_rng(C.SEED)
    S["perm"] = np.nan
    chosen, sel = [], []
    for tier in PRIORITY:
        tgt, cap = TARGET[tier]
        pool = S[(S.tier == tier) & S.rules_ok & S.polyline_ok]
        order = list(pool.route.to_numpy()[rng.permutation(len(pool))])
        n, towns, rank_res = 0, {}, 0
        for k, rid in enumerate(order):
            row = pool[pool.route == rid].iloc[0]
            far = all(mind(poly[rid], poly[c]) >= SEP_M for c in chosen)
            if n < tgt and towns.get(row.town, 0) < cap and far:
                chosen.append(rid); towns[row.town] = towns.get(row.town, 0) + 1; n += 1
                sel.append({"route": rid, "role": "evaluation", "tier": tier, "town": row.town, "order": k})
            elif far:
                rank_res += 1
                sel.append({"route": rid, "role": "reserve", "tier": tier, "town": row.town, "order": k, "reserve_rank": rank_res,
                            "reserve_reason": "tier target reached" if n >= tgt else "town cap"})
            else:
                sel.append({"route": rid, "role": "rejected_overlap", "tier": tier, "town": row.town, "order": k})
    reserves = {s_["route"] for s_ in sel if s_["role"] == "reserve"}
    calp = S[S.tier.isin(["straight", "mild_curve"]) & S.R1 & S.polyline_ok & ~S.is_pilot_unit.astype(bool) & ~S.route.isin(chosen)
             & ~S.route.isin(reserves)]
    corder = list(calp.route.to_numpy()[rng.permutation(len(calp))])
    ctowns = {}
    for rid in corder:
        row = calp[calp.route == rid].iloc[0]
        if sum(ctowns.values()) < N_CAL and ctowns.get(row.town, 0) < 2 and all(mind(poly[rid], poly[c]) >= SEP_M for c in chosen):
            chosen.append(rid); ctowns[row.town] = ctowns.get(row.town, 0) + 1
            sel.append({"route": rid, "role": "calibration", "tier": row.tier, "town": row.town})
    Sel = pd.DataFrame(sel)
    S.to_csv(out / "route_pool.csv", index=False)
    Sel = Sel.merge(S[["route", "near_m1v1_route", "recovered_r2", "abs_heading25_median", "band_le10_share_25m", "elig_30", "elig_35",
                       "gt_b3_fail_perp_share", "inband_far_cells_21_30", "outband_far_cells_21_30", "disc_cells_25"]], on="route", how="left")
    Sel.to_csv(out / "selection.csv", index=False)
    (out / "routes").mkdir(exist_ok=True)
    for rid in Sel[Sel.role.isin(["evaluation", "reserve", "calibration"])].route:
        ROUTES[rid].to_csv(out / "routes" / f"{rid}_route.csv", index=False)
    pd.concat([pd.DataFrame(p, columns=["x", "y"]).assign(route=r) for r, p in poly.items() if r in set(Sel.route)]).to_csv(
        out / "polylines.csv.gz", index=False)
    ev = Sel[Sel.role == "evaluation"]
    summ = {"utc": C.now(), "seed": C.SEED, "targets_caps": TARGET,
            "pool_rules_ok_by_tier": S[S.rules_ok].groupby("tier").size().to_dict(),
            "pool_rules_ok_by_tier_town": {t: g.groupby("town").size().to_dict() for t, g in S[S.rules_ok].groupby("tier")},
            "evaluation_by_tier": ev.groupby("tier").size().to_dict(),
            "evaluation_towns_by_tier": {t: g.groupby("town").size().to_dict() for t, g in ev.groupby("tier")},
            "reserve_by_tier": Sel[Sel.role == "reserve"].groupby("tier").size().to_dict(),
            "calibration": Sel[Sel.role == "calibration"][["route", "tier", "town"]].to_dict("records"),
            "evaluation_band_le10_share_median_by_tier": ev.groupby("tier").band_le10_share_25m.median().round(2).to_dict(),
            "evaluation_elig35_median_by_tier": ev.groupby("tier").elig_35.median().round(2).to_dict(),
            "evaluation_routes_with_ge10_inband_far_cells_by_tier": ev[ev.inband_far_cells_21_30 >= 10].groupby("tier").size().to_dict(),
            "evaluation_inband_far_cells_by_tier": ev.groupby("tier").inband_far_cells_21_30.sum().to_dict(),
            "evaluation_outband_far_cells_by_tier": ev.groupby("tier").outband_far_cells_21_30.sum().to_dict(),
            "evaluation_disc_cells_25_by_tier": ev.groupby("tier").disc_cells_25.sum().to_dict(),
            "evaluation_routes_with_ge10_disc_cells_25": int((ev.disc_cells_25 >= 10).sum()),
            "g1_poses": G1_POSES,
            "excluded_counts": {"R0_fail": int((~S.R0).sum()), "R1_fail": int((~S.R1).sum()), "R2_fail": int((~S.R2).sum())}}
    C.write_json(out / "summary.json", summ)
    C.log(summ)


if __name__ == "__main__":
    main()
