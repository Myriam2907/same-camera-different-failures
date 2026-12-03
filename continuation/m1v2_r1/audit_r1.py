"""r1 CPU audit (env scdf-carla; offline OpenDRIVE only, no server, no rendering, no new inference).
Reads the original pilot outputs READ-ONLY; writes results_continuation/m1v2_r1/analysis/audit/*.
  A  GT recomputation (PG4r-b)            -> gt_recompute.json
  B  curve-aware GT cell geometry (PG4r-c) -> lane_cell_geometry.csv
  C  frozen vs curve-aware lane labels     -> lane_labels_r1.csv
  D  eligibility-rule decomposition        -> eligibility_decomposition.csv
  E  per-pose GT rows on pilot units       -> pilot_dynamic_rows.csv
  F  model-free GT-B3 (fixed + per-pose)   -> gt_b3_pilot.csv
  H  inventory route geometry (GT only)    -> inventory_route_geometry.csv, inventory_route_cells.csv.gz
Usage: python audit_r1.py [--skip-inventory]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.home() / "Do_with_collected_data/scdf"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import carla  # noqa: E402

import r1_common as C  # noqa: E402
import geom_r1 as GR  # noqa: E402
from continuation.lane_eval import geometry as G  # noqa: E402
from continuation.m1 import lane_pilot as LP  # noqa: E402
from continuation.m1lane import pipeline as PL  # noqa: E402

AU = C.AN / "audit"
AU.mkdir(parents=True, exist_ok=True)
P = C.read_json(C.ORIG_FROZEN / "protocol_pilot.json")
UNITS = {u["unit"]: u for u in P["lane_units"]}
ROUTES = {u: pd.read_csv(C.ORIG_FROZEN / "routes" / f"{u}_route.csv") for u in UNITS}
GT = pd.read_csv(C.ORIG_FROZEN / "lane_gt.csv").rename(columns={"route": "unit"})


def perp_label(route, frame, row, plane, L, R, lw):
    """curve-aware label for arrays L, R (image x at one row)."""
    L, R = np.asarray(L, float), np.asarray(R, float)
    av = np.isfinite(L) & np.isfinite(R) & (L >= 0) & (L < 1280) & (R >= 0) & (R < 1280) & (L < R)
    la = GR.lateral(route, GR.backproject_row(np.where(av, L, np.nan), row, frame, plane))
    ra = GR.lateral(route, GR.backproject_row(np.where(av, R, np.nan), row, frame, plane))
    err = np.abs((la + ra) / 2)
    w = ra - la
    valid = av & np.isfinite(w) & (w >= 0.5 * lw) & (w <= 1.5 * lw) & (la < 0) & (ra > 0)
    fail = ~(av & valid & (err <= C.TAU_M))
    return np.where(av, err, np.nan), valid.astype(int), fail.astype(int), la, ra


# ---------------------------------------------------------------- A
def part_a():
    out, mx, el_bad = {}, 0.0, 0
    for uid, u in UNITS.items():
        g = pd.DataFrame(PL.gt_table(LP, ROUTES[uid], {int(t): y for t, y in u["rows"].items()}, 100, uid, u["town"])).rename(columns={"route": "unit"})
        g = g[g.pose.isin(C.LANE_POSES)]
        f = GT[GT.unit == uid]
        m = f.merge(g, on=["unit", "pose", "target_m", "row_y"], suffixes=("_f", "_r"), validate="one_to_one")
        d = 0.0
        for c in ("gt_x", "gt_left_x", "gt_right_x", "camera_range_m", "m_per_px"):
            a, b = m[f"{c}_f"].to_numpy(float), m[f"{c}_r"].to_numpy(float)
            both = np.isfinite(a) & np.isfinite(b)
            nan_mismatch = int((np.isfinite(a) != np.isfinite(b)).sum())
            d = max(d, float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0)
            if nan_mismatch:
                d = float("inf")
        eb = int((m.eligible_f != m.eligible_r).sum())
        out[uid] = {"cells": len(m), "cells_frozen": len(f), "max_abs_diff": d, "eligibility_mismatch": eb}
        mx, el_bad = max(mx, d), el_bad + eb
    res = {"per_unit": out, "max_abs_diff_px_or_m": mx, "eligibility_mismatch": el_bad,
           "PASS": bool(mx <= 1e-6 and el_bad == 0 and all(v["cells"] == v["cells_frozen"] for v in out.values()))}
    C.write_json(AU / "gt_recompute.json", res)
    C.log("A gt recompute", res["PASS"], mx, el_bad)


# ---------------------------------------------------------------- B
def cell_geometry():
    rows = []
    for uid, u in UNITS.items():
        route = ROUTES[uid]
        inv = {y: int(t) for t, y in u["rows"].items()}
        for k in C.LANE_POSES:
            fr = GR.pose_frame(route.iloc[k])
            for g in GR.gt_for_frame(route, k, fr, list(u["rows"].values())):
                rec = {"unit": uid, "pose": k, "row_y": g["row_y"], "target_m": inv[g["row_y"]], "crossing": g["crossing"]}
                if g["crossing"]:
                    pts = GR.backproject_row([g["gt_left_x"], g["gt_x"], g["gt_right_x"]], g["row_y"], fr, GR.road_plane(g))
                    la = GR.lateral(route, pts)
                    rec.update({"heading_rel_deg": g["heading_rel_deg"], "lane_width_m": g["lane_width_m"],
                                **{c: g[c] for c in ("cross_x", "cross_y", "cross_z", "cross_pitch", "cross_roll", "cross_yaw")},
                                "lat_left_m": la[0], "lat_centre_m": la[1], "lat_right_m": la[2],
                                "perp_width_ratio": (la[2] - la[0]) / g["lane_width_m"],
                                "row_chord_ratio": (g["gt_right_x"] - g["gt_left_x"]) * g["m_per_px"] / g["lane_width_m"],
                                "route_pitch_deg": float(route.iloc[k:].pitch.abs().max())})
                rows.append(rec)
    D = pd.DataFrame(rows).merge(GT[["unit", "pose", "row_y", "eligible", "camera_range_m", "m_per_px", "gt_x", "gt_left_x",
                                     "gt_right_x", "target_junction", "target_markings"]], on=["unit", "pose", "row_y"], validate="one_to_one")
    D.to_csv(AU / "lane_cell_geometry.csv", index=False)
    e = D[D.eligible == 1]
    C.log("B eligible cells", len(e), "perp ratio range", e.perp_width_ratio.min(), e.perp_width_ratio.max(),
          "chord range", e.row_chord_ratio.min(), e.row_chord_ratio.max())
    return D


# ---------------------------------------------------------------- C
def part_c(D):
    geo = D[D.eligible == 1].set_index(["unit", "pose", "row_y"])
    out = []
    for m in ("ufld", "clrnet", "laneatt"):
        x = pd.read_csv(C.ORIG / "inference" / f"lane_{m}_pass1.csv").merge(GT, on=["unit", "pose", "row_y"])
        x = x[x.eligible == 1].copy()
        av, valid, err, fail = PL.label_cells(x)
        x["available"], x["valid_row"], x["err_row_m"], x["fail_row"] = av.values, valid.values, err.values, fail.values
        x["err_perp_m"] = np.nan; x["valid_perp"] = 0; x["fail_perp"] = 1; x["lat_L"] = np.nan; x["lat_R"] = np.nan
        for (uid, k, ry), idx in x.groupby(["unit", "pose", "row_y"]).groups.items():
            g = geo.loc[(uid, k, ry)]
            fr = GR.pose_frame(ROUTES[uid].iloc[k])
            e, v, f, la, ra = perp_label(ROUTES[uid], fr, ry, GR.road_plane(g), x.loc[idx, "left_x"], x.loc[idx, "right_x"], g.lane_width_m)
            x.loc[idx, "err_perp_m"], x.loc[idx, "valid_perp"], x.loc[idx, "fail_perp"] = e, v, f
            x.loc[idx, "lat_L"], x.loc[idx, "lat_R"] = la, ra
        x["heading_rel_deg"] = [geo.loc[(a, b, c)].heading_rel_deg for a, b, c in zip(x.unit, x.pose, x.row_y)]
        out.append(x)
    X = pd.concat(out, ignore_index=True)
    X.to_csv(AU / "lane_labels_r1.csv.gz", index=False)
    C.log("C labels", len(X), "flips row->perp", int((X.fail_row != X.fail_perp).sum()))
    return X


# ---------------------------------------------------------------- D
def part_d():
    g = GT.copy()
    g["E1_no_crossing"] = (g.crossing != 1).astype(int)
    g["E1_outside_image"] = ((g.crossing == 1) & ~g.gt_x.between(0, 1279.999)).astype(int)
    g["E2_junction"] = ((g.crossing == 1) & (g.target_junction == 1)).astype(int)
    g["E3_markings"] = ((g.crossing == 1) & (g.target_markings != 1)).astype(int)
    g["E4_range_band"] = ((g.crossing == 1) & ((g.camera_range_m - g.target_m).abs() > 0.5)).astype(int)
    cols = ["eligible", "E1_no_crossing", "E1_outside_image", "E2_junction", "E3_markings", "E4_range_band"]
    R = g.groupby(["unit", "target_m"])[cols].mean().round(3).reset_index()
    R.to_csv(AU / "eligibility_decomposition.csv", index=False)
    C.log("D eligibility decomposition written")


# ---------------------------------------------------------------- E/H shared
def dyn_rows(route, k, frame, targets):
    w2c, cam = G.world_to_camera(frame)
    sel = route.iloc[k:]
    xyz = sel[["x", "y", "z"]].to_numpy(float)
    rng = np.linalg.norm(xyz - cam, axis=1)
    rows = {}
    for t in targets:
        i = np.where(rng >= t)[0]
        i = i[i > 0]
        if not len(i):
            rows[t] = None; continue
        i = int(i[0]); a = (t - rng[i - 1]) / (rng[i] - rng[i - 1])
        p = xyz[i - 1] + a * (xyz[i] - xyz[i - 1])
        u, v, d = G.project(p[None, :], w2c)
        rows[t] = int(round(float(v[0]))) if np.isfinite(v[0]) and 0 <= v[0] < 720 else None
    return rows


def route_cells(route, poses, targets, uid, offsets=None):
    """per-pose dynamic-row GT cells + GT-B3 (rows 9/15 -> 25) frozen-style and curve-aware labels."""
    out = []
    for k in poses:
        fr = GR.pose_frame(route.iloc[k])
        rows = dyn_rows(route, k, fr, targets)
        ry = [r for r in rows.values() if r is not None]
        gts = {g["row_y"]: g for g in GR.gt_for_frame(route, k, fr, sorted(set(ry)))} if ry else {}
        cell = {}
        for t, r in rows.items():
            g = gts.get(r, {"crossing": 0}) if r is not None else {"crossing": 0}
            rec = {"unit": uid, "pose": k, "target_m": t, "row_y": r, "crossing": g.get("crossing", 0),
                   "gt_x": g.get("gt_x", np.nan), "gt_left_x": g.get("gt_left_x", np.nan), "gt_right_x": g.get("gt_right_x", np.nan),
                   "camera_range_m": g.get("camera_range_m", np.nan), "m_per_px": g.get("m_per_px", np.nan),
                   "target_junction": g.get("target_junction", 1), "target_markings": g.get("target_markings", 0),
                   "heading_rel_deg": g.get("heading_rel_deg", np.nan),
                   **{c: g.get(c, np.nan) for c in ("cross_x", "cross_y", "cross_z", "cross_pitch", "cross_roll", "cross_yaw")},
                   "lane_width_m": g.get("lane_width_m", np.nan)}
            rec["eligible"] = GR.eligible(g, t) if r is not None else 0
            cell[t] = rec
        c9, c15, c25 = cell.get(9), cell.get(15), cell.get(25)
        b3 = {"b3_fail_row": np.nan, "b3_fail_perp": np.nan, "b3_err_perp_m": np.nan}
        if c9 and c15 and c25 and c25["eligible"] and all(np.isfinite([c9["gt_left_x"], c9["gt_right_x"], c15["gt_left_x"], c15["gt_right_x"]])) \
                and c15["row_y"] != c9["row_y"]:
            s = (c25["row_y"] - c9["row_y"]) / (c15["row_y"] - c9["row_y"])
            L = c9["gt_left_x"] + s * (c15["gt_left_x"] - c9["gt_left_x"])
            R = c9["gt_right_x"] + s * (c15["gt_right_x"] - c9["gt_right_x"])
            df = pd.DataFrame([{**c25, "left_x": L, "right_x": R}])
            _, _, _, f = PL.label_cells(df)
            e, v, fp, _, _ = perp_label(route, fr, c25["row_y"], GR.road_plane(c25), [L], [R], c25["lane_width_m"])
            b3 = {"b3_fail_row": int(f.iloc[0]), "b3_fail_perp": int(fp[0]), "b3_err_perp_m": float(e[0])}
        for t in targets:
            out.append({**cell[t], **(b3 if t == 25 else {})})
    return out


def part_e_f():
    rows = []
    for uid in UNITS:
        rows += route_cells(ROUTES[uid], C.LANE_POSES, C.TARGETS, uid)
    D = pd.DataFrame(rows)
    D.to_csv(AU / "pilot_dynamic_rows.csv", index=False)
    # fixed-row GT-B3 (exactly the original PG7 formula but with GT boundaries instead of model boundaries)
    fx = []
    for uid, u in UNITS.items():
        r9, r15, r25 = u["rows"]["9"], u["rows"]["15"], u["rows"]["25"]
        g = GT[GT.unit == uid].pivot_table(index="pose", columns="row_y", values=["gt_left_x", "gt_right_x"])
        e25 = GT[(GT.unit == uid) & (GT.row_y == r25)].set_index("pose")
        for k in C.LANE_POSES:
            if k not in g.index or k not in e25.index or e25.loc[k, "eligible"] != 1:
                continue
            L = g.loc[k, ("gt_left_x", r9)] + (r25 - r9) * (g.loc[k, ("gt_left_x", r15)] - g.loc[k, ("gt_left_x", r9)]) / (r15 - r9)
            R = g.loc[k, ("gt_right_x", r9)] + (r25 - r9) * (g.loc[k, ("gt_right_x", r15)] - g.loc[k, ("gt_right_x", r9)]) / (r15 - r9)
            df = pd.DataFrame([{**e25.loc[k].to_dict(), "left_x": L, "right_x": R}])
            _, _, _, f = PL.label_cells(df)
            fx.append({"unit": uid, "pose": k, "rows": "fixed", "b3_fail_row": int(f.iloc[0])})
    F = pd.DataFrame(fx)
    dyn = D[(D.target_m == 25) & D.b3_fail_row.notna()][["unit", "pose", "b3_fail_row", "b3_fail_perp", "b3_err_perp_m"]].assign(rows="per_pose")
    pd.concat([F, dyn], ignore_index=True).to_csv(AU / "gt_b3_pilot.csv", index=False)
    C.log("E/F pilot dynamic rows + GT-B3 written")


# ---------------------------------------------------------------- H
def part_h():
    S = pd.read_csv(C.REPO / "results_continuation/m1v2_design/inventory/lane_routes_selected_v2.csv")
    pil = [(u["town"], u["road_id"], u["lane_id"], u["x"], u["y"]) for u in P["lane_units"]]
    maps, cells, summ = {}, [], []
    for i, r in S.reset_index(drop=True).iterrows():
        rid = f"I{i:03d}_{r.town}_{r.tier}"
        xo = C.XODR / f"{r.town}.xodr"
        if not xo.exists():
            alt = sorted(C.XODR.glob(f"{r.town}*.xodr"))
            xo = alt[0] if alt else None
        if xo is None:
            summ.append({"route": rid, "town": r.town, "tier": r.tier, "error": "no xodr"}); continue
        if r.town not in maps:
            maps[r.town] = carla.Map(r.town, xo.read_text())
        try:
            route = LP.route_points(maps[r.town], float(r.x), float(r.y), int(r.road_id), int(r.lane_id))
            cs = route_cells(route, C.LANE_POSES, C.TARGETS, rid)
        except Exception as e:  # noqa: BLE001
            summ.append({"route": rid, "town": r.town, "tier": r.tier, "error": f"{type(e).__name__}: {e}"}); continue
        Dc = pd.DataFrame(cs)
        cells.append(Dc)
        is_pilot = any(r.town == t and int(r.road_id) == rd and int(r.lane_id) == ln and abs(r.x - x) < 0.5 and abs(r.y - y) < 0.5
                       for t, rd, ln, x, y in pil)
        rec = {"route": rid, "town": r.town, "tier": r.tier, "road_id": int(r.road_id), "lane_id": int(r.lane_id), "x": r.x, "y": r.y,
               "yaw_span": r.yaw_span, "near_m1v1_route": bool(r.near_m1v1_route), "is_pilot_unit": bool(is_pilot)}
        for t in C.TARGETS:
            e = Dc[Dc.target_m == t]
            rec[f"elig_{t}"] = float(e.eligible.mean())
        e25 = Dc[(Dc.target_m == 25) & (Dc.eligible == 1)]
        rec["abs_heading25_median"] = float(e25.heading_rel_deg.abs().median()) if len(e25) else np.nan
        b = Dc[(Dc.target_m == 25) & Dc.b3_fail_perp.notna()]
        rec["gt_b3_fail_perp_share"] = float(b.b3_fail_perp.mean()) if len(b) else np.nan
        rec["gt_b3_fail_row_share"] = float(b.b3_fail_row.mean()) if len(b) else np.nan
        rec["gt_b3_n"] = int(len(b))
        summ.append(rec)
        if i % 20 == 0:
            C.log("H", i, rid)
    pd.DataFrame(summ).to_csv(AU / "inventory_route_geometry.csv", index=False)
    if cells:
        pd.concat(cells, ignore_index=True).to_csv(AU / "inventory_route_cells.csv.gz", index=False)
    C.log("H inventory routes", len(summ))


if __name__ == "__main__":
    part_a()
    D = cell_geometry()
    part_c(D)
    part_d()
    part_e_f()
    if "--skip-inventory" not in sys.argv:
        part_h()
    C.write_json(AU / "DONE", {"utc": C.now()})
