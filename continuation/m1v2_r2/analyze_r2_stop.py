"""r2 STOP analysis (CPU): gates SG1g/SG1r (every rendered fog), SG1s (seg identity), SG3 (r1), SG4a-e (identity, lane,
front face, box alignment, face geometry), SG5 (visibility) for every r2 encounter; per-junction ALT replacement; visual-QA
crop sheets. Thresholds are those frozen in frozen_r2/diag_plan.json. Writes OUT2/analysis/stop_r2_*.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_common as C  # noqa: E402

SG = C.FROZEN2 / "stop"


def grey(p):
    from PIL import Image
    a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
    return a @ np.array([0.299, 0.587, 0.114])


def roi(r):          # identical to r1
    cx, cy = (r.gt_x1 + r.gt_x2) / 2, (r.gt_y1 + r.gt_y2) / 2
    w, h = max(2 * (r.gt_x2 - r.gt_x1), 32), max(2 * (r.gt_y2 - r.gt_y1), 32)
    x1, x2 = int(max(0, np.floor(cx - w / 2))), int(min(1280, np.ceil(cx + w / 2)))
    y1, y2 = int(max(0, np.floor(cy - h / 2))), int(min(720, np.ceil(cy + h / 2)))
    return x1, y1, x2, y2


def box(r):
    return int(r.gt_x1), int(r.gt_y1), int(np.ceil(r.gt_x2)) + 1, int(np.ceil(r.gt_y2)) + 1


def red_mask(rgb):
    import cv2
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((h <= 10) | (h >= 170)) & (s >= 100) & (v >= 50)


def per_pose(unit, g, fogs):
    from PIL import Image
    pix, segs = [], []
    for fog in fogs:
        a, b = C.batch_dir("stop", unit, fog, "A"), C.batch_dir("stop", unit, fog, "B")
        if not (C.done(a) and C.done(b)):
            return None, None
        for r in g.itertuples():
            pa, pb = a / f"{r.pose:03d}.png", b / f"{r.pose:03d}.png"
            ga, gb = grey(pa), grey(pb)
            d = np.abs(ga - gb)
            x1, y1, x2, y2 = roi(r)
            pix.append({"unit": unit, "fog": fog, "pose": r.pose, "distance_m": r.distance_m, "global": float(d.mean()),
                        "roi": float(d[y1:y2, x1:x2].mean())})
            if fog == 0:
                sa = np.asarray(Image.open(a / f"{r.pose:03d}_seg.png")); sb = np.asarray(Image.open(b / f"{r.pose:03d}_seg.png"))
                rgb = np.asarray(Image.open(pa).convert("RGB"))
                bx1, by1, bx2, by2 = box(r)
                inbox = sa[by1:by2, bx1:bx2] == 8
                inroi = sa[y1:y2, x1:x2] == 8
                red = red_mask(rgb[by1:by2, bx1:bx2])
                segs.append({"unit": unit, "pose": r.pose, "distance_m": r.distance_m,
                             "seg_equal_roi": float((sa[y1:y2, x1:x2] == sb[y1:y2, x1:x2]).mean()),
                             "coverage": float(inbox.mean()) if inbox.size else 0.0,
                             "sign_px_box": int(inbox.sum()), "box_h_px": float(r.gt_y2 - r.gt_y1), "box_w_px": float(r.gt_x2 - r.gt_x1),
                             "align": float(inbox.sum() / max(int(inroi.sum()), 1)),
                             "red_frac_sign": float(red[inbox].mean()) if inbox.sum() else np.nan})
    return pd.DataFrame(pix), pd.DataFrame(segs)


def crop_sheet(unit, g, path):
    from PIL import Image, ImageDraw
    d = C.batch_dir("stop", unit, 0, "A")
    gg = g.sort_values("distance_m")
    pick = gg.iloc[np.unique(np.linspace(0, len(gg) - 1, 5).round().astype(int))]
    tiles = []
    for r in pick.itertuples():
        im = Image.open(d / f"{r.pose:03d}.png").convert("RGB")
        x1, y1, x2, y2 = roi(r)
        pad = 40
        c = im.crop((max(0, x1 - pad), max(0, y1 - pad), min(1280, x2 + pad), min(720, y2 + pad)))
        dr = ImageDraw.Draw(c)
        ox, oy = max(0, x1 - pad), max(0, y1 - pad)
        dr.rectangle([r.gt_x1 - ox, r.gt_y1 - oy, r.gt_x2 - ox, r.gt_y2 - oy], outline=(0, 255, 0), width=1)
        c = c.resize((240, int(240 * c.height / max(c.width, 1))))
        dr = ImageDraw.Draw(c); dr.text((3, 3), f"{r.distance_m:.0f} m", fill=(255, 255, 0))
        tiles.append(c)
    full = Image.open(d / f"{pick.iloc[len(pick) // 2].pose:03d}.png").convert("RGB").resize((426, 240))
    W = 426 + sum(t.width for t in tiles) + 6 * len(tiles)
    H = max([240] + [t.height for t in tiles])
    sheet = Image.new("RGB", (W, H), (30, 30, 30))
    sheet.paste(full, (0, 0)); x = 432
    for t in tiles:
        sheet.paste(t, (x, 0)); x += t.width + 6
    sheet.save(path)


_MAPS = {}


def lane_check_offline(u, m):
    """SG4b for Town05/07 units (deviation D-1, fixed before analysis): walk forward <= 30 m from the route pose nearest the
    sign (route row 0; r1/r2 routes keep only poses >= 8 m from the sign) and require that the walk reaches the STOP
    trigger's waypoint road/lane (the sign governs the ego lane)."""
    import carla
    if u["town"] not in _MAPS:
        _MAPS[u["town"]] = carla.Map(u["town"], C.xodr(u["town"]).read_text())
    mp = _MAPS[u["town"]]
    rp = (C.R1 / "frozen_r1/d2/routes" if u["group"] == "P3" else SG / "routes") / f"{u['unit']}_route.csv"
    R = pd.read_csv(rp)
    sx, sy = u["stop_xy"]
    r0 = R.iloc[int(np.argmin(np.hypot(R.x - sx, R.y - sy)))]     # D-3: route pose nearest the sign (rows run far -> near)
    wp = mp.get_waypoint(carla.Location(x=float(r0.x), y=float(r0.y), z=float(r0.z)), project_to_road=True, lane_type=carla.LaneType.Driving)
    seen, d = {(wp.road_id, wp.lane_id)}, 0.0
    while d < 30.0 and not wp.is_junction:                         # D-3: last pre-junction road/lane (frozen SG4b text)
        nx = wp.next(0.5)
        if len(nx) != 1:
            break                                                    # end of road or branch point = junction entry
        wp, d = nx[0], d + 0.5
        if not wp.is_junction:
            seen.add((wp.road_id, wp.lane_id))
    tw = tuple(m["trigger_wp"][:2])
    return bool(tw in seen), sorted(seen)


def main():
    plan = C.read_json(C.FROZEN2 / "diag_plan.json")
    meta = {u["unit"]: u for u in C.read_json(SG / "stop_units_online.json")["units"]}
    g1 = pd.read_csv(C.R1 / "frozen_r1/d2/stop_gt.csv")
    g2 = pd.read_csv(SG / "stop_gt.csv") if (SG / "stop_gt.csv").stat().st_size > 5 else pd.DataFrame()
    qa = C.AN2 / "stop_qa_sheets"; qa.mkdir(parents=True, exist_ok=True)
    rows, allpix, allseg = [], [], []
    for u in plan["groups"]["P3"] + plan["groups"]["ALT"] + plan["groups"]["LM"]:
        m = meta.get(u["unit"], {})
        rec = {"unit": u["unit"], "group": u["group"], "town": u["town"], "junction_id": u["junction_id"],
               "replaces": u.get("replaces"), "fallback_rank": u.get("fallback_rank")}
        if "error" in m or not m:
            rec.update({"class": "EXCLUDED_ONLINE_ERROR", "error": m.get("error", "missing")}); rows.append(rec); continue
        if u["group"] == "P3":
            g = g1[(g1.unit == u["unit"]) & (g1.d2_selected == 1)]
        else:
            g = g2[(g2.unit == u["unit"]) & (g2.selected == 1)] if len(g2) else g2
        rec.update({"eligible_poses": m.get("eligible_poses"), "selected_poses": int(len(g)), "ego_bbox_to_actor_m": m.get("ego_bbox_to_actor_m"),
                    "actor_to_trigger_m": m.get("actor_to_trigger_m"), "box_face_offset_deg": m.get("box_face_offset_deg"),
                    "trigger_to_inventory_trigger_m": m.get("trigger_to_inventory_trigger_m"),
                    "trigger_to_approach_end_m": m.get("trigger_to_approach_end_m"),
                    "actor_to_inventory_trigger_m_r1_metric": m.get("actor_to_inventory_trigger_m_r1_metric"),
                    "gt_reproduction_max_abs_px": m.get("gt_reproduction_max_abs_px")})
        if len(g) == 0:
            rec["class"] = "EXCLUDED_NO_ELIGIBLE_POSES"; rows.append(rec); continue
        px, sg = per_pose(u["unit"], g, u["fogs"])
        if px is None:
            rec["class"] = "PENDING"; rows.append(rec); continue
        allpix.append(px); allseg.append(sg)
        q = px.groupby("fog")[["global", "roi"]].quantile(0.95)
        rec["SG1g_p95_max"], rec["SG1r_p95_max"] = float(q["global"].max()), float(q["roi"].max())
        rec["SG1g_p95_by_fog"] = q["global"].round(6).to_dict(); rec["SG1r_p95_by_fog"] = q["roi"].round(6).to_dict()
        rec["SG1g"], rec["SG1r"] = bool((q["global"] <= 1e-3).all()), bool((q["roi"] <= 1e-3).all())
        rec["SG1s_share_poses"] = float((sg.seg_equal_roi >= 0.995).mean()); rec["SG1s"] = rec["SG1s_share_poses"] >= 0.95
        rec["coverage_median"], rec["coverage_gt0"] = float(sg.coverage.median()), float((sg.coverage > 0).mean())
        rec["SG3"] = bool(rec["coverage_median"] >= 0.2 and rec["coverage_gt0"] >= 0.9 and (m.get("ego_bbox_to_actor_m") or 99) <= 5)
        if u["group"] == "LM":
            rec["SG4a_identity"] = bool((m.get("trigger_to_approach_end_m") or 99) <= 25 and m.get("SG4b_lane", False))
        else:
            rec["SG4a_identity"] = bool((m.get("trigger_to_inventory_trigger_m") or 99) <= 1.0)
        if u["group"] == "LM":
            rec["SG4b_lane"] = bool(m.get("SG4b_lane", False))
        else:
            rec["SG4b_lane"], seen = lane_check_offline(u, m)
            rec["SG4b_online_route_start_check"] = m.get("SG4b_lane")    # superseded (deviation D-1)
        near = sg[sg.distance_m <= 30]
        near = near if len(near) else sg.nsmallest(3, "distance_m")
        rec["red_frac_near_median"] = float(near.red_frac_sign.median())
        rec["SG4c_face"] = bool(rec["red_frac_near_median"] >= 0.20)
        rec["align_median"] = float(sg["align"].median()); rec["SG4d_align"] = bool(rec["align_median"] >= 0.5)
        vis = (sg.sign_px_box >= 20) & (sg.box_h_px >= 8)
        rec["visible_share"] = float(vis.mean()); rec["SG5_visibility"] = bool(rec["visible_share"] >= 0.8)
        rec["box_h_px_min_median_max"] = [float(sg.box_h_px.min()), float(sg.box_h_px.median()), float(sg.box_h_px.max())]
        sg4 = rec["SG4a_identity"] and rec["SG4b_lane"] and rec["SG4c_face"] and rec["SG4d_align"]
        core = rec["SG1r"] and rec["SG1s"] and rec["SG3"] and sg4 and rec["SG5_visibility"]
        rec["class"] = "PRIMARY_CANDIDATE" if (core and rec["SG1g"]) else "ROI_ONLY_CANDIDATE" if core else "EXCLUDED"
        rec["failed"] = [k for k in ("SG1g", "SG1r", "SG1s", "SG3", "SG4a_identity", "SG4b_lane", "SG4c_face", "SG4d_align", "SG5_visibility") if not rec[k]]
        try:
            crop_sheet(u["unit"], g, qa / f"{u['unit']}.png")
        except Exception as e:  # noqa: BLE001
            rec["qa_sheet_error"] = str(e)
        rows.append(rec)
    R = pd.DataFrame(rows)
    # junction-level ALT replacement: first passing approach in fallback order, one per junction
    R["counts_as_encounter"] = False
    for unit in R.unit:
        i = R.index[R.unit == unit][0]
        if R.at[i, "group"] in ("P3", "LM") and R.at[i, "class"] in ("PRIMARY_CANDIDATE", "ROI_ONLY_CANDIDATE"):
            R.at[i, "counts_as_encounter"] = True
    alt = R[(R.group == "ALT") & R["class"].isin(["PRIMARY_CANDIDATE", "ROI_ONLY_CANDIDATE"])].sort_values("fallback_rank")
    for j, h in alt.groupby("junction_id"):
        R.loc[h.index[0], "counts_as_encounter"] = True
    C.AN2.mkdir(parents=True, exist_ok=True)
    R.to_json(C.AN2 / "stop_r2_encounters.json", orient="records", indent=1)
    R.drop(columns=[c for c in R.columns if c.endswith("_by_fog")]).to_csv(C.AN2 / "stop_r2_encounters.csv", index=False)
    if allpix:
        pd.concat(allpix).to_csv(C.AN2 / "stop_r2_pixel_pairs.csv", index=False)
        pd.concat(allseg).to_csv(C.AN2 / "stop_r2_seg_pose.csv", index=False)
    summ = R.groupby(["group", "town", "class"]).size().rename("n").reset_index()
    summ.to_csv(C.AN2 / "stop_r2_summary.csv", index=False)
    C.log("\n" + summ.to_string(index=False))
    C.log("encounters counting:", int(R.counts_as_encounter.sum()))


if __name__ == "__main__":
    main()
