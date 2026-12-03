"""r1 analysis (env scdf-carla, CPU): revised gates PG1r-PG9r + STOP SG1-SG3, label/geometry audit summaries, route-
selection policy, old-vs-revised table -> results_continuation/m1v2_r1/REMEDIATION_REPORT.md and analysis/gates_r1.json.
Reads the original pilot READ-ONLY. Safe to rerun at any time; missing diagnostic data are reported as PENDING."""
import hashlib
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.home() / "Do_with_collected_data/scdf"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_common as C  # noqa: E402
from continuation.lane_eval import config as LC  # noqa: E402  (frozen clear-weather GATE)
from continuation.lane_eval import geometry as G  # noqa: E402
from continuation.m1lane import pipeline as PL  # noqa: E402  (frozen label_cells)

AU = C.AN / "audit"
C.AN.mkdir(parents=True, exist_ok=True)
PO = C.read_json(C.ORIG_FROZEN / "protocol_pilot.json")
PR = C.read_json(C.FROZEN / "protocol_r1.json")
OG = C.read_json(C.ORIG / "analysis/pilot_gates.json")["gates"]
D2DIR = C.FROZEN / "d2"
GR_, X = {}, {}


def gate(name):
    def deco(fn):
        try:
            GR_[name] = fn()
        except Exception as e:  # noqa: BLE001
            GR_[name] = {"PASS": False, "status": "ERROR", "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1200:]}
        return fn
    return deco


def grey(p):
    from PIL import Image
    a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
    return a @ np.array([0.299, 0.587, 0.114])


def fsha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None


def g1_ok(flips, n):
    return bool(flips == 0 or (flips <= 1 and n >= 100))


def cam_of(fr):
    m = G.carla_matrix(fr["ego_x"], fr["ego_y"], fr["ego_z"], fr["ego_pitch"], fr["ego_yaw"], fr["ego_roll"]) @ G.carla_matrix(1.5, 0, 1.7, 0, 0, 0)
    return m[:3, 3]


# ------------------------------------------------------------------ PG1r
@gate("PG1r_freeze")
def _():
    before = C.read_json(C.FROZEN / "orig_manifest_before.json")
    now_ = C.tree_manifest(C.ORIG)
    changed = sorted(k for k in set(before) | set(now_) if before.get(k) != now_.get(k))
    here = Path(__file__).resolve().parent
    code_now = {p.name: C.sha(p) for p in sorted(here.iterdir()) if p.suffix in (".py", ".sh")}
    code_changed = sorted(k for k in set(code_now) | set(PR["code_sha256"]) if code_now.get(k) != PR["code_sha256"].get(k))
    fz = C.read_json(C.FROZEN / "frozen_sha256.json")
    fz_bad = [k for k, v in fz.items() if C.sha(C.FROZEN / k) != v]
    renders = sorted(C.RENDERS.rglob("DONE")) if C.RENDERS.exists() else []
    first_render = min((C.read_json(p)["utc"] for p in renders), default=None)
    order_ok = first_render is None or first_render > PR["frozen_utc"]
    return {"original_PG1": OG["PG1_freeze"]["PASS"], "original_tree_files": len(now_), "original_tree_changed_files": changed,
            "r1_code_changed_since_freeze": code_changed, "frozen_r1_files_changed": fz_bad,
            "r1_frozen_utc": PR["frozen_utc"], "first_r1_render_utc": first_render, "frozen_before_render": order_ok,
            "PASS": bool(OG["PG1_freeze"]["PASS"] and not changed and not code_changed and not fz_bad and order_ok)}


# ------------------------------------------------------------------ PG2r
def d2_meta():
    return C.read_json(D2DIR / "stop_units_online.json")["units"] if (D2DIR / "stop_units_online.json").exists() else []


@gate("PG2r_render_complete")
def _():
    exp = []
    fr = pd.read_csv(C.FROZEN / "d1_frames.csv")
    for unit, g in fr.groupby("unit"):
        exp.append(("lane_offset", unit, 0, "A", g.sort_values("pose")))
    if (D2DIR / "stop_gt.csv").exists():
        gt = pd.read_csv(D2DIR / "stop_gt.csv")
        for u in d2_meta():
            route = pd.read_csv(D2DIR / "routes" / f"{u['unit']}_route.csv")
            sel = gt[(gt.unit == u["unit"]) & (gt.d2_selected == 1)].pose.tolist()
            frs = pd.DataFrame([{"pose": p, **{k: v for k, v in zip(("ego_x", "ego_y", "ego_z", "ego_pitch", "ego_yaw", "ego_roll"),
                                (route.iloc[p].x, route.iloc[p].y, route.iloc[p].z + 0.25, route.iloc[p].pitch, route.iloc[p].yaw, route.iloc[p].roll))}}
                                for p in sel])
            for s in ("A", "B"):
                for f in C.D2_FOGS:
                    exp.append(("stop", u["unit"], f, s, frs))
            exp.append(("seg", u["unit"], 0, "A", frs))
    miss, badn, cam = [], [], []
    for kind, unit, fog, s, frs in exp:
        d = C.batch_dir(kind, unit, fog, s)
        if not C.done(d):
            miss.append(f"{kind}/{unit}/fog{fog}/{s}"); continue
        n = len(list(d.glob("*.png")))
        if n != len(frs):
            badn.append(f"{kind}/{unit}/fog{fog}/{s}: {n}/{len(frs)}")
        if kind != "seg":
            rr = pd.read_csv(d / "frames_rendered.csv", dtype={"name": str}).set_index("name")
            for r in frs.itertuples():
                q = rr.loc[f"{int(r.pose):03d}"]
                cam.append(float(np.linalg.norm(cam_of(r._asdict()) - np.array([q.cam_x, q.cam_y, q.cam_z]))))
    d2_ready = (D2DIR / "stop_gt.csv").exists()
    status = "PENDING" if (miss or not d2_ready) else "DONE"
    return {"original_PG2": OG["PG2_render_complete"]["PASS"], "expected_batches": len(exp), "missing_batches": miss, "bad_counts": badn,
            "max_cam_err_m": max(cam) if cam else None, "d2_stop_gt_frozen": d2_ready, "status": status,
            "PASS": bool(OG["PG2_render_complete"]["PASS"] and d2_ready and not miss and not badn and cam and max(cam) <= 1e-3)}


# ------------------------------------------------------------------ PG3r
@gate("PG3r_lane_render_reproducibility")
def _():
    S = pd.read_csv(C.ORIG / "analysis/render_reproducibility_summary.csv")
    lane = S[(S.kind == "lane") & S.fog.isin([0, 60])]
    per = lane.groupby("unit").pass_G1_pixel.all().to_dict()
    p95 = lane.pivot_table(index="unit", columns="fog", values="p95").round(6).to_dict("index")
    return {"per_unit_pass": per, "per_unit_p95": p95, "failing_units_excluded_by_rule": [u for u, v in per.items() if not v],
            "PASS": bool(per and all(per.values())), "note": "no unit excluded a priori (Town07 included)"}


# ------------------------------------------------------------------ PG4r
@gate("PG4r_lane_gt_consistency")
def _():
    gt = pd.read_csv(C.ORIG_FROZEN / "lane_gt.csv")
    cnt = gt[gt.eligible == 1].groupby(["route", "target_m"]).size().unstack(fill_value=0)
    a = bool(all((cnt.get(9, 0) > 0) & (cnt.get(15, 0) > 0)))
    b = C.read_json(AU / "gt_recompute.json")
    D = pd.read_csv(AU / "lane_cell_geometry.csv")
    e = D[D.eligible == 1]
    c = bool(e.perp_width_ratio.between(0.5, 1.5).all() and e.perp_width_ratio.notna().all())
    worst = e.loc[(e.perp_width_ratio - 1).abs().idxmax()]
    return {"a_eligible_9_15_all_units": a, "b_gt_recompute_identical": b["PASS"], "b_max_abs_diff": b["max_abs_diff_px_or_m"],
            "b_eligibility_mismatch": b["eligibility_mismatch"],
            "c_perp_width_ratio_min_max": [float(e.perp_width_ratio.min()), float(e.perp_width_ratio.max())],
            "c_row_chord_ratio_min_max": [float(e.row_chord_ratio.min()), float(e.row_chord_ratio.max())],
            "c_share_perp_within_0.95_1.05": float(e.perp_width_ratio.between(0.95, 1.05).mean()),
            "c_share_chord_within_0.95_1.05": float(e.row_chord_ratio.between(0.95, 1.05).mean()),
            "c_cells_chord_outside_0.5_1.5": int((~e.row_chord_ratio.between(0.5, 1.5)).sum()),
            "c_worst_perp_cell": {k: (float(worst[k]) if isinstance(worst[k], (int, float, np.floating, np.integer)) else str(worst[k]))
                                  for k in ("unit", "pose", "target_m", "heading_rel_deg", "perp_width_ratio", "row_chord_ratio")},
            "c_gt_centre_backprojected_max_abs_lateral_m": float(e.lat_centre_m.abs().max()),
            "eligible_cells": int(len(e)), "PASS": bool(a and b["PASS"] and c)}


# ------------------------------------------------------------------ PG5r
def labels():
    if "L" not in X:
        X["L"] = pd.read_csv(AU / "lane_labels_r1.csv.gz")
    return X["L"]


@gate("PG5r_lane_label_stability")
def _():
    O = pd.read_csv(C.ORIG / "analysis/label_stability.csv")
    L = labels(); L = L[L.fog.isin([0, 60])]
    rows = []
    for (m, u, f), g in L.groupby(["model", "unit", "fog"]):
        w = g.pivot_table(index=["pose", "row_y"], columns="session", values="fail_perp").dropna()
        fl = int((w.A != w.B).sum())
        rows.append({"model": m, "unit": u, "fog": int(f), "cells": len(w), "flips_perp": fl, "pass_perp": g1_ok(fl, len(w))})
    R = O.merge(pd.DataFrame(rows), on=["model", "unit", "fog", "cells"], how="outer")
    R.to_csv(C.AN / "label_stability_r1.csv", index=False)
    return {"per_unit_pass_frozen_label": R.groupby("unit")["pass"].all().to_dict(),
            "per_unit_pass_perp_label": R.groupby("unit").pass_perp.all().to_dict(),
            "total_flips_frozen": int(R.flips.sum()), "total_flips_perp": int(R.flips_perp.sum()),
            "PASS": bool(R["pass"].all() and R.pass_perp.all()), "note": "every unit incl. Town07; table analysis/label_stability_r1.csv"}


# ------------------------------------------------------------------ PG6r
def gate6(L, unit, row9):
    out = {}
    for m, g in L[(L.unit == unit) & (L.fog == 0) & (L.session == "A") & (L.row_y == row9)].groupby("model"):
        a = g[g.available == 1]
        cx = (a.left_x + a.right_x) / 2
        mae = float((cx - a.gt_x).abs().mean()); triv = float((640 - a.gt_x).abs().mean())
        gw = (a.gt_right_x - a.gt_left_x); pw = (a.right_x - a.left_x)
        r = {"n": int(len(g)), "availability": float(g.available.mean()), "cond_mae_px": mae, "trivial_mae_px": triv,
             "bias_px": float((cx - a.gt_x).mean()),
             "corr_left": float(np.corrcoef(a.left_x, a.gt_left_x)[0, 1]) if len(a) > 2 else np.nan,
             "corr_right": float(np.corrcoef(a.right_x, a.gt_right_x)[0, 1]) if len(a) > 2 else np.nan,
             "straddle": float(((a.left_x < a.gt_x) & (a.gt_x < a.right_x)).mean()), "width_mae_px": float((pw - gw).abs().mean()),
             "width_cv": float(pw.std() / pw.mean()), "gt_width_px": float(gw.mean()), "gt_x_std_px": float(a.gt_x.std())}
        Gt = LC.GATE
        crit = {"availability": r["availability"] >= Gt["availability_min"], "beats_trivial": mae < triv,
                "bias": abs(r["bias_px"]) <= Gt["abs_bias_max_frac_width"] * r["gt_width_px"],
                "corr_left": r["corr_left"] > Gt["boundary_corr_min"], "corr_right": r["corr_right"] > Gt["boundary_corr_min"],
                "straddle": r["straddle"] >= Gt["straddle_min"], "width_mae": r["width_mae_px"] <= Gt["width_mae_max_frac"] * r["gt_width_px"],
                "width_cv": r["width_cv"] <= Gt["width_cv_max"]}
        r["criteria"] = {k: bool(v) for k, v in crit.items()}
        r["pass"] = bool(all(crit.values()))
        out[m] = r
    return out


@gate("PG6r_lane_model_sanity")
def _():
    gt = pd.read_csv(C.FROZEN / "d1_lane_gt.csv")
    parts = []
    for m in ("ufld", "clrnet", "laneatt"):
        p = C.OUT / "inference" / f"d1_lane_{m}_pass1.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
    if len(parts) < 3:
        return {"status": "PENDING", "PASS": False, "note": "D1 inference not available yet"}
    x = pd.concat(parts).merge(gt, on=["unit", "pose", "row_y"])
    x = x[x.eligible == 1].copy()
    av, valid, err, fail = PL.label_cells(x)
    x["available"] = av.values
    rows = {u["unit"]: u["rows"]["9"] for u in PO["lane_units"]}
    st = gate6(x, "P_straight_Town06", rows["P_straight_Town06"])
    cu = gate6(x, "P_curve_Town04", rows["P_curve_Town04"])
    fr = pd.read_csv(C.FROZEN / "d1_frames.csv")
    return {"unit": "P_straight_Town06 (D1 offset poses)", "row_y": rows["P_straight_Town06"], "models": st,
            "informational_curve_Town04_offset": cu,
            "offsets": {"lat_m_min_max": [float(fr.lat_m.min()), float(fr.lat_m.max())], "dyaw_min_max": [float(fr.dyaw_deg.min()), float(fr.dyaw_deg.max())]},
            "PASS": bool(len(st) == 3 and all(v["pass"] for v in st.values())), "status": "DONE"}


# ------------------------------------------------------------------ PG7r
@gate("PG7r_positivity")
def _():
    B = pd.read_csv(AU / "gt_b3_pilot.csv")
    D = pd.read_csv(AU / "pilot_dynamic_rows.csv")
    d25 = D[(D.target_m == 25) & D.b3_err_perp_m.notna()]
    curve = [u["unit"] for u in PO["lane_units"] if u["tier"] in ("curve", "strong_curve")]
    res = {}
    for u in curve:
        f = B[(B.unit == u) & (B.rows == "fixed")]; p = B[(B.unit == u) & (B.rows == "per_pose")]
        e = d25[d25.unit == u].b3_err_perp_m
        res[u] = {"gt_b3_correct_fixed_rows": float(1 - f.b3_fail_row.mean()) if len(f) else None, "n_fixed": int(len(f)),
                  "gt_b3_correct_per_pose_rows_perp": float(1 - p.b3_fail_perp.mean()) if len(p) else None, "n_per_pose": int(len(p)),
                  "gt_b3_err_perp_m_p10_p50_p90": [float(e.quantile(q)) for q in (0.1, 0.5, 0.9)] if len(e) else None}
    model_b3 = OG["PG7_positivity_B3"]["per_unit_model"]
    vals = [v["gt_b3_correct_per_pose_rows_perp"] for v in res.values() if v["gt_b3_correct_per_pose_rows_perp"] is not None]
    return {"gt_b3": res, "model_b3_original": model_b3, "median_gt_b3_correct": float(np.median(vals)) if vals else None,
            "PASS": bool(vals and np.median(vals) <= 0.5), "note": "informational"}


# ------------------------------------------------------------------ STOP helpers
def roi(r):
    cx, cy = (r.gt_x1 + r.gt_x2) / 2, (r.gt_y1 + r.gt_y2) / 2
    w, h = max(2 * (r.gt_x2 - r.gt_x1), 32), max(2 * (r.gt_y2 - r.gt_y1), 32)
    x1, x2 = int(max(0, np.floor(cx - w / 2))), int(min(1280, np.ceil(cx + w / 2)))
    y1, y2 = int(max(0, np.floor(cy - h / 2))), int(min(720, np.ceil(cy + h / 2)))
    return x1, y1, x2, y2


def sg1(gt, render_root, unit):
    rows = []
    for fog in (0, 60):
        a, b = render_root / "stop" / unit / f"fog{fog:02d}" / "session_A", render_root / "stop" / unit / f"fog{fog:02d}" / "session_B"
        if not ((a / "DONE").exists() and (b / "DONE").exists()):
            return None
        for r in gt.itertuples():
            pa, pb = a / f"{r.pose:03d}.png", b / f"{r.pose:03d}.png"
            if not (pa.exists() and pb.exists()):
                continue
            d = np.abs(grey(pa) - grey(pb))
            x1, y1, x2, y2 = roi(r)
            rows.append({"unit": unit, "fog": fog, "pose": r.pose, "distance_m": r.distance_m, "global": float(d.mean()),
                         "roi": float(d[y1:y2, x1:x2].mean())})
    return pd.DataFrame(rows)


def coverage(gt, seg_dir):
    from PIL import Image
    out = []
    for r in gt.itertuples():
        p = seg_dir / f"{r.pose:03d}.png"
        if not p.exists():
            continue
        s = np.asarray(Image.open(p))[int(r.gt_y1):int(np.ceil(r.gt_y2)) + 1, int(r.gt_x1):int(np.ceil(r.gt_x2)) + 1]
        out.append(float((s == 8).mean()) if s.size else 0.0)
    return np.array(out)


@gate("STOP_SG_pilot_and_D2")
def _():
    enc = []
    # pilot encounters (original data; all eligible poses)
    gtp = pd.read_csv(C.ORIG_FROZEN / "stop_gt.csv")
    online = {u["unit"]: u for u in C.read_json(C.ORIG_FROZEN / "stop_units_online.json")["units"]}
    labs = pd.read_csv(C.ORIG / "analysis/stop_labels.csv")
    allpix = []
    for unit in sorted(online):
        g = gtp[(gtp.unit == unit) & (gtp.eligible == 1)]
        px = sg1(g, C.ORIG / "renders", unit); allpix.append(px)
        s1 = px.groupby("fog")[["global", "roi"]].quantile(0.95)
        sg1g, sg1r = bool((s1["global"] <= 1e-3).all()), bool((s1["roi"] <= 1e-3).all())
        fl = []
        L = labs[(labs.unit == unit) & labs.fog.isin([0, 60])]
        for (det, fog), h in L.groupby(["detector", "fog"]):
            for op in ("original", "fpb_0.05"):
                for kind in ("miss", "spur"):
                    w = h.pivot_table(index="pose", columns="session", values=f"{kind}_{op}").dropna()
                    n_ = int((w.A != w.B).sum())
                    fl.append({"detector": det, "fog": int(fog), "op": op, "label": kind, "poses": len(w), "flips": n_, "ok": g1_ok(n_, len(w))})
        F = pd.DataFrame(fl)
        cov = coverage(g, C.ORIG / "renders/seg" / unit / "fog00/session_A")
        sg3 = bool(np.median(cov) >= 0.2 and (cov > 0).mean() >= 0.9 and online[unit]["ego_bbox_to_actor_m"] <= 5)
        sg2 = bool(F.ok.all())
        cls = "PRIMARY" if (sg1g and sg2 and sg3) else ("ROI_ONLY" if (sg1r and sg2 and sg3) else "EXCLUDED")
        enc.append({"encounter": unit, "source": "pilot (excluded from evaluation draw)", "eligible_poses": int(len(g)),
                    "SG1g_p95": s1["global"].round(6).to_dict(), "SG1r_p95": s1["roi"].round(6).to_dict(), "SG1g": sg1g, "SG1r": sg1r,
                    "SG2": sg2, "SG2_failing": F[~F.ok].to_dict("records"), "SG3": sg3, "coverage_median": float(np.median(cov)),
                    "coverage_gt0": float((cov > 0).mean()), "ego_box_to_actor_m": online[unit]["ego_bbox_to_actor_m"], "class": cls})
    # D2 encounters (pixel-only provisional class)
    if (D2DIR / "stop_gt.csv").exists():
        gt2 = pd.read_csv(D2DIR / "stop_gt.csv")
        for u in d2_meta():
            g = gt2[(gt2.unit == u["unit"]) & (gt2.d2_selected == 1)]
            px = sg1(g, C.RENDERS, u["unit"])
            rec = {"encounter": u["unit"], "source": "D2 screen (evaluation encounter; pixel-only)", "town": u["town"],
                   "online_poses": u["poses"], "eligible_poses": u["eligible_poses"], "selected_poses": u["selected_poses"],
                   "approach_junction_free_m_online": u["approach_junction_free_m_online"], "ego_box_to_actor_m": u["ego_bbox_to_actor_m"],
                   "stop_actor_match_m": u["stop_actor_match_m"]}
            if px is None or not len(px):
                rec.update({"class": "PENDING" if u["selected_poses"] else "EXCLUDED_NO_ELIGIBLE_POSES"})
            else:
                allpix.append(px)
                s1 = px.groupby("fog")[["global", "roi"]].quantile(0.95)
                cov = coverage(g, C.batch_dir("seg", u["unit"], 0, "A"))
                sg1g, sg1r = bool((s1["global"] <= 1e-3).all()), bool((s1["roi"] <= 1e-3).all())
                sg3 = bool(len(cov) and np.median(cov) >= 0.2 and (cov > 0).mean() >= 0.9 and u["ego_bbox_to_actor_m"] <= 5)
                cls = ("PROVISIONAL_PRIMARY" if (sg1g and sg3) else "PROVISIONAL_ROI_ONLY" if (sg1r and sg3) else "EXCLUDED")
                rec.update({"SG1g_p95": s1["global"].round(6).to_dict(), "SG1r_p95": s1["roi"].round(6).to_dict(), "SG1g": sg1g,
                            "SG1r": sg1r, "SG2": "deferred (blind, full run)", "SG3": sg3,
                            "coverage_median": float(np.median(cov)) if len(cov) else None,
                            "coverage_gt0": float((cov > 0).mean()) if len(cov) else None, "class": cls})
            enc.append(rec)
    if allpix:
        pd.concat(allpix).to_csv(C.AN / "stop_pixel_pairs_r1.csv", index=False)
    pending = not (D2DIR / "stop_gt.csv").exists() or any(e["class"] == "PENDING" for e in enc)
    return {"encounters": enc, "status": "PENDING" if pending else "DONE", "PASS": None}


# ------------------------------------------------------------------ PG8r / PG9r
@gate("PG8r_stop_gt_quality")
def _():
    st = GR_.get("STOP_SG_pilot_and_D2", {}).get("encounters", [])
    pil = [e for e in st if e["source"].startswith("pilot")]
    return {"original_PG8": OG["PG8_stop_gt_quality"]["PASS"], "per_encounter_SG3": {e["encounter"]: e["SG3"] for e in pil},
            "PASS": bool(OG["PG8_stop_gt_quality"]["PASS"] and pil and all(e["SG3"] for e in pil))}


@gate("PG9r_inference")
def _():
    d1 = {}
    for m in ("ufld", "clrnet", "laneatt"):
        a, b = C.OUT / "inference" / f"d1_lane_{m}_pass1.csv", C.OUT / "inference" / f"d1_lane_{m}_pass2.csv"
        d1[m] = {"pass1": a.exists(), "pass2": b.exists(), "identical": bool(a.exists() and b.exists() and fsha(a) == fsha(b))}
    ok = all(v["identical"] for v in d1.values())
    return {"original_PG9": OG["PG9_inference"]["PASS"], "d1": d1, "status": "DONE" if ok else "PENDING",
            "PASS": bool(OG["PG9_inference"]["PASS"] and ok)}


# ------------------------------------------------------------------ floor / ceiling + policy
@gate("FLOOR_CEILING_calibration")
def _():
    L = labels()
    c = L[(L.fog == 0) & (L.session == "A")].copy()
    c["abs_head"] = c.heading_rel_deg.abs()
    c["bin"] = (c.abs_head // 10 * 10).astype(int)
    T = c.groupby(["target_m", "bin", "model"]).agg(n=("fail_perp", "size"), correct_perp=("fail_perp", lambda s: 1 - s.mean()),
                                                     correct_row=("fail_row", lambda s: 1 - s.mean())).reset_index()
    T.to_csv(C.AN / "clear_correctness_by_heading.csv", index=False)
    t25 = T[T.target_m == 25]
    hmax, trace = 0, []
    for b in sorted(t25.bin.unique()):
        g = t25[t25.bin == b]
        if g.n.min() < 5:
            trace.append({"bin": int(b), "skipped_n_lt_5": True}); continue
        k = int((g.correct_perp >= 0.5).sum())
        trace.append({"bin": int(b), "n": int(g.n.min()), "models_ge_50pct": k})
        if k >= 2:
            hmax = int(b + 10)
        else:
            break
    per_unit = c[c.target_m == 25].groupby(["unit", "model"]).agg(n=("fail_perp", "size"), correct=("fail_perp", lambda s: 1 - s.mean()),
                                                                 med_abs_head=("abs_head", "median")).round(3).reset_index()
    return {"H_max_deg": hmax, "trace_25m": trace, "per_unit_model_25m": per_unit.to_dict("records"),
            "table": "analysis/clear_correctness_by_heading.csv", "PASS": None,
            "caveat": "calibrated on 5 pilot units (excluded from evaluation); coarse"}


@gate("ROUTE_POLICY")
def _():
    S = pd.read_csv(AU / "inventory_route_geometry.csv")
    err = S[S["error"].notna()] if "error" in S else S.iloc[0:0]
    S = S[S["error"].isna()] if "error" in S else S
    S = S[~S.is_pilot_unit.astype(bool)].copy()
    hmax = GR_["FLOOR_CEILING_calibration"]["H_max_deg"]
    far = ["elig_9", "elig_15", "elig_21", "elig_25"]
    S["R1"] = np.where(S.tier == "junction_approach", (S[["elig_9", "elig_15"]] >= 0.8).all(axis=1), (S[far] >= 0.8).all(axis=1))
    curve = S.tier.isin(["curve", "strong_curve"])
    S["R2"] = np.where(curve, S.gt_b3_fail_perp_share >= 0.5, True)
    S["R3"] = np.where(curve, S.abs_heading25_median <= hmax, True)
    S["eligible_for_draw"] = S.R1 & S.R2 & S.R3
    S.to_csv(C.AN / "route_policy_r1.csv", index=False)
    by = S.groupby("tier").agg(candidates=("route", "size"), R1=("R1", "sum"), R1_R2=("R2", lambda s: int((s & S.loc[s.index, "R1"]).sum())),
                               all_rules=("eligible_for_draw", "sum")).reset_index()
    towns = S[S.eligible_for_draw].groupby("tier").town.nunique().to_dict()
    capped = S[S.eligible_for_draw].groupby(["tier", "town"]).size().clip(upper=3).groupby("tier").sum().to_dict()
    need = {"curve": 8, "strong_curve": 6, "junction_approach": 6, "straight": 4}
    by["towns"] = by.tier.map(towns).fillna(0).astype(int)
    by["max_drawable_<=3_per_town"] = by.tier.map(capped).fillna(0).astype(int)
    by["design_need_eval"] = by.tier.map(need)
    far30 = S[S.eligible_for_draw].groupby("tier")[["elig_30", "elig_35"]].median().round(2).to_dict("index")
    return {"H_max_deg": hmax, "by_tier": by.to_dict("records"), "far_30_35_median_elig_of_drawable": far30,
            "offline_route_errors": err[["route", "error"]].to_dict("records") if len(err) else [],
            "note": "GT geometry only; G1 stability screen still applies before the draw; calibration routes also come from this pool",
            "PASS": None}


# ------------------------------------------------------------------ report
def fmt(v):
    return "PASS" if v is True else "FAIL" if v is False else "-"


def report():
    old = {k: v.get("PASS") for k, v in OG.items()}
    pairs = [("PG1_freeze", "PG1r_freeze"), ("PG2_render_complete", "PG2r_render_complete"),
             ("PG3_render_reproducibility", "PG3r_lane_render_reproducibility"), ("PG4_lane_gt_consistency", "PG4r_lane_gt_consistency"),
             ("PG5_label_stability", "PG5r_lane_label_stability"), ("PG6_lane_model_sanity", "PG6r_lane_model_sanity"),
             ("PG7_positivity_B3", "PG7r_positivity"), ("PG8_stop_gt_quality", "PG8r_stop_gt_quality"), ("PG9_inference", "PG9r_inference")]
    core = ["PG1r_freeze", "PG2r_render_complete", "PG3r_lane_render_reproducibility", "PG4r_lane_gt_consistency",
            "PG5r_lane_label_stability", "PG6r_lane_model_sanity", "PG8r_stop_gt_quality", "PG9r_inference"]
    errs = [k for k, v in GR_.items() if v.get("status") == "ERROR"]
    pend = [k for k, v in GR_.items() if v.get("status") == "PENDING"]
    core_pass = all(GR_.get(k, {}).get("PASS") for k in core)
    L = ["# M1 v2 pilot remediation r1", "",
         f"Generated {C.now()} from saved outputs. Original pilot (`results_continuation/m1v2/`, automatic verdict NO-GO) is "
         "unchanged and remains the record; r1 outputs are under `results_continuation/m1v2_r1/`.", "",
         "| Original gate | Original | Revised gate | Revised | Status |", "|---|---|---|---|---|"]
    for o, r in pairs:
        L.append(f"| {o} | {fmt(old.get(o))} | {r} | {fmt(GR_.get(r, {}).get('PASS'))} | {GR_.get(r, {}).get('status', 'DONE')} |")
    L += ["", f"Errors: {errs or 'none'}. Pending: {pend or 'none'}.",
          f"**Revised core gates (lane + STOP GT + inference): {'ALL PASS' if core_pass else 'NOT ALL PASS'}** "
          "(this is not a GO decision; see the remediation summary).", "",
          "Full gate details: `analysis/gates_r1.json`. Audit tables: `analysis/audit/`."]
    (C.OUT / "REMEDIATION_GATES.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    report()
    C.write_json(C.AN / "gates_r1.json", {"utc": C.now(), "gates": GR_})
    for k, v in GR_.items():
        print(k, v.get("status", ""), v.get("PASS"), v.get("error", ""))
