"""M1 v2 pilot analysis (env scdf): pilot gates PG1-PG9, tables, figures, resource estimate, go/no-go -> PILOT_REPORT.md"""
import hashlib
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.home() / "Do_with_collected_data/scdf"
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import m1v2_common as CM  # noqa: E402
from continuation.m1lane import pipeline as PL  # noqa: E402  (label_cells, expected_cam; frozen)
from continuation.lane_eval import config as LC  # noqa: E402  (frozen clear-weather GATE)

A = CM.OUT / "analysis"; A.mkdir(parents=True, exist_ok=True)
proto = CM.read_json(CM.FROZEN / "protocol_pilot.json")
G, notes = {}, {}


def gate(name):
    def deco(fn):
        try:
            G[name] = fn()
        except Exception as e:
            G[name] = {"PASS": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-800:]}
        return fn
    return deco


def grey(p):
    from PIL import Image
    a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
    return a @ np.array([0.299, 0.587, 0.114])


def csv_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None


@gate("PG1_freeze")
def _():
    bad = [u["unit"] for u in proto["lane_units"] if CM.sha(CM.FROZEN / "routes" / f"{u['unit']}_route.csv") != u["route_csv_sha256"]]
    gt_ok = CM.sha(CM.FROZEN / "lane_gt.csv") == CM.read_json(CM.FROZEN / "lane_gt_sha256.json")["lane_gt.csv"]
    st = (CM.FROZEN / "stop_gt.csv").exists()
    st_ok = st and CM.sha(CM.FROZEN / "stop_gt.csv") == CM.read_json(CM.FROZEN / "stop_units_online.json")["stop_gt_sha256"]
    return {"route_hash_mismatch": bad, "lane_gt_hash_ok": gt_ok, "stop_gt_frozen_and_hash_ok": bool(st_ok), "PASS": bool(not bad and gt_ok and st_ok)}


def expected_batches():
    out = []
    for s in ("A", "B"):
        for u in proto["lane_units"]:
            out += [("lane", u["unit"], f, s, len(CM.LANE_POSES)) for f in CM.LANE_FOGS[s]]
        for u in proto["stop_units"]:
            n = len(pd.read_csv(CM.FROZEN / "routes" / f"{u['unit']}_route.csv")) if (CM.FROZEN / "routes" / f"{u['unit']}_route.csv").exists() else -1
            out += [("stop", u["unit"], f, s, n) for f in CM.STOP_FOGS[s]]
            if s == "A":
                out.append(("seg", u["unit"], 0, s, n))
    return out


@gate("PG2_render_complete")
def _():
    miss, badn, cam = [], [], []
    for kind, unit, fog, s, n in expected_batches():
        d = CM.batch_dir(kind, unit, fog, s)
        if not CM.done(d):
            miss.append(f"{kind}/{unit}/fog{fog}/{s}"); continue
        pngs = list(d.glob("*.png"))
        if len(pngs) != n:
            badn.append(f"{kind}/{unit}/fog{fog}/{s}: {len(pngs)}/{n}")
        if kind != "seg":
            route = pd.read_csv(CM.FROZEN / "routes" / f"{unit}_route.csv")
            fr = pd.read_csv(d / "frames_rendered.csv", dtype={"name": str})
            for r in fr.itertuples():
                cam.append(float(np.linalg.norm(PL.expected_cam(route.iloc[int(r.name)]) - np.array([r.cam_x, r.cam_y, r.cam_z]))))
    return {"missing_batches": miss, "bad_counts": badn, "max_cam_err_m": max(cam) if cam else None,
            "PASS": bool(not miss and not badn and cam and max(cam) <= 1e-3)}


@gate("PG3_render_reproducibility")
def _():
    rows = []
    for kind in ("lane", "stop"):
        for d in sorted((CM.RENDERS / kind).glob("*/fog*/session_A")):
            b = d.with_name("session_B")
            if not (CM.done(d) and CM.done(b)):
                continue
            for p in sorted(d.glob("*.png")):
                q = b / p.name
                if q.exists():
                    rows.append({"kind": kind, "unit": d.parent.parent.name, "fog": int(d.parent.name[3:]), "pose": p.stem,
                                 "mean_absdiff": float(np.abs(grey(p) - grey(q)).mean())})
    R = pd.DataFrame(rows); R.to_csv(A / "render_reproducibility_pairs.csv", index=False)
    S = R.groupby(["kind", "unit", "fog"]).mean_absdiff.agg(p95=lambda s: s.quantile(0.95), mean="mean", n="size").reset_index()
    S["pass_G1_pixel"] = S.p95 <= 1e-3
    S.to_csv(A / "render_reproducibility_summary.csv", index=False)
    lane = S[S.kind == "lane"]
    per_unit = lane.groupby("unit").pass_G1_pixel.all().to_dict()
    non07 = {k: v for k, v in per_unit.items() if "Town07" not in k}
    return {"per_unit_pass": per_unit, "summary": S.round(6).to_dict("records"),
            "PASS": bool(non07 and all(non07.values())), "note": "Town07 unit expected to fail (diagnosed render instability); gate = non-Town07 units"}


def lane_labels():
    gt = pd.read_csv(CM.FROZEN / "lane_gt.csv").rename(columns={"route": "unit"})
    out = []
    for m in ("ufld", "clrnet", "laneatt"):
        p = CM.OUT / "inference" / f"lane_{m}_pass1.csv"
        if not p.exists():
            continue
        x = pd.read_csv(p).merge(gt, on=["unit", "pose", "row_y"])
        x = x[x.eligible == 1].copy()
        av, valid, err, fail = PL.label_cells(x)
        x["available"], x["geom_valid"], x["err_m"], x["fail"] = av.values, valid.values, err.values, fail.values
        out.append(x)
    return pd.concat(out) if out else pd.DataFrame()


@gate("PG4_lane_gt_consistency")
def _():
    gt = pd.read_csv(CM.FROZEN / "lane_gt.csv")
    e = gt[gt.eligible == 1]
    cnt = e.groupby(["route", "target_m"]).size().unstack(fill_value=0)
    w = (e.gt_right_x - e.gt_left_x) * e.m_per_px
    lw = {u["unit"]: float(pd.read_csv(CM.FROZEN / "routes" / f"{u['unit']}_route.csv").lane_width.median()) for u in proto["lane_units"]}
    ratio = w / e.route.map(lw)
    ok9_15 = bool(all((cnt.get(9, 0) > 0) & (cnt.get(15, 0) > 0)))
    return {"eligible_cells_by_unit_target": cnt.to_dict("index"), "gt_width_over_lane_width_p01_p99": [float(ratio.quantile(.01)), float(ratio.quantile(.99))],
            "PASS": bool(ok9_15 and ratio.between(0.5, 1.5).all())}


@gate("PG5_label_stability")
def _():
    L = lane_labels()
    L = L[L.fog.isin([0, 60])]
    rows = []
    for (m, u, f), g in L.groupby(["model", "unit", "fog"]):
        w = g.pivot_table(index=["pose", "row_y"], columns="session", values="fail")
        if not {"A", "B"} <= set(w.columns):
            continue
        w = w.dropna()
        flips = int((w.A != w.B).sum())
        rows.append({"model": m, "unit": u, "fog": f, "cells": len(w), "flips": flips, "pass": flips == 0 or (flips <= 1 and len(w) >= 100)})
    R = pd.DataFrame(rows); R.to_csv(A / "label_stability.csv", index=False)
    non07 = R[~R.unit.str.contains("Town07")]
    return {"table": R.to_dict("records"), "PASS": bool(len(non07) and non07["pass"].all()), "note": "gate = non-Town07 units"}


@gate("PG6_lane_model_sanity")
def _():
    L = lane_labels()
    su = [u["unit"] for u in proto["lane_units"] if u["tier"] == "straight"][0]
    row9 = [u for u in proto["lane_units"] if u["unit"] == su][0]["rows"]["9"]
    out = {}
    for m, g in L[(L.unit == su) & (L.fog == 0) & (L.session == "A") & (L.row_y == row9)].groupby("model"):
        a = g[g.available == 1]
        cx = (a.left_x + a.right_x) / 2
        mae = float((cx - a.gt_x).abs().mean()); triv = float((640 - a.gt_x).abs().mean())
        gw = (a.gt_right_x - a.gt_left_x); pw = (a.right_x - a.left_x)
        r = {"availability": float(g.available.mean()), "cond_mae_px": mae, "trivial_mae_px": triv, "bias_px": float((cx - a.gt_x).mean()),
             "corr_left": float(np.corrcoef(a.left_x, a.gt_left_x)[0, 1]) if len(a) > 2 else np.nan,
             "corr_right": float(np.corrcoef(a.right_x, a.gt_right_x)[0, 1]) if len(a) > 2 else np.nan,
             "straddle": float(((a.left_x < a.gt_x) & (a.gt_x < a.right_x)).mean()), "width_mae_px": float((pw - gw).abs().mean()),
             "width_cv": float(pw.std() / pw.mean()), "gt_width_px": float(gw.mean())}
        Gt = LC.GATE
        r["pass"] = bool(r["availability"] >= Gt["availability_min"] and mae < triv and abs(r["bias_px"]) <= Gt["abs_bias_max_frac_width"] * r["gt_width_px"]
                         and r["corr_left"] > Gt["boundary_corr_min"] and r["corr_right"] > Gt["boundary_corr_min"] and r["straddle"] >= Gt["straddle_min"]
                         and r["width_mae_px"] <= Gt["width_mae_max_frac"] * r["gt_width_px"] and r["width_cv"] <= Gt["width_cv_max"])
        out[m] = r
    return {"unit": su, "row_y": row9, "models": out, "PASS": bool(len(out) == 3 and all(v["pass"] for v in out.values())),
            "note": "corr on a straight unit can be low when GT barely varies; reported, see table"}


@gate("PG7_positivity_B3")
def _():
    L = lane_labels()
    gt = pd.read_csv(CM.FROZEN / "lane_gt.csv").rename(columns={"route": "unit"})
    res = {}
    for u in proto["lane_units"]:
        if u["tier"] not in ("curve", "strong_curve"):
            continue
        r9, r15, r25 = u["rows"]["9"], u["rows"]["15"], u["rows"]["25"]
        for m in ("ufld", "clrnet", "laneatt"):
            p = CM.OUT / "inference" / f"lane_{m}_pass1.csv"
            if not p.exists():
                continue
            x = pd.read_csv(p); x = x[(x.unit == u["unit"]) & (x.fog == 0) & (x.session == "A")]
            w = x.pivot_table(index="pose", columns="row_y", values=["left_x", "right_x"])
            pr = []
            for pose, rr in w.iterrows():
                vals = {}
                for s in ("left_x", "right_x"):
                    a_, b_ = rr.get((s, r9), np.nan), rr.get((s, r15), np.nan)
                    vals[s] = a_ + (r25 - r9) * (b_ - a_) / (r15 - r9) if np.isfinite(a_) and np.isfinite(b_) else np.nan
                pr.append({"unit": u["unit"], "pose": pose, "row_y": r25, **vals})
            b3 = pd.DataFrame(pr).merge(gt, on=["unit", "pose", "row_y"])
            b3 = b3[b3.eligible == 1]
            if len(b3) == 0:
                res[f"{u['unit']}|{m}"] = {"eligible_25m": 0}; continue
            av, valid, err, fail = PL.label_cells(b3)
            mod = L[(L.model == m) & (L.unit == u["unit"]) & (L.fog == 0) & (L.session == "A") & (L.row_y == r25)]
            res[f"{u['unit']}|{m}"] = {"eligible_25m": int(len(b3)), "B3_correct": float(1 - fail.mean()),
                                       "model_correct": float(1 - mod.fail.mean()) if len(mod) else None}
    vals = [v["B3_correct"] for v in res.values() if "B3_correct" in v]
    return {"per_unit_model": res, "PASS": bool(vals and np.median(vals) <= 0.5), "note": "informational in the pilot (G5 applies to the full curve tier)"}


def stop_labels(det, k=1):
    p = CM.OUT / "inference" / f"stop_{det}_pass{k}.csv"
    B = pd.read_csv(p) if p.exists() else pd.DataFrame()
    gt = pd.read_csv(CM.FROZEN / "stop_gt.csv")
    oth = pd.read_csv(CM.FROZEN / "stop_other_signs.csv") if (CM.FROZEN / "stop_other_signs.csv").stat().st_size > 5 else pd.DataFrame(columns=["unit", "pose", "x1", "y1", "x2", "y2"])

    def iou(b, g):
        ix = max(0, min(b[2], g[2]) - max(b[0], g[0])); iy = max(0, min(b[3], g[3]) - max(b[1], g[1])); i = ix * iy
        u = (b[2] - b[0]) * (b[3] - b[1]) + (g[2] - g[0]) * (g[3] - g[1]) - i
        return i / u if u > 0 else 0.0
    out = []
    Bg = {k_: g for k_, g in B.groupby(["unit", "fog", "session", "pose"])} if len(B) else {}
    Og = {k_: g for k_, g in oth.groupby(["unit", "pose"])}
    for d in sorted((CM.RENDERS / "stop").glob("*/fog*/session_*")):
        if not CM.done(d):
            continue
        unit, fog, ses = d.parent.parent.name, int(d.parent.name[3:]), d.name[-1]
        for r in gt[(gt.unit == unit) & (gt.eligible == 1)].itertuples():
            g = (r.gt_x1, r.gt_y1, r.gt_x2, r.gt_y2)
            b = Bg.get((unit, fog, ses, r.pose))
            best = max((iou((x.x1, x.y1, x.x2, x.y2), g) for x in b.itertuples()), default=0.0) if b is not None else 0.0
            rec = {"detector": det, "unit": unit, "fog": fog, "session": ses, "pose": r.pose, "distance_m": r.distance_m, "best_iou_any": best}
            for op, t in CM.THR[det].items():
                acc = b[b.confidence >= t] if b is not None else pd.DataFrame()
                ious = [iou((x.x1, x.y1, x.x2, x.y2), g) for x in acc.itertuples()]
                spur = [x for x, i in zip(acc.itertuples(), ious) if i < 0.1]
                ob = Og.get((unit, r.pose))
                sig = sum(1 for x in spur if ob is not None and any(iou((x.x1, x.y1, x.x2, x.y2), (o.x1, o.y1, o.x2, o.y2)) >= 0.1 for o in ob.itertuples()))
                rec.update({f"miss_{op}": int(not any(i >= 0.5 for i in ious)), f"spur_{op}": int(len(spur) > 0),
                            f"spur_signage_{op}": int(sig > 0), f"spur_background_{op}": int(len(spur) - sig > 0)})
            out.append(rec)
    return pd.DataFrame(out)


@gate("PG8_stop_gt_quality")
def _():
    from PIL import Image
    gt = pd.read_csv(CM.FROZEN / "stop_gt.csv")
    cov = []
    for r in gt[gt.eligible == 1].itertuples():
        p = CM.batch_dir("seg", r.unit, 0, "A") / f"{r.pose:03d}.png"
        if not p.exists():
            continue
        s = np.asarray(Image.open(p))[int(r.gt_y1):int(np.ceil(r.gt_y2)) + 1, int(r.gt_x1):int(np.ceil(r.gt_x2)) + 1]
        cov.append({"unit": r.unit, "pose": r.pose, "distance_m": r.distance_m, "sign_px_frac": float((s == 8).mean()) if s.size else 0.0})
    C = pd.DataFrame(cov); C.to_csv(A / "stop_gt_semantic_coverage.csv", index=False)
    det = []
    for d_ in ("yolo", "rfdetr"):
        if (CM.OUT / "inference" / f"stop_{d_}_pass1.csv").exists():
            det.append(stop_labels(d_))
    D = pd.concat(det) if det else pd.DataFrame()
    if len(D):
        D.to_csv(A / "stop_labels.csv", index=False)
    near = D[(D.fog == 0) & (D.session == "A") & D.distance_m.between(10, 30)] if len(D) else D
    hit = near.groupby(["unit", "pose"]).best_iou_any.max() if len(near) else pd.Series(dtype=float)
    res = {"eligible_poses": int(gt.eligible.sum()), "semantic_checked": len(C),
           "median_coverage": float(C.sign_px_frac.median()) if len(C) else None,
           "share_coverage_gt0": float((C.sign_px_frac > 0).mean()) if len(C) else None,
           "detector_best_iou>=0.5_share_10_30m_clear": float((hit >= 0.5).mean()) if len(hit) else None,
           "per_unit_eligible": gt.groupby("unit").eligible.sum().to_dict()}
    if len(D):
        res["labels_by_unit_detector_fog"] = D.groupby(["detector", "unit", "fog", "session"])[[c for c in D.columns if c.startswith(("miss_", "spur"))]].sum().reset_index().to_dict("records")
    res["PASS"] = bool(len(C) and res["median_coverage"] >= 0.2 and res["share_coverage_gt0"] >= 0.9 and len(hit) and res["detector_best_iou>=0.5_share_10_30m_clear"] >= 0.8)
    return res


@gate("PG9_inference")
def _():
    files = {f"lane_{m}": ("lane", m) for m in ("ufld", "clrnet", "laneatt")} | {f"stop_{d}": ("stop", d) for d in ("yolo", "rfdetr")}
    out = {}
    for k in files:
        a, b = CM.OUT / "inference" / f"{k}_pass1.csv", CM.OUT / "inference" / f"{k}_pass2.csv"
        out[k] = {"pass1": a.exists(), "pass2": b.exists(), "identical": bool(a.exists() and b.exists() and csv_sha(a) == csv_sha(b)),
                  "rows": int(sum(1 for _ in open(a)) - 1) if a.exists() else 0}
    return {"models": out, "PASS": bool(all(v["identical"] and v["rows"] > 0 for v in out.values()))}


def resources():
    t = []
    for d in (CM.RENDERS).glob("*/*/fog*/session_*"):
        if CM.done(d):
            j = CM.read_json(d / "DONE"); t.append({"kind": d.parts[-4], "seconds": j["seconds"], "frames": j["frames"], "gpu": j["gpu"]})
    T = pd.DataFrame(t)
    if not len(T):
        return {}
    spr = T[T.kind != "seg"].seconds.sum() / T[T.kind != "seg"].frames.sum()
    full = {"G1_screen": 3200, "lane": 19600, "lane_repeats": 3920, "stop": 16600, "stop_semantic": 9 * 2 * 110}
    return {"measured_s_per_render_per_gpu_incl_load": float(spr), "batches": len(T),
            "full_run_renders": sum(full.values()), "full_run_gpu_hours": float(sum(full.values()) * spr / 3600),
            "full_run_wall_h_on_2_gpus": float(sum(full.values()) * spr / 3600 / 2), "storage_gb_est": float(sum(full.values()) * 0.89 / 1000)}


R = resources()
core = ["PG1_freeze", "PG2_render_complete", "PG3_render_reproducibility", "PG4_lane_gt_consistency", "PG5_label_stability",
        "PG6_lane_model_sanity", "PG8_stop_gt_quality", "PG9_inference"]
go = all(G.get(k, {}).get("PASS") for k in core)
CM.write_json(A / "pilot_gates.json", {"utc": CM.now(), "gates": G, "resources": R, "GO": go})
lines = ["# M1 v2 validation pilot report", "", f"Generated {CM.now()} from saved outputs (`results_continuation/m1v2/`).", "",
         "| Gate | PASS | key facts |", "|---|---|---|"]
for k, v in G.items():
    facts = {kk: vv for kk, vv in v.items() if kk not in ("PASS", "trace", "table", "summary", "labels_by_unit_detector_fog", "per_unit_model", "models", "eligible_cells_by_unit_target")}
    lines.append(f"| {k} | {'PASS' if v.get('PASS') else 'FAIL'} | {json.dumps(facts, default=str)[:400]} |")
lines += ["", f"**Resources (measured):** `{json.dumps(R, default=str)}`", "",
          f"**Automatic go/no-go (core gates {', '.join(core)}): {'GO' if go else 'NO-GO'}** "
          "(PG7 informational; Town07 units are expected to fail PG3/PG5 and are excluded from those gates by the G1 rule).", "",
          "Details: `analysis/pilot_gates.json`, tables in `analysis/`."]
(CM.OUT / "PILOT_REPORT.md").write_text("\n".join(lines))
print("\n".join(lines))
