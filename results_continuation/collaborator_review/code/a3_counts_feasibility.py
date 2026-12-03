#!/usr/bin/env python3
"""Collaborator-review audit A3 (READ-ONLY on frozen evidence; writes only to results_continuation/collaborator_review/data).

Items 4, 6, 8: lane_reach/availability concordance, conditional-on-output monitoring (dev route), missing-vs-wrong counts on the
independent scenes, render/evaluation count reconciliation, and feasibility counts for an independent-scene monitor evaluation.
No model inference and no monitoring OUTCOME is computed on independent scenes: only counts of labels/outputs that already exist
in frozen analysis files (failure-type counts are the section8_followup quantities, recomputed here as counts only).
Run: ~/miniconda3/envs/scdf-ufld/bin/python -I a3_counts_feasibility.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.home() / "Do_with_collected_data/scdf"
RC = REPO / "results_continuation"
OUT = RC / "collaborator_review/data"
ACQ = RC / "m1v2_1_stop_acq"
LAN = RC / "m1v2_1a_lane_eval"
R1 = RC / "monitoring/m0/run_1"
sys.path.insert(0, str(REPO))
from continuation.monitoring import m0 as M0  # noqa: E402

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 300)
J = {}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- 1. lane_reach vs availability (dev)
def reach_concordance():
    an = pd.read_csv(RC / "lane_eval/l1/inference/pass_1/anchors_all_lanes.csv.gz")
    an = an[an.lane.isin([1, 2])]
    v = an[an.valid == 1].groupby(["severity", "trial", "sample_id", "lane"]).anchor_k.min().unstack().reindex(columns=[1, 2])
    reach = v.fillna(72).max(axis=1).rename("reach").reset_index()
    lab = pd.read_csv(R1 / "labels.csv")
    ay = an[(an.lane == 1) & (an.severity == 0) & (an.trial == 1) & (an.sample_id == 51)].set_index("anchor_k").anchor_y
    res = {}
    for t, row in (("lane_fail_25", 410), ("lane_fail_23", 415), ("lane_fail_21", 420), ("lane_fail_19", 426)):
        x = lab[lab.target == t].merge(reach, on=["severity", "trial", "sample_id"])
        kmax = int(ay[ay <= row].index.max())          # last anchor at or above the row (anchor y <= row y)
        pred_missing = (x.reach > kmax).astype(int)     # farthest valid anchor lies below the row
        tp = int(((pred_missing == 1) & (x.fail == 1)).sum()); fp = int(((pred_missing == 1) & (x.fail == 0)).sum())
        fn = int(((pred_missing == 0) & (x.fail == 1)).sum()); tn = int(((pred_missing == 0) & (x.fail == 0)).sum())
        res[t] = {"row_y": row, "last_anchor_k_at_or_above_row": kmax, "anchor_y_at_kmax": float(ay[kmax]), "rule": "reach > k  <=>  no valid anchor at or above the row", "TP": tp, "FP": fp, "FN": fn, "TN": tn}
    J["lane_reach_threshold_rule_vs_fail"] = res
    J["lane_reach_definition"] = ("per frame: for lanes 1 and 2, k_min = smallest anchor_k with valid==1 (valid = argmax of exist_row == 1, i.e. p_exist>0.5), 72 if none; "
                                  "lane_reach = max over the two lanes of k_min; anchor y = row_anchor*h (k=0 -> y=302.4 px, farther; k=71 -> y=720 px, nearest); "
                                  "higher = shortest-reaching lane starts nearer the camera = more likely failure. Source: continuation/monitoring/m0.py lane_model_scores() lines 308-336.")


# ----------------------------------------------------------------------------- 2. dev: monitoring conditional on output
def au(y, s):
    return M0.auroc(y, s), M0.auprc(y, s)


def conditional_on_output_dev():
    labels = pd.read_csv(R1 / "labels.csv"); stop = pd.read_csv(R1 / "scores_stop_model.csv"); k = ["severity", "trial", "sample_id"]
    F, B, thr = M0.stop_tables()
    rows = []
    for det in ("yolo", "rfdetr"):
        sp = labels[labels.target == f"stop_spur_{det}"].merge(stop[stop.detector == det].drop(columns="detector"), on=k)
        ms = labels[labels.target == f"stop_miss_{det}"][k + ["fail"]].rename(columns={"fail": "miss"})
        d = sp.merge(ms, on=k)
        e = d[d.stop_n_accepted > 0]
        # score here is max confidence (higher = more confident); the failure score is 1-conf (stop_maxconf_neg)
        r = {"detector": det, "scope": "frames with >=1 accepted box", "n": len(e), "spur_frames": int(e.fail.sum()), "miss_frames_with_box": int(e.miss.sum())}
        r["auroc_spur_maxconf_neg"], r["auprc_spur_maxconf_neg"] = au(e.fail, e.stop_maxconf_neg)
        r["auroc_spur_nacc"], r["auprc_spur_nacc"] = au(e.fail, e.stop_n_accepted)
        r["auroc_spur_unsupported"], r["auprc_spur_unsupported"] = au(e.fail, e.stop_unsupported)
        r["auroc_spur_img_contrast_full"] = None
        rows.append(r)
        # box level: accepted boxes (fpb_0.05) -> correct (IoU>=.5) vs spurious (IoU<.1); confidence predicts correctness
        b = B[(B.detector == det) & (B.confidence >= thr[det])]
        b = b[(b.iou_re >= 0.5) | (b.iou_re < 0.1)]
        b = b[b.merge(F[(F.detector == det) & (F.eligible == 1)][k].drop_duplicates(), on=k, how="left", indicator=True)._merge.eq("both").to_numpy()]
        y = (b.iou_re < 0.1).astype(int)
        rows.append({"detector": det, "scope": "accepted boxes (hit vs spurious), box-level", "n": len(b), "spur_frames": int(y.sum()), "miss_frames_with_box": None,
                     "auroc_spur_maxconf_neg": M0.auroc(y, 1 - b.confidence), "auprc_spur_maxconf_neg": M0.auprc(y, 1 - b.confidence)})
    T = pd.DataFrame(rows); T.to_csv(OUT / "A3_dev_stop_conditional_on_output.csv", index=False); print(T.round(3).to_string())


# ----------------------------------------------------------------------------- 3. independent lane: missing vs wrong counts
def indep_lane():
    L = pd.read_csv(LAN / "analysis/lane_labels_v21a.csv.gz")
    res = json.loads((LAN / "analysis/lane_results.json").read_text())
    routes = res["L-G6"]["routes"]
    A = L[(L.session == "A") & L.unit.isin(routes) & (L.inband == 1) & L.target_m.isin([21, 25, 30])].copy()
    A["missing_fail"] = ((A.fail == 1) & (A.available == 0)).astype(int); A["wrong_fail"] = ((A.fail == 1) & (A.available == 1)).astype(int)
    g = A.groupby(["model", "fog"]).agg(cells=("fail", "size"), fail=("fail", "sum"), missing=("missing_fail", "sum"), wrong=("wrong_fail", "sum")).reset_index()
    g.to_csv(OUT / "A3_indep_lane_inband_failure_types_by_model_fog.csv", index=False)
    pm = A.groupby(["model", "unit"]).agg(cells=("fail", "size"), fail=("fail", "sum"), missing=("missing_fail", "sum"), wrong=("wrong_fail", "sum")).reset_index()
    pm.to_csv(OUT / "A3_indep_lane_inband_failure_types_by_model_route.csv", index=False)
    # whole-route eligible cells (all distances) for reference
    Aall = L[(L.session == "A") & L.unit.isin(routes)]
    tot = {"rows_session_A_21routes_all_distances_per_model": {m: int(len(d)) for m, d in Aall.groupby("model")},
           "inband_21_30m_cells_per_model_per_fog": {m: int(len(d) // 7) for m, d in A.groupby("model")}}
    J["indep_lane_counts"] = tot
    print(g.pivot_table(index="fog", columns="model", values=["cells", "fail", "missing", "wrong"]).to_string())
    return routes, A


# ----------------------------------------------------------------------------- 4. independent STOP: no-box vs box-present misses
def indep_stop():
    res = json.loads((ACQ / "analysis/stop_results.json").read_text()); keep = res["after_SG2"]["encounters"]
    F = pd.read_csv(ACQ / "frozen/acq_frames.csv")
    rows = []
    for det in ("yolo", "rfdetr"):
        Bx = pd.read_csv(ACQ / f"inference/stop_{det}_pass1.csv"); Bx = Bx[Bx.session == "A"]
        Bg = {k: g for k, g in Bx.groupby(["unit", "fog", "pose"])}
        thr = {"original": {"yolo": 0.041, "rfdetr": 0.043}[det], "fpb_0.05": {"yolo": 0.034, "rfdetr": 0.292}[det]}
        for r in F[F.unit.isin(keep) & F.distance_m.between(25, 40)].itertuples():
            g = (r.gt_x1, r.gt_y1, r.gt_x2, r.gt_y2)
            for fog in (0, 15, 30, 45, 60, 75, 90):
                b = Bg.get((r.unit, fog, int(r.pose)))
                for op, t in thr.items():
                    acc = b[b.confidence >= t] if b is not None else None
                    n = 0 if acc is None else len(acc)
                    hit = 0
                    if n:
                        for x in acc.itertuples():
                            ix = max(0, min(x.x2, g[2]) - max(x.x1, g[0])); iy = max(0, min(x.y2, g[3]) - max(x.y1, g[1])); i = ix * iy
                            u = (x.x2 - x.x1) * (x.y2 - x.y1) + (g[2] - g[0]) * (g[3] - g[1]) - i
                            hit += int(i / u >= 0.5) if u > 0 else 0
                    rows.append({"detector": det, "op": op, "unit": r.unit, "fog": fog, "miss": int(hit == 0), "n_acc": n})
    D = pd.DataFrame(rows); D["miss_no_box"] = ((D.miss == 1) & (D.n_acc == 0)).astype(int); D["miss_box_present"] = ((D.miss == 1) & (D.n_acc > 0)).astype(int)
    s = D.groupby(["detector", "op"]).agg(frames_25_40m=("miss", "size"), misses=("miss", "sum"), miss_no_accepted_box=("miss_no_box", "sum"), miss_with_box_present=("miss_box_present", "sum")).reset_index()
    s.to_csv(OUT / "A3_indep_stop_25_40m_miss_types.csv", index=False); print(s.to_string())
    return keep


# ----------------------------------------------------------------------------- 5. counts reconciliation
def counts(routes, keep):
    man = pd.read_csv(RC / "m1v2_1_lane/frozen/route_manifest.csv")
    LG3 = pd.read_csv(LAN / "analysis/LG3_routes.csv")
    lane_png = {}
    base = RC / "m1v2_1a_lane/renders"
    tot = 0
    per_route = []
    for rt in sorted(p.name for p in base.iterdir() if p.is_dir()):
        n = sum(1 for _ in (base / rt).rglob("*.png")); tot += n; per_route.append((rt, n))
    pr = pd.DataFrame(per_route, columns=["route", "png"]).merge(man[["route", "analysis_role", "tier", "town"]], on="route", how="left")
    pr["in_21_hl_routes"] = pr.route.isin(routes)
    pr.to_csv(OUT / "A3_lane_render_counts_by_route.csv", index=False)
    by_role = pr.groupby(["analysis_role", "in_21_hl_routes"]).agg(routes=("route", "size"), pngs=("png", "sum")).reset_index()
    J["lane_render_png_total_in_renders_dir"] = int(tot); J["lane_png_by_role_and_hl_membership"] = by_role.to_dict("records")
    J["lane_route_roles"] = man.groupby("analysis_role").size().to_dict()
    J["lane_routes_excluded_L-G3"] = ["I116_Town06_straight"] if "I116_Town06_straight" in set(man.route) else []
    print(by_role.to_string(), tot)
    # STOP
    sb = ACQ / "renders"
    c = {"rgb_png": 0, "seg_png": 0, "csv": 0, "done": 0}
    for p in sb.rglob("*"):
        if p.is_file():
            if p.name.endswith("_seg.png"):
                c["seg_png"] += 1
            elif p.suffix == ".png":
                c["rgb_png"] += 1
            elif p.suffix == ".csv":
                c["csv"] += 1
            elif p.name == "DONE":
                c["done"] += 1
    c["all_files"] = sum(c.values())
    F = pd.read_csv(ACQ / "frozen/acq_frames.csv")
    comp = pd.read_csv(ACQ / "analysis/completeness.csv")
    c["acq_frames_rows"] = int(len(F)); c["encounters"] = int(F.unit.nunique()); c["completeness_rgb"] = int(comp.pngs.sum())
    c["session_A_rgb"] = int(comp[comp.session == "A"].pngs.sum()); c["session_B_rgb"] = int(comp[comp.session == "B"].pngs.sum())
    c["evaluated_frames_per_detector_session_A_14_encounters"] = int(len(keep) * 30 * 7)
    c["session_A_rgb_of_2_SG2_excluded_encounters"] = int((F.unit.nunique() - len(keep)) * 30 * 7)
    c["class_of_kept"] = F[F.unit.isin(keep)].groupby("unit")["class"].first().value_counts().to_dict()
    J["stop_render_file_counts"] = c; print(c)


# ----------------------------------------------------------------------------- 6. monitoring feasibility counts
def feasibility(routes, A):
    man = pd.read_csv(RC / "m1v2_1_lane/frozen/route_manifest.csv")
    F = pd.read_csv(ACQ / "frozen/acq_frames.csv")
    town_lane = man[man.route.isin(routes)].groupby("town").size().to_dict()
    keep = json.loads((ACQ / "analysis/stop_results.json").read_text())["after_SG2"]["encounters"]
    town_stop = F[F.unit.isin(keep)].groupby("unit").town.first().value_counts().to_dict()
    J["feasibility"] = {"lane_routes_by_town": town_lane, "stop_encounters_by_town_after_SG2": town_stop,
                        "lane_images_session_A_21_routes": int(len(routes) * 50 * 7), "lane_clear_images_21_routes_session_A_fog0": int(len(routes) * 50),
                        "stop_images_session_A_14_encounters": 14 * 30 * 7, "stop_clear_images_14_enc_session_A_fog0": 14 * 30}
    # failure counts per fog for UFLD in the in-band far cells (the confirmatory lane population) and per-route class balance
    u = A[A.model == "ufld"]
    f = u.groupby("fog").agg(cells=("fail", "size"), fail=("fail", "sum")).reset_index()
    # frame-level (pose-level) units: a pose is a frame; a frame has up to 3 in-band cells
    uf = u.groupby(["unit", "fog", "pose"]).fail.max().reset_index()
    fr = uf.groupby("fog").agg(frames=("fail", "size"), frames_with_fail=("fail", "sum")).reset_index()
    both = uf.groupby("unit").fail.agg(["sum", "size"]); both["nonfail"] = both["size"] - both["sum"]
    J["feasibility"]["ufld_inband_far_frames_by_fog"] = fr.to_dict("records")
    J["feasibility"]["routes_with_both_classes_ufld_any_fog"] = int(((both["sum"] > 0) & (both.nonfail > 0)).sum())
    print(fr.to_string())
    fr.to_csv(OUT / "A3_feas_ufld_inband_frames_by_fog.csv", index=False)
    # what is saved for scoring
    J["feasibility"]["saved_outputs"] = {
        "lane_inference_columns": list(pd.read_csv(LAN / "inference/lane_ufld_pass1.csv", nrows=1).columns),
        "stop_inference_columns": list(pd.read_csv(ACQ / "inference/stop_yolo_pass1.csv", nrows=1).columns),
        "stop_min_confidence_saved_yolo": float(pd.read_csv(ACQ / "inference/stop_yolo_pass1.csv").confidence.min()),
        "stop_min_confidence_saved_rfdetr": float(pd.read_csv(ACQ / "inference/stop_rfdetr_pass1.csv").confidence.min())}


def main():
    reach_concordance(); conditional_on_output_dev()
    routes, A = indep_lane(); keep = indep_stop()
    counts(routes, keep); feasibility(routes, A)
    J["inputs_sha256"] = {"lane_labels_v21a.csv.gz": sha(LAN / "analysis/lane_labels_v21a.csv.gz"), "lane_results.json": sha(LAN / "analysis/lane_results.json"),
                          "route_manifest.csv": sha(RC / "m1v2_1_lane/frozen/route_manifest.csv"), "acq_frames.csv": sha(ACQ / "frozen/acq_frames.csv"),
                          "stop_results.json": sha(ACQ / "analysis/stop_results.json"), "completeness.csv": sha(ACQ / "analysis/completeness.csv"),
                          "anchors_all_lanes.csv.gz": sha(RC / "lane_eval/l1/inference/pass_1/anchors_all_lanes.csv.gz")}
    (OUT / "A3_meta.json").write_text(json.dumps(J, indent=1, default=str))
    print(json.dumps(J, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
