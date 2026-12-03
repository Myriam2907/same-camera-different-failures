"""POST-HOC §7 completion for STOP (env scdf-ufld; frozen M0 code imported unmodified).
1. Reproduction gate: re-run detector boxes must reproduce the frozen M0 STOP labels (miss / spurious).
2. New published model-dependent scores (only if the gate passes for that detector):
     stop_maha        Mahalanobis distance of backbone GAP features to clear frames of the other 4 trials
                      (Lee et al. 2018, single Gaussian, Ledoit-Wolf shrinkage)
     stop_energy_top  energy -logsumexp(class logits) of the top STOP-scoring anchor/query
                      (Liu et al. 2020 energy, ADAPTED to a detector query; higher = riskier)
3. Post-hoc label split of the frozen spurious label (frozen saved boxes, v2 fpb-0.05 thresholds):
     stop_spursig_<det>  accepted box with IoU<0.1 in the ego-irrelevant signage region (rear of a cross-street STOP
                         sign + yield sign: x_c<300, y_c 300-385, sample>=118; validated visually, stop_gt_check/)
     stop_spurbg_<det>   accepted box with IoU<0.1 anywhere else (background: facade, fog, other)
4. Full M0 evaluation (strata, support rule, AUROC/AUPRC, risk-coverage, alert budgets) for STOP targets.
Usage: python stop_eval_ext.py <run>
"""
import glob
import json
import sys
from pathlib import Path

REPO = Path.home() / "Do_with_collected_data/scdf"
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from continuation.monitoring import m0 as M0  # noqa: E402
from continuation.monitoring_ext import m0_ext_eval as X  # noqa: E402  (new image-level scores, ledoit_wolf)

SM = REPO / "results_continuation/stop_monitoring"
M0R = REPO / "results_continuation/monitoring/m0/run_1"
KEY = ["severity", "trial", "sample_id"]
THR = {"yolo": 0.034, "rfdetr": 0.292}           # v2 fpb_0.05 (thresholds_frozen.json, server_v2)


def gt_table():
    rows = []
    for s in M0.SEVS:
        for t in M0.TRIALS:
            d = "stop3_clear_0_drift_0p75_trial_%d" % t if s == 0 else f"stop3_fog_{s}_drift_0p75_trial_{t}"
            f = pd.read_csv(REPO / f"data/recordings/{d}/frames.csv")
            rows.append(f[["sample_id", "sign_bbox_x1", "sign_bbox_y1", "sign_bbox_x2", "sign_bbox_y2"]].assign(severity=s, trial=t))
    return pd.concat(rows)


def iou(b, g):
    ix = np.clip(np.minimum(b[:, 2], g[2]) - np.maximum(b[:, 0], g[0]), 0, None)
    iy = np.clip(np.minimum(b[:, 3], g[3]) - np.maximum(b[:, 1], g[1]), 0, None)
    inter = ix * iy
    return inter / ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) + (g[2] - g[0]) * (g[3] - g[1]) - inter)


def labels_from_boxes(B, G, thr, frames):
    out = []
    Gi = G.set_index(KEY)
    Bg = {k: g for k, g in B.groupby(KEY)}
    for k in frames.itertuples(index=False):
        k = tuple(k)
        g = Gi.loc[k][["sign_bbox_x1", "sign_bbox_y1", "sign_bbox_x2", "sign_bbox_y2"]].to_numpy(float)
        b = Bg.get(k)
        acc = b[b.confidence >= thr] if b is not None else pd.DataFrame(columns=["x1", "y1", "x2", "y2"])
        ii = iou(acc[["x1", "y1", "x2", "y2"]].to_numpy(float), g) if len(acc) else np.zeros(0)
        cx = ((acc.x1 + acc.x2) / 2).to_numpy() if len(acc) else np.zeros(0)
        cy = ((acc.y1 + acc.y2) / 2).to_numpy() if len(acc) else np.zeros(0)
        sp = ii < 0.1
        sig = sp & (cx < 300) & (cy >= 300) & (cy <= 385) & (k[2] >= 118)
        out.append({"severity": k[0], "trial": k[1], "sample_id": k[2], "miss": int(not (ii >= 0.5).any()),
                    "spur": int(sp.any()), "spursig": int(sig.any()), "spurbg": int((sp & ~sig).any())})
    return pd.DataFrame(out)


def main(run):
    out = SM / f"eval_run_{run}"
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    lab = pd.read_csv(M0R / "labels.csv")
    G = gt_table()
    res = {}
    stop_new, gate = [], {}
    for det in ("yolo", "rfdetr"):
        fz = lab[lab.target == f"stop_miss_{det}"][KEY + ["distance_m"]]
        # ---- reproduction gate (re-run boxes vs frozen labels)
        rb = pd.read_csv(SM / f"features_{det}/boxes.csv")
        rl = labels_from_boxes(rb, G, THR[det], fz[KEY])
        ref = lab[lab.target.isin([f"stop_miss_{det}", f"stop_spur_{det}"])].pivot_table(index=KEY, columns="target", values="fail").reset_index()
        j = rl.merge(ref, on=KEY)
        gate[det] = {"frames": len(j), "miss_agree": int((j.miss == j[f"stop_miss_{det}"]).sum()),
                     "spur_agree": int((j.spur == j[f"stop_spur_{det}"]).sum())}
        gate[det]["agreement"] = min(gate[det]["miss_agree"], gate[det]["spur_agree"]) / len(j)
        gate[det]["PASS"] = bool(gate[det]["agreement"] >= 0.99)
        # ---- frozen-box derived labels (saved raw boxes; the reference outputs)
        sb = pd.concat([pd.read_csv(f) for f in glob.glob(str(REPO / f"results/final/stop_{det}/*_raw_boxes.csv"))])
        sb["severity"] = sb.dataset.str.extract(r"fog(\d+)")[0].fillna(0).astype(int)
        sb["trial"] = sb.dataset.str[-1].astype(int)
        fl = labels_from_boxes(sb, G, THR[det], fz[KEY]).merge(fz, on=KEY)
        jj = fl.merge(ref, on=KEY)
        gate[det]["frozen_box_labels_reproduce_M0"] = {"miss": int((jj.miss == jj[f"stop_miss_{det}"]).sum()),
                                                        "spur": int((jj.spur == jj[f"stop_spur_{det}"]).sum()), "frames": len(jj)}
        for name in ("spursig", "spurbg"):
            lab = pd.concat([lab, fl.assign(target=f"stop_{name}_{det}", fail=fl[name], near_tie=False, missing_right=0, missing_both=0)
                             [lab.columns]], ignore_index=True)
        # ---- new scores
        pf = pd.read_csv(SM / f"features_{det}/per_frame.csv")
        Fe = np.load(SM / f"features_{det}/features.npy")
        maha = np.zeros(len(pf))
        for t in M0.TRIALS:
            cal = ((pf.severity == 0) & (pf.trial != t)).to_numpy(); tg = (pf.trial == t).to_numpy()
            cov, _ = X.ledoit_wolf(Fe[cal]); P = np.linalg.inv(cov); D = Fe[tg] - Fe[cal].mean(0)
            maha[tg] = np.sqrt(np.einsum("ij,jk,ik->i", D, P, D))
        sc = pf[KEY].assign(detector=det, stop_maha=maha, stop_energy_top=-pf.neg_energy_top)
        if not gate[det]["PASS"]:
            sc[["stop_maha", "stop_energy_top"]] = np.nan        # not used if the re-run does not reproduce the labels
        stop_new.append(sc)
    res["reproduction_gate"] = gate
    SN = pd.concat(stop_new)
    SN.to_csv(out / "new_stop_scores.csv", index=False)
    M0.MONITORS.update(X.NEW)
    M0.MONITORS.update({"stop_maha": ("model_dependent", True, False, "stop"), "stop_energy_top": ("model_dependent", True, False, "stop")})
    img = pd.read_csv(M0R / "scores_image.csv")
    img_new, _, _ = X.new_scores()
    stops = pd.read_csv(M0R / "scores_stop_model.csv")
    seed = M0.PROTOCOL["random_seed"]
    acc = {n: [] for n in ("metrics", "riskcov", "trialvar", "alerts")}
    for target in sorted(t for t in lab.target.unique() if t.startswith("stop")):
        det = target.split("_")[-1]
        x = lab[lab.target == target].reset_index(drop=True)
        x = x.merge(img, on=KEY, how="left").merge(img_new, on=KEY, how="left")
        x = x.merge(stops[stops.detector == det].drop(columns="detector"), on=KEY, how="left")
        x = x.merge(SN[SN.detector == det].drop(columns="detector"), on=KEY, how="left")
        x["distance_oracle"] = x.distance_m if target.startswith("stop_miss") else -x.distance_m
        x["fog_oracle"] = x.severity.astype(float)
        x["random"] = np.random.default_rng(seed).random(len(x))
        mt, rc, tv, ab, z = M0.evaluate_target(x, target, seed)
        for n, v in (("metrics", mt), ("riskcov", rc), ("trialvar", tv), ("alerts", ab)):
            acc[n].append(v)
        keep = KEY + ["distance_m", "fail", "band"] + [m for m in M0.monitors_for(target) if m in z.columns]
        z[keep].to_csv(out / f"z_{target}.csv.gz", index=False)
    for n, v in acc.items():
        pd.concat(v, ignore_index=True).to_csv(out / f"{n}.csv", index=False)
    new = pd.concat(acc["metrics"]); old = pd.read_csv(M0R / "metrics.csv")
    jo = old[old.target.str.startswith("stop") & old.monitor.notna()].merge(new, on=["target", "stratum", "key", "monitor"], suffixes=("_o", "_n"))
    res["regression_vs_m0_run1"] = {"rows_old": int((old.target.str.startswith("stop") & old.monitor.notna()).sum()), "matched": len(jo),
                                    "max_abs_diff_auroc": float((jo.auroc_o - jo.auroc_n).abs().max()),
                                    "max_abs_diff_auprc": float((jo.auprc_o - jo.auprc_n).abs().max())}
    lab[lab.target.str.contains("spursig|spurbg")].to_csv(out / "derived_spurious_labels.csv", index=False)
    res["derived_label_counts"] = lab[lab.target.str.contains("spursig|spurbg")].groupby("target").fail.agg(["sum", "size"]).to_dict("index")
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
