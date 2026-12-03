"""Section 8 follow-up F2 (EXPLORATORY, post-hoc, read-only): YOLO26s vs RF-DETR-L at empirically matched
false-positive rates on the 14 independent STOP encounters that remain after SG2.

This does NOT replace or reinterpret the frozen H-S1 (results_continuation/m1v2_1_stop_acq/analysis/stop_results.json).
Thresholds here are chosen ON THE EVALUATION SCENES (in-sample) - exploratory by construction.

Inputs (frozen, read-only): inference/stop_{yolo,rfdetr}_pass1.csv (all boxes, conf >= 0.001), frozen/acq_frames.csv (GT
boxes), frozen/acq_other_signs.csv, analysis/stop_results.json (encounter set after SG2, frozen per-encounter values).
Label definitions identical to the frozen analyze_stop_v21a.py: miss = no box with conf >= t and IoU >= 0.5 to the ego GT
box; spurious box = conf >= t and IoU < 0.1 to the GT box; signage = spurious box with IoU >= 0.1 to a projected
ego-irrelevant sign. Session A, all 7 fogs, 30 poses per encounter.
FP metrics (calibration): FPB = spurious boxes per frame (primary); SFR = spurious-frame rate; FPB_nonsig = spurious boxes
NOT on projected signage per frame; FPB_unmatched = boxes with IoU < 0.5 to the GT box per frame.
Matching rule (primary): for a target rate r, each detector uses the most permissive threshold whose FP rate <= r.
Effect: per encounter D = RF-DETR - YOLO miss rate at 25-40 m, mean over the 7 fogs (same statistic as H-S1);
exact two-sided sign test (ties dropped; UNADJUSTED, exploratory), encounter bootstrap 95 % CI with thresholds fixed and
with thresholds re-calibrated inside each resample. Writes only results_continuation/section8_followup/stop/.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

RC = Path.home() / "Do_with_collected_data/scdf/results_continuation"
S = RC / "m1v2_1_stop_acq"
OUT = RC / "section8_followup/stop"
OUT.mkdir(parents=True, exist_ok=True)
FOGS = [0, 15, 30, 45, 60, 75, 90]
BANDS = {"8-25": (0, 25), "25-40": (25, 40), "40-60": (40, 60)}
FROZEN_THR = {"yolo": {"original": 0.041, "fpb_0.05": 0.034}, "rfdetr": {"original": 0.043, "fpb_0.05": 0.292}}
SEED, B, B_RECAL = 20261123, 10000, 2000
PINNED = {"stop_results.json": "83b328c131e255f915c75a2bd17ae52a934447236a587af776b5deb19f04542a",
          "stop_yolo_pass1.csv": "bf84ae2bf4a9bcbec875853f261360f74d16bb49d5462ccd5a9598b40215c64b",
          "stop_rfdetr_pass1.csv": "b32b8a9aa522c402c17773708033aa9993e831a5f64307a48ccc3d4d6b76f4b7",
          "acq_frames.csv": "e0941573b751fcfb68578d8240f28005d5499e816b154d48479a8c0dfbe1cd4e",
          "acq_other_signs.csv": "41c3db7b7a807f9d7e08b83bbb8df0de4d8d3da6cafddbe1ccb2e8bd3bb124ca"}
PATHS = {"stop_results.json": S / "analysis/stop_results.json", "stop_yolo_pass1.csv": S / "inference/stop_yolo_pass1.csv",
         "stop_rfdetr_pass1.csv": S / "inference/stop_rfdetr_pass1.csv", "acq_frames.csv": S / "frozen/acq_frames.csv",
         "acq_other_signs.csv": S / "frozen/acq_other_signs.csv"}
for k, p in PATHS.items():
    assert hashlib.sha256(p.read_bytes()).hexdigest() == PINNED[k], f"{k} changed"

R = json.loads(PATHS["stop_results.json"].read_text())
UNITS = sorted(R["after_SG2"]["encounters"])
assert len(UNITS) == 14
FR = pd.read_csv(PATHS["acq_frames.csv"])
FR = FR[FR.unit.isin(UNITS)]
OS = pd.read_csv(PATHS["acq_other_signs.csv"])
OSg = {k: g[["x1", "y1", "x2", "y2"]].to_numpy() for k, g in OS.groupby(["unit", "pose"])}


def iou_many(b, G):
    ix = np.clip(np.minimum(b[:, None, 2], G[None, :, 2]) - np.maximum(b[:, None, 0], G[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(b[:, None, 3], G[None, :, 3]) - np.maximum(b[:, None, 1], G[None, :, 1]), 0, None)
    i = ix * iy
    u = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[:, None] + ((G[:, 2] - G[:, 0]) * (G[:, 3] - G[:, 1]))[None, :] - i
    return np.where(u > 0, i / np.where(u > 0, u, 1), 0.0)


# ---- per detector: frame table (max matching conf) and box table (spurious / signage / unmatched)
frames = FR[["unit", "pose", "distance_m", "gt_x1", "gt_y1", "gt_x2", "gt_y2"]].merge(pd.DataFrame({"fog": FOGS}), how="cross")
frames["fid"] = np.arange(len(frames))
NF = len(frames)
assert NF == 14 * 30 * 7
D = {}
for det in ["yolo", "rfdetr"]:
    bx = pd.read_csv(PATHS[f"stop_{det}_pass1.csv"])
    bx = bx[(bx.session == "A") & bx.unit.isin(UNITS)].merge(frames, on=["unit", "pose", "fog"], how="inner")
    b = bx[["x1", "y1", "x2", "y2"]].to_numpy()
    g = bx[["gt_x1", "gt_y1", "gt_x2", "gt_y2"]].to_numpy()
    ix = np.clip(np.minimum(b[:, 2], g[:, 2]) - np.maximum(b[:, 0], g[:, 0]), 0, None)
    iy = np.clip(np.minimum(b[:, 3], g[:, 3]) - np.maximum(b[:, 1], g[:, 1]), 0, None)
    inter = ix * iy
    uni = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) + (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]) - inter
    bx["iou_gt"] = np.where(uni > 0, inter / np.where(uni > 0, uni, 1), 0.0)
    sig = np.zeros(len(bx), bool)
    for (u, p), idx in bx.groupby(["unit", "pose"]).indices.items():
        G = OSg.get((u, int(p)))
        if G is not None and len(G):
            sig[idx] = (iou_many(b[idx], G) >= 0.1).any(1)
    bx["spur"] = bx.iou_gt < 0.1
    bx["signage"] = bx.spur & sig
    bx["match"] = bx.iou_gt >= 0.5
    mm = bx[bx.match].groupby("fid").confidence.max()
    fr = frames.copy()
    fr["mconf"] = fr.fid.map(mm).fillna(-1.0)
    fr["maxspur"] = fr.fid.map(bx[bx.spur].groupby("fid").confidence.max()).fillna(-1.0)
    D[det] = {"frames": fr, "boxes": bx[["fid", "unit", "fog", "confidence", "spur", "signage", "match", "iou_gt"]]}

# candidate thresholds: every observed confidence + one above all (accept nothing)
for det in D:
    c = np.unique(D[det]["boxes"].confidence.to_numpy())
    D[det]["grid"] = np.concatenate([c, [1.0 + 1e-9]])

EU = {u: i for i, u in enumerate(UNITS)}


def per_enc_tables(det):
    """Matrices over the threshold grid, per encounter: FP counts (4 metrics), frame counts, band miss (per fog)."""
    grid = D[det]["grid"]; fr = D[det]["frames"]; bx = D[det]["boxes"]
    T = len(grid); E = len(UNITS)
    cnt = {k: np.zeros((E, T)) for k in ["FPB", "FPB_nonsig", "FPB_unmatched", "SFR"]}
    nfr = np.zeros(E); nfr_fog0 = np.zeros(E)
    cnt0 = {k: np.zeros((E, T)) for k in cnt}
    miss = {bn: np.full((E, len(FOGS), T), np.nan) for bn in BANDS}
    for u, e in EU.items():
        bu = bx[bx.unit == u]; fu = fr[fr.unit == u]
        nfr[e] = len(fu); nfr_fog0[e] = (fu.fog == 0).sum()
        for sub, C in ((bu, cnt), (bu[bu.fog == 0], cnt0)):
            for k, sel in (("FPB", sub.spur), ("FPB_nonsig", sub.spur & ~sub.signage), ("FPB_unmatched", sub.iou_gt < 0.5)):
                v = np.sort(sub.confidence[sel].to_numpy())
                C[k][e] = len(v) - np.searchsorted(v, grid, side="left")          # count conf >= t
            fsub = fu if sub is bu else fu[fu.fog == 0]
            v = np.sort(fsub.maxspur.to_numpy())
            C["SFR"][e] = len(v) - np.searchsorted(v, grid, side="left")
        for bn, (lo, hi) in BANDS.items():
            for j, fg in enumerate(FOGS):
                m = np.sort(fu[(fu.fog == fg) & (fu.distance_m >= lo) & (fu.distance_m < hi)].mconf.to_numpy())
                if len(m):
                    miss[bn][e, j] = np.searchsorted(m, grid, side="left") / len(m)    # share with mconf < t
    return {"cnt": cnt, "cnt0": cnt0, "nfr": nfr, "nfr0": nfr_fog0, "miss": miss}


TB = {d: per_enc_tables(d) for d in D}


def rate(det, metric, idx=None, fog0=False):
    t = TB[det]; idx = np.arange(len(UNITS)) if idx is None else idx
    c = (t["cnt0"] if fog0 else t["cnt"])[metric][idx].sum(0); n = (t["nfr0"] if fog0 else t["nfr"])[idx].sum()
    return c / n


def thr_for(det, metric, r, idx=None, fog0=False, rule="le"):
    fp = rate(det, metric, idx, fog0); grid = D[det]["grid"]
    if rule == "le":
        ok = np.nonzero(fp <= r + 1e-12)[0]
        k = ok[0]                                    # most permissive (lowest t) within budget; fp is non-increasing
    else:                                            # nearest achievable rate
        k = int(np.argmin(np.abs(fp - r)))
    return k, float(grid[k]), float(fp[k])


def enc_miss(det, k, band="25-40", idx=None):
    m = TB[det]["miss"][band][:, :, k]
    m = m if idx is None else m[idx]
    return np.nanmean(m, axis=1)                      # mean over fogs of per-fog rates (H-S1 statistic)


def sign_test(d):
    d = np.asarray(d); pos, neg = int((d > 1e-12).sum()), int((d < -1e-12).sum()); n = pos + neg
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(pos, neg) + 1)) / 2 ** n) if n else 1.0
    return pos, neg, len(d) - n, p


rng = np.random.default_rng(SEED)


def boot_fixed(d):
    d = np.asarray(d); idx = rng.integers(0, len(d), (B, len(d)))
    m = d[idx].mean(1); return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def k_of(det, t):
    return int(np.searchsorted(D[det]["grid"], t, side="left"))


# ---- validation: reproduce the frozen H-S1 per-encounter values and spur-frame rates at the frozen thresholds
val = {}
for op in ["original", "fpb_0.05"]:
    for det in ["yolo", "rfdetr"]:
        k = k_of(det, FROZEN_THR[det][op])
        mine = dict(zip(UNITS, enc_miss(det, k)))
        frz = (R["hypotheses"]["H-S1"] if op == "fpb_0.05" else R["secondary_original_op_descriptive"]["H-S1"])["per_encounter"]
        val[f"{det}|{op}|max_abs_diff_vs_frozen_H-S1"] = max(abs(mine[u] - frz[u][det]) for u in UNITS)
        val[f"{det}|{op}|SFR"] = float(rate(det, "SFR")[k])
        val[f"{det}|{op}|SFR_frozen"] = R["descriptive"]["spurious_per_frame"][f"{det}|{op}"]["spur_frame_rate"]
        val[f"{det}|{op}|FPB"] = float(rate(det, "FPB")[k])
        val[f"{det}|{op}|FPB_nonsig"] = float(rate(det, "FPB_nonsig")[k])
        val[f"{det}|{op}|FPB_unmatched"] = float(rate(det, "FPB_unmatched")[k])
for k, v in val.items():
    if k.endswith("vs_frozen_H-S1"):
        assert v < 1e-3, (k, v)
    if k.endswith("|SFR"):
        assert abs(v - val[k + "_frozen"]) < 1e-9, (k, v)


def compare(ky, kr, label, extra=None):
    y, r = enc_miss("yolo", ky), enc_miss("rfdetr", kr)
    d = r - y; pos, neg, ties, p = sign_test(d)
    out = {"label": label, "thr_yolo": float(D["yolo"]["grid"][ky]), "thr_rfdetr": float(D["rfdetr"]["grid"][kr]),
           "mean_D": float(d.mean()), "median_D": float(np.median(d)), "boot_ci95_fixed_thr": boot_fixed(d),
           "yolo_better": pos, "rfdetr_better": neg, "ties": ties, "p_sign_two_sided_unadjusted": p,
           "per_encounter": {u: {"yolo": round(float(a), 4), "rfdetr": round(float(b), 4)} for u, a, b in zip(UNITS, y, r)}}
    for m in ["FPB", "SFR", "FPB_nonsig", "FPB_unmatched"]:
        out[f"{m}_yolo"] = float(rate("yolo", m)[ky]); out[f"{m}_rfdetr"] = float(rate("rfdetr", m)[kr])
    for bn in BANDS:
        out[f"pooled_miss_{bn}"] = {"yolo": float(np.nanmean(TB["yolo"]["miss"][bn][:, :, ky])),
                                    "rfdetr": float(np.nanmean(TB["rfdetr"]["miss"][bn][:, :, kr]))}
    if extra:
        out.update(extra)
    return out


res = {"label": "EXPLORATORY post-hoc; thresholds chosen in-sample on the evaluation scenes; does not replace frozen H-S1; "
                "p-values unadjusted", "inputs_sha256": PINNED, "units": UNITS, "n_frames_per_detector": NF,
       "validation_vs_frozen": val, "comparisons": []}

# A) anchors: each frozen fpb_0.05 detector threshold fixed, the other detector matched to its observed FPB
for anchor in ["rfdetr", "yolo"]:
    other = "yolo" if anchor == "rfdetr" else "rfdetr"
    ka = k_of(anchor, FROZEN_THR[anchor]["fpb_0.05"]); r = float(rate(anchor, "FPB")[ka])
    for rule in ["le", "nearest"]:
        ko, to, fo = thr_for(other, "FPB", r, rule=rule)
        ky, kr = (ko, ka) if anchor == "rfdetr" else (ka, ko)
        res["comparisons"].append(compare(ky, kr, f"anchor_{anchor}_fpb0.05_frozen__match_{other}_FPB_{rule}",
                                          {"target_FPB": r, "matching_abs_error": abs(fo - r)}))

# B) common target grid, both thresholds re-chosen (primary rule '<=', metric FPB); sensitivity metrics and fog-0 calibration
TARGETS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
for metric in ["FPB", "SFR", "FPB_nonsig", "FPB_unmatched"]:
    for fog0 in [False, True]:
        for r in TARGETS:
            ky, ty, fy = thr_for("yolo", metric, r, fog0=fog0)
            kr, tr, fr_ = thr_for("rfdetr", metric, r, fog0=fog0)
            c = compare(ky, kr, f"grid_{metric}_{'calib_fog0' if fog0 else 'calib_allfogs'}_target{r}",
                        {"metric": metric, "calibration": "fog0" if fog0 else "all_fogs", "target": r,
                         "calib_rate_yolo": fy, "calib_rate_rfdetr": fr_, "matching_abs_error": abs(fy - fr_)})
            res["comparisons"].append(c)

# C) leave-one-encounter-out calibration (FPB, all fogs): thresholds for encounter i chosen on the other 13
for r in TARGETS:
    y = np.zeros(14); rr = np.zeros(14); ths = []
    for i in range(14):
        idx = np.array([j for j in range(14) if j != i])
        ky, ty, _ = thr_for("yolo", "FPB", r, idx=idx); kr, tr, _ = thr_for("rfdetr", "FPB", r, idx=idx)
        y[i] = enc_miss("yolo", ky)[i]; rr[i] = enc_miss("rfdetr", kr)[i]; ths.append((ty, tr))
    d = rr - y; pos, neg, ties, p = sign_test(d)
    res["comparisons"].append({"label": f"LOEO_FPB_target{r}", "target": r, "thr_yolo_range": [min(t[0] for t in ths), max(t[0] for t in ths)],
                               "thr_rfdetr_range": [min(t[1] for t in ths), max(t[1] for t in ths)], "mean_D": float(d.mean()),
                               "median_D": float(np.median(d)), "boot_ci95_fixed_thr": boot_fixed(d), "yolo_better": pos,
                               "rfdetr_better": neg, "ties": ties, "p_sign_two_sided_unadjusted": p})

# D) bootstrap with threshold re-calibration inside each encounter resample (FPB, all fogs, rule '<=')
recal = {}
for r in TARGETS:
    ms = np.empty(B_RECAL)
    for b in range(B_RECAL):
        idx = rng.integers(0, 14, 14)
        ky, _, _ = thr_for("yolo", "FPB", r, idx=idx); kr, _, _ = thr_for("rfdetr", "FPB", r, idx=idx)
        ms[b] = (enc_miss("rfdetr", kr, idx=idx) - enc_miss("yolo", ky, idx=idx)).mean()
    recal[str(r)] = [float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))]
res["boot_ci95_recalibrated_FPB_allfogs"] = recal

# E) full operating curves (pooled over encounters, all fogs): FP metrics vs 25-40 m miss
for det in D:
    g = D[det]["grid"]; sel = np.unique(np.linspace(0, len(g) - 1, 400).astype(int))
    pd.DataFrame({"threshold": g[sel], **{m: rate(det, m)[sel] for m in ["FPB", "SFR", "FPB_nonsig", "FPB_unmatched"]},
                  **{f"miss_{bn}": np.nanmean(TB[det]["miss"][bn][:, :, sel], axis=(0, 1)) for bn in BANDS}}
                 ).to_csv(OUT / f"curve_{det}.csv", index=False)

(OUT / "stop_fp_matched_results.json").write_text(json.dumps(res, indent=1, default=float))
rows = [{k: v for k, v in c.items() if k != "per_encounter" and not isinstance(v, dict)} | {k: json.dumps(v) for k, v in c.items() if isinstance(v, dict) and k != "per_encounter"}
        for c in res["comparisons"]]
pd.DataFrame(rows).to_csv(OUT / "stop_fp_matched_table.csv", index=False)
print(json.dumps(val, indent=1))
print(pd.DataFrame(rows)[["label", "thr_yolo", "thr_rfdetr", "FPB_yolo", "FPB_rfdetr", "mean_D", "yolo_better", "rfdetr_better", "ties",
                          "p_sign_two_sided_unadjusted"]].to_string())
print(json.dumps(recal, indent=1))
