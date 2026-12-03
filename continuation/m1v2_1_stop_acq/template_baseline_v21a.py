"""M1 v2.1-STOP template baseline - DESCRIPTIVE ONLY (approved 2026-11-21; outside the frozen H-S1..H-S3 tests and outside
the frozen STOP analysis). Frozen runtime detector sign/template_stop.raw_template_match (masked colour TM_CCORR_NORMED,
36 scales, frozen search region) with the authentic frozen template + mask fetched from Git LFS (evidence/template_lfs/
verification.json: sha256 == LFS oid, size == pointer size) and the frozen clear-calibrated threshold 0.9361992478370667
(results/sign_template_iou/summary.csv 'frozen_threshold'); accepted iff best score >= threshold (template_stop.py rule).
  infer <pass> : CPU over the acquisition renders -> inference/stop_template_pass<k>.csv (best box + score per frame)
  analyze      : descriptive labels (same definitions as analyze_stop_v21a.labels), flips A vs B at fog 0/60, miss by
                 distance band x fog, spurious rate, over the encounters kept after SG2 (read from stop_results.json)
                 -> analysis/template_descriptive.json
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.home() / "Do_with_collected_data/scdf"
OUT = REPO / "results_continuation/m1v2_1_stop_acq"
LFS = OUT / "evidence/template_lfs"
THR = 0.9361992478370667
FOGS = [0, 15, 30, 45, 60, 75, 90]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def infer(k):
    import cv2
    out = OUT / "inference" / f"stop_template_pass{k}.csv"
    if out.exists():
        print("exists", out); return
    ver = json.loads((LFS / "verification.json").read_text())
    for o in ver["objects"]:
        assert o["match"] and sha(LFS / "objects" / o["file"]) == o["oid"], f"template object {o['file']} fails verification"
    sys.path.insert(0, str(REPO / "sign"))
    import template_stop as TS
    t = cv2.imread(str(LFS / "objects/stop_template.png"))
    m = cv2.imread(str(LFS / "objects/stop_template_mask.png"), cv2.IMREAD_GRAYSCALE)
    F = pd.read_csv(OUT / "frozen/acq_frames.csv")
    rows, t0 = [], time.time()
    for unit, g in F.groupby("unit"):
        for fog in FOGS:
            for ses in (["A", "B"] if fog in (0, 60) else ["A"]):
                d = OUT / "renders" / unit / f"fog{fog:02d}" / f"session_{ses}"
                assert (d / "DONE").exists(), d
                for pose in sorted(g.pose.astype(int)):
                    c = TS.raw_template_match(cv2.imread(str(d / f"{pose:03d}.png")), t, m)
                    rows.append({"detector": "template", "unit": unit, "fog": fog, "session": ses, "pose": pose,
                                 "x1": c["x"] if c else np.nan, "y1": c["y"] if c else np.nan,
                                 "x2": c["x"] + c["w"] if c else np.nan, "y2": c["y"] + c["h"] if c else np.nan,
                                 "confidence": c["score"] if c else -1.0})
        print(unit, "done", len(rows), flush=True)
    tmp = out.with_suffix(".tmp"); pd.DataFrame(rows).to_csv(tmp, index=False); tmp.rename(out)
    print(f"template pass {k}: {len(rows)} frames, {(time.time() - t0) / len(rows):.3f} s/frame")


def iou(b, g):
    ix = max(0, min(b[2], g[2]) - max(b[0], g[0])); iy = max(0, min(b[3], g[3]) - max(b[1], g[1])); i = ix * iy
    u = (b[2] - b[0]) * (b[3] - b[1]) + (g[2] - g[0]) * (g[3] - g[1]) - i
    return i / u if u > 0 else 0.0


def analyze():
    R = json.loads((OUT / "analysis/stop_results.json").read_text())
    keep = R["after_SG2"]["encounters"]
    F = pd.read_csv(OUT / "frozen/acq_frames.csv"); O = pd.read_csv(OUT / "frozen/acq_other_signs.csv")
    Bx = pd.read_csv(OUT / "inference/stop_template_pass1.csv").set_index(["unit", "fog", "session", "pose"])
    Og = {k: [(r.x1, r.y1, r.x2, r.y2) for r in g.itertuples()] for k, g in O.groupby(["unit", "pose"])}
    out = []
    for r in F.itertuples():
        g = (r.gt_x1, r.gt_y1, r.gt_x2, r.gt_y2)
        for fog in FOGS:
            for ses in (["A", "B"] if fog in (0, 60) else ["A"]):
                b = Bx.loc[(r.unit, fog, ses, int(r.pose))]
                acc = b.confidence >= THR and np.isfinite(b.x1)
                i = iou((b.x1, b.y1, b.x2, b.y2), g) if acc else 0.0
                spur = bool(acc and i < 0.1)
                sig = bool(spur and any(iou((b.x1, b.y1, b.x2, b.y2), o) >= 0.1 for o in Og.get((r.unit, int(r.pose)), [])))
                out.append({"unit": r.unit, "fog": fog, "session": ses, "pose": int(r.pose), "distance_m": r.distance_m,
                            "miss": int(not (acc and i >= 0.5)), "spur": int(spur), "spur_signage": int(sig)})
    L = pd.DataFrame(out); L.to_csv(OUT / "analysis/template_labels_v21a.csv.gz", index=False)
    fl = []
    for (u, fog), g in L[L.fog.isin([0, 60])].groupby(["unit", "fog"]):
        for lab in ("miss", "spur"):
            w = g.pivot_table(index="pose", columns="session", values=lab)
            fl.append({"unit": u, "fog": int(fog), "label": lab, "flips": int((w.A != w.B).sum())})
    A = L[(L.session == "A") & L.unit.isin(keep)].assign(band=lambda x: pd.cut(x.distance_m, [0, 15, 25, 40, 60], right=False))
    band = A.groupby(["band", "fog"], observed=True).miss.mean().round(4).unstack().rename(index=str).to_dict("index")
    b25 = A[A.distance_m.between(25, 40)].groupby(["unit", "fog"]).miss.mean().unstack()
    res = {"status": "DESCRIPTIVE ONLY (not part of H-S1..H-S3)", "threshold": THR, "encounters": keep,
           "pass1_pass2_identical": sha(OUT / "inference/stop_template_pass1.csv") == sha(OUT / "inference/stop_template_pass2.csv"),
           "flips_A_vs_B": fl, "total_flips": int(sum(x["flips"] for x in fl)),
           "miss_by_band_fog": band, "miss_25_40_mean_over_fogs_median_encounter": float(b25.mean(axis=1).median()),
           "miss_25_40_fog0_vs_fog60_75_90_mean": [float(b25[0].mean()), float(b25[[60, 75, 90]].mean(axis=1).mean())],
           "spur_frame_rate": float(A.spur.mean()), "signage_share_of_spurious": float(A.spur_signage.sum() / max(1, A.spur.sum()))}
    (OUT / "analysis/template_descriptive.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "flips_A_vs_B"}, indent=1))


if __name__ == "__main__":
    infer(sys.argv[2]) if sys.argv[1] == "infer" else analyze()
