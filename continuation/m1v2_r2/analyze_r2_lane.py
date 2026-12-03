"""r2 lane G1 stability screen analysis (CPU, pixel only - no model output).
G1 (frozen in diag_plan / protocol): per route and fog (0, 60), p95 over the 20 G1 poses of mean |dGrey| between sessions
A and B <= 1e-3 in both fogs. Evaluation routes failing G1 are replaced by same-tier reserves in reserve-rank order that
pass G1, respect the tier's town cap and lie >= 60 m from every route in the final set. Writes OUT2/analysis/lane_g1_*.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_common as C  # noqa: E402
import design_r2_lane as D  # noqa: E402


def grey(p):
    from PIL import Image
    a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
    return a @ np.array([0.299, 0.587, 0.114])


def main():
    ld = C.OUT2 / "lane_design"
    sel = pd.read_csv(ld / "selection.csv")
    sel = sel[sel.role.isin(["evaluation", "reserve", "calibration"])].copy()
    poly = {r: g[["x", "y"]].to_numpy(float) for r, g in pd.read_csv(ld / "polylines.csv.gz").groupby("route")}
    rows, recs = [], []
    for r in sel.itertuples():
        rec = {"route": r.route, "role": r.role, "tier": r.tier, "town": r.town}
        ok_all, pend = True, False
        for fog in (0, 60):
            a, b = C.batch_dir("lane_g1", r.route, fog, "A"), C.batch_dir("lane_g1", r.route, fog, "B")
            if not (C.done(a) and C.done(b)):
                pend = True; continue
            v = []
            for pa in sorted(a.glob("*.png")):
                d = float(np.abs(grey(pa) - grey(b / pa.name)).mean())
                v.append(d); rows.append({"route": r.route, "fog": fog, "pose": pa.stem, "mean_abs_dgrey": d})
            p95 = float(np.quantile(v, 0.95))
            rec[f"p95_fog{fog}"] = p95
            ok_all &= p95 <= 1e-3
        rec["G1"] = "PENDING" if pend else ("PASS" if ok_all else "FAIL")
        recs.append(rec)
    R = pd.DataFrame(recs).merge(sel[["route", "reserve_rank", "inband_far_cells_21_30", "outband_far_cells_21_30", "disc_cells_25",
                                      "near_m1v1_route"]], on="route", how="left")
    final = list(R[(R.role == "evaluation") & (R.G1 == "PASS")].route)
    cal = list(R[(R.role == "calibration") & (R.G1 == "PASS")].route)
    repl = []
    for tier, (tgt, cap) in D.TARGET.items():
        lost = R[(R.role == "evaluation") & (R.tier == tier) & (R.G1 != "PASS")]
        for lr in lost.itertuples():
            res = R[(R.role == "reserve") & (R.tier == tier) & (R.G1 == "PASS") & ~R.route.isin(final)].sort_values("reserve_rank")
            for rr in res.itertuples():
                towns = R[R.route.isin(final) & (R.tier == tier)].town.value_counts().to_dict()
                if towns.get(rr.town, 0) < cap and all(D.mind(poly[rr.route], poly[f]) >= D.SEP_M for f in final + cal):
                    final.append(rr.route); repl.append({"lost": lr.route, "replacement": rr.route}); break
    R["final_evaluation"] = R.route.isin(final)
    R["final_calibration"] = R.route.isin(cal)
    C.AN2.mkdir(parents=True, exist_ok=True)
    R.to_csv(C.AN2 / "lane_g1_routes.csv", index=False)
    pd.DataFrame(rows).to_csv(C.AN2 / "lane_g1_pixel_pairs.csv", index=False)
    F = R[R.final_evaluation]
    summ = {"utc": C.now(), "g1_by_role": R.groupby(["role", "G1"]).size().rename("n").reset_index().to_dict("records"),
            "g1_fail_routes": R[R.G1 == "FAIL"][["route", "role", "p95_fog0", "p95_fog60"]].to_dict("records"),
            "replacements": repl, "final_by_tier": F.groupby("tier").size().to_dict(),
            "final_towns_by_tier": {t: g.town.value_counts().to_dict() for t, g in F.groupby("tier")},
            "final_n_towns": int(F.town.nunique()), "final_calibration": cal,
            "final_routes_ge10_inband_far": int((F.inband_far_cells_21_30 >= 10).sum()),
            "final_inband_far_cells": int(F.inband_far_cells_21_30.sum()), "final_outband_far_cells": int(F.outband_far_cells_21_30.sum()),
            "final_routes_ge10_disc25": int((F.disc_cells_25 >= 10).sum()), "pending": int((R.G1 == "PENDING").sum())}
    C.write_json(C.AN2 / "lane_g1_summary.json", summ)
    C.log(summ)


if __name__ == "__main__":
    main()
