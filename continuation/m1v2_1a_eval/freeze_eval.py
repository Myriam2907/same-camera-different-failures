"""M1 v2.1a-Lane evaluation freeze step (CPU, env scdf-carla; GT geometry only - no model output is read).
  1. Computes the frozen per-pose GT cell table for the 28 manifest routes from the EXACT route CSVs that were rendered
     (r2 lane_design/routes, sha256 in the manifest) with the frozen r1 procedure (audit_r1.route_cells: per-pose
     dynamic rows at 9/15/21/25/30/35 m, E1-E4 eligibility, heading, GT-B3).
     Attempt 1 (2026-11-21 17:12, evidence frozen/freeze_attempt1_FAILED.json) used the design-time r1/r2 cell tables
     and required equality with this recompute to 1e-6: 4,730/8,400 cells differ slightly because the design-time
     route reconstruction differs from the rendered route CSVs by up to 0.41 m at the crossing point (eligible |gt_x|
     diff p50 0, p90 0.06, p99 1.9, max 13.2 px; 1 eligibility and 3 in-band far-cell memberships change). The rendered
     route CSVs define the camera poses, so GT must come from them; decided before any model output existed.
  2. Reports the agreement with the design-time cell tables (informational; used for route design / manifest counts).
  3. Verifies render inputs (route CSV sha256 vs manifest, v2.1a acquisition_checks pass, amendment sha) and records the
     sha256 of the evaluation code files.
Writes results_continuation/m1v2_1a_lane_eval/frozen/{lane_gt_cells.csv.gz, freeze.json}. Refuses to overwrite."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.home() / "Do_with_collected_data/scdf"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "continuation/m1v2_r1"))
RC = REPO / "results_continuation"
OUT = RC / "m1v2_1a_lane_eval"
FZ = OUT / "frozen"
HERE = Path(__file__).resolve().parent
CODE = ["infer_lane_v21a.py", "freeze_eval.py", "run_lane_eval.sh"]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    if (FZ / "freeze.json").exists():
        print("freeze.json exists - not overwritten"); return
    FZ.mkdir(parents=True, exist_ok=True)
    M = pd.read_csv(RC / "m1v2_1a_lane/frozen/route_manifest.csv")
    acq = json.loads((RC / "m1v2_1a_lane/analysis/acquisition_checks.json").read_text())
    c1 = pd.read_csv(RC / "m1v2_r1/analysis/audit/inventory_route_cells.csv.gz")
    c2 = pd.read_csv(RC / "m1v2_r2/analysis/recovered_route_cells.csv.gz")
    c1 = c1.rename(columns={"route": "unit"}) if "unit" not in c1 else c1
    A = pd.concat([c1, c2], ignore_index=True)
    A = A[A.unit.isin(M.route)].sort_values(["unit", "pose", "target_m"]).reset_index(drop=True)   # design-time table
    # independent recompute from the frozen route CSVs (GT only)
    import audit_r1 as AR  # noqa: E402  (module-level reads of the pilot are read-only)
    route_sha_ok, rec = {}, []
    for r in M.itertuples():
        p = RC / "m1v2_r2/lane_design/routes" / f"{r.route}_route.csv"
        route_sha_ok[r.route] = sha(p) == r.route_csv_sha256
        rec += AR.route_cells(pd.read_csv(p), AR.C.LANE_POSES, AR.C.TARGETS, r.route)
    R = pd.DataFrame(rec).sort_values(["unit", "pose", "target_m"]).reset_index(drop=True)
    m = A.merge(R, on=["unit", "pose", "target_m"], suffixes=("_f", "_r"), validate="one_to_one")
    cmp = {}
    for c in ("row_y", "gt_x", "gt_left_x", "gt_right_x", "heading_rel_deg"):
        a, b = m[f"{c}_f"].to_numpy(float), m[f"{c}_r"].to_numpy(float)
        both = np.isfinite(a) & np.isfinite(b)
        cmp[c] = {"max_abs_diff": float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0,
                  "nan_mismatch": int((np.isfinite(a) != np.isfinite(b)).sum())}
    cmp["eligible_mismatch"] = int((m.eligible_f != m.eligible_r).sum())
    e = m[(m.eligible_f == 1) | (m.eligible_r == 1)]
    dx = (e.gt_x_f - e.gt_x_r).abs()
    far = m[m.target_m.isin([21, 25, 30])]
    ibf = (far.heading_rel_deg_f.abs() <= 10) & (far.eligible_f == 1)
    ibr = (far.heading_rel_deg_r.abs() <= 10) & (far.eligible_r == 1)
    cmp.update({"eligible_gt_x_absdiff_px_p50_p90_p99_max": [float(dx.quantile(q)) for q in (0.5, 0.9, 0.99, 1.0)],
                "inband_far_cells_design": int(ibf.sum()), "inband_far_cells_frozen": int(ibr.sum()), "inband_membership_changed": int((ibf != ibr).sum())})
    assert R.groupby("unit").size().eq(300).all() and R.unit.nunique() == 28, "recomputed cell table incomplete"
    gt_ok = bool(len(R) == 8400 and len(m) == 8400)
    R.to_csv(FZ / "lane_gt_cells.csv.gz", index=False)
    res = {"utc": now(), "purpose": "M1 v2.1a-Lane evaluation inputs frozen before inference (GT only; no model output exists yet)",
           "cells_file_sha256": sha(FZ / "lane_gt_cells.csv.gz"), "cells_source": "recomputed from rendered route CSVs (audit_r1.route_cells)",
           "cells": int(len(R)), "routes": int(R.unit.nunique()), "eligible_cells": int(R.eligible.sum()),
           "gt_recompute_from_frozen_route_csvs": {"PASS": gt_ok, "agreement_with_design_time_tables": cmp},
           "route_csv_sha_ok": all(route_sha_ok.values()), "route_csv_sha_failures": [k for k, v in route_sha_ok.items() if not v],
           "acquisition_checks": {k: acq[k] for k in ("LG2_pass", "LG3_pixel_pairs", "LG3_pixel_pairs_pass", "LG3_pixel_routes_failing")}
           | {"SINIT_pass": acq["SINIT"]["pass"]},
           "amendment_sha256": sha(RC / "m1v2_1a_lane/protocol/M1V2_1A_LANE_AMENDMENT.json"),
           "lane_protocol_sha256": sha(RC / "m1v2_r2/protocols/M1V2_1_LANE_PROTOCOL.json"),
           "code_sha256": {f: sha(HERE / f) for f in CODE if (HERE / f).exists()}}
    (FZ / "freeze.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    sys.exit(0 if (gt_ok and res["route_csv_sha_ok"]) else 2)


if __name__ == "__main__":
    main()
