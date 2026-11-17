#!/usr/bin/env python3
"""Derived tables + comparison report for lane_eval/<run>. Reads metrics/ only; writes report/.

Usage (repo root): python -m continuation.lane_eval.report --run v1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import config as C

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v1")
    a = ap.parse_args()
    base = REPO / "results_continuation" / "lane_eval" / a.run
    m, out = base / "metrics", base / "report"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    out.mkdir()

    # 13.89x: keep only error-type quantities (coordinates divided by a baseline are coincidences)
    hits = pd.read_csv(m / "poly_13p89_matches.csv")
    err = hits[hits.column.str.contains("err|mae|penal|fail", case=False, regex=True)]
    err.to_csv(out / "poly_13p89_error_column_matches.csv", index=False)

    # reliable range on the formal rows: farthest formal row such that every formal row from
    # the near row outward has corridor-correct rate >= q (continuous from the near field)
    s = pd.read_csv(m / "summary_primary.csv")
    u = s[(s.dataset == "final") & (s.method == "ufld") & s.row_y.isin(C.FORMAL_ROWS)]
    rng = u.groupby("row_y").camera_range_m_mean_mean.mean().to_dict()
    rows = []
    for q in (0.8, 0.9, 0.95):
        for tau in C.TAU_GRID:
            col = f"corridor_correct_tau{tau:g}_mean"
            for sev, g in u.groupby("severity"):
                d = 0.0
                for y in sorted(C.FORMAL_ROWS, reverse=True):  # 504 (near) first
                    v = float(g[g.row_y == y][col].iloc[0])
                    if v >= q:
                        d = rng[y]
                    else:
                        break
                rows.append({"q": q, "tau_m": tau, "severity": sev, "D_lane_m": round(d, 2)})
    rr = pd.DataFrame(rows)
    rr.to_csv(out / "reliable_range_formal_rows.csv", index=False)

    pd.set_option("display.width", 200)
    print("error-type 13.89x matches:", len(err))
    print(rr.pivot_table(index=["q", "tau_m"], columns="severity", values="D_lane_m").to_string())
    print(f"report tables -> {out}")


if __name__ == "__main__":
    main()
