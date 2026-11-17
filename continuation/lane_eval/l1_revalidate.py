#!/usr/bin/env python3
"""POST-HOC cross-environment reproduction protocol for L1 (approved Option 1).

The original strict S3 (identical success flags, max |dx| <= 0.5 px) FAILED in
results_continuation/lane_eval/l1_smoke_r2 and stays failed. This module implements the revised,
explicitly post-hoc protocol. It never claims exact reproduction.

Stages (each refuses to overwrite):
  freeze    write protocol_frozen.json: criteria, thresholds, materiality rules, environment
            (pip freeze / conda list hashes), checkpoint size+SHA-256, code SHA-256s.
  run       verify the frozen hashes, then N independent inference passes, each in a fresh
            Python process (model reloaded), on the two locally available recordings only.
  evaluate  denominators, revised criteria (run_1 vs saved v1 outputs), per-outlier near-tie
            explanation, S4 determinism across all runs (+ the l1_smoke_r2 run), and v1 lane
            metrics recomputed from the new outputs with the frozen v1 eligibility mask.

Usage (repo root, scdf-ufld env):
  python -m continuation.lane_eval.l1_revalidate --stage freeze   --ufld-root <UFLD>
  python -m continuation.lane_eval.l1_revalidate --stage run      --ufld-root <UFLD>
  python -m continuation.lane_eval.l1_revalidate --stage evaluate --ufld-root <UFLD>
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import run_ufld_l1 as U

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results_continuation" / "lane_eval" / "l1_revalidation"
SMOKE = REPO / "results_continuation" / "lane_eval" / "l1_smoke_r2"
V1 = REPO / "results_continuation" / "lane_eval" / "v1"
N_RUNS = 3

PROTOCOL = {
    "status": "POST-HOC revised cross-environment reproduction protocol (approved Option 1). "
              "Original strict S3 (identical flags, max |dx| <= 0.5 px) FAILED and is preserved.",
    "comparison_unit": "unique (recording, sample_id, row_y) cell; y=504 saved in two sources "
                       "(lane_ufld 109 frames, lane_ufld_range 88 frames) is counted once, after checking "
                       "the two saved sources agree exactly",
    "criteria": {
        "success_flag_agreement_min": 0.99,
        "coordinate_abs_diff_p99_max_px": 0.5,
        "every_outlier_explained_by_recorded_near_tie": True,
    },
    "outlier_definition": "cell with a success-flag mismatch, a missing-value (NaN pattern) mismatch on either "
                          "boundary, or a boundary |dx| > 0.5 px",
    "near_tie_definition": {
        "loc_argmax_margin_max_logit": 0.01,
        "exist_prob_abs_from_half_max": 0.01,
        "lane_valid_count_threshold": 36,
        "rule": "a mismatching boundary is explained if, for its lane slot, (a) an anchor bracketing the row "
                "(the anchors immediately above and below it) has loc_row top1-top2 logit margin < 0.01, or "
                "(b) an anchor within one anchor spacing of the row has |p_exist - 0.5| < 0.01, or (c) the "
                "lane's valid-anchor count is 36 or 37 (whole-lane drop threshold 36). A flag mismatch is "
                "explained if every boundary that differs (value or NaN) in that cell is explained.",
    },
    "s4_determinism": f"{N_RUNS} independent processes; logits SHA-256 per frame, decoded x/success per cell and "
                      "all-lane anchor tables must be bit-identical across runs (and decoded values identical to "
                      "the l1_smoke_r2 run)",
    "materiality_stop_rules": {
        "y504_availability_must_equal_v1": True,
        "y504_cond_mae_px_abs_change_max": 0.1,
        "y410_availability_abs_change_max_frames": 1,
        "y410_clear_minus_fog30_availability_sign_preserved": True,
        "y410_cond_mae_m_abs_change_max": 0.005,
        "all_available_outputs_geometrically_valid_preserved": True,
        "corridor_correct_tau0.3_equals_availability_preserved": True,
    },
}


def sha256_file(p: Path) -> str:
    return U.sha256(p)


def code_hashes() -> dict:
    src = inspect.getsource(U.decode_lane) + inspect.getsource(U.x_at_y) + inspect.getsource(U.infer) + \
        inspect.getsource(U.make_transform)
    return {"run_ufld_l1.py": sha256_file(Path(U.__file__)),
            "l1_revalidate.py": sha256_file(Path(__file__)),
            "decode+interp+infer+transform source": hashlib.sha256(src.encode()).hexdigest()}


def env_freeze() -> dict:
    py = sys.executable
    pipf = subprocess.check_output([py, "-m", "pip", "freeze"], text=True)
    conda = Path(py).parents[3] / "bin" / "conda"
    cl = subprocess.check_output([str(conda), "list", "-p", str(Path(py).parents[1]), "--explicit"], text=True)
    return {"python_executable": py, "pip_freeze": pipf, "pip_freeze_sha256": hashlib.sha256(pipf.encode()).hexdigest(),
            "conda_explicit_sha256": hashlib.sha256(cl.encode()).hexdigest()}


# ------------------------------------------------------------------ freeze
def stage_freeze(ufld: Path) -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists")
    OUT.mkdir(parents=True)
    env = env_freeze()
    (OUT / "pip_freeze.txt").write_text(env.pop("pip_freeze"))
    ck = ufld / "weights" / "culane_res18.pth"
    frozen = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "protocol": PROTOCOL,
              "environment": {**U.s0_environment(ufld), **env},
              "checkpoint": {"path": str(ck), "size": ck.stat().st_size, "sha256": sha256_file(ck),
                             "expected_size": U.CKPT_SIZE, "expected_sha256": U.CKPT_SHA256},
              "code_sha256": code_hashes(), "ufld_commit": U.UFLD_COMMIT,
              "decoding": {"lane_slots": list(U.EGO_SLOTS), "local_width": 1, "row_anchor": "linspace(0.42,1,72)*720",
                           "rows": U.ROWS, "interp": "np.interp on unique anchor y; None outside decoded span",
                           "success": "left and right exist and left < right"},
              "smoke_r2_s3_original": json.loads((SMOKE / "smoke_report.json").read_text())["S3"]}
    if not (frozen["checkpoint"]["size"] == U.CKPT_SIZE and frozen["checkpoint"]["sha256"] == U.CKPT_SHA256):
        raise SystemExit("checkpoint does not match")
    (OUT / "protocol_frozen.json").write_text(json.dumps(frozen, indent=1, default=str))
    print(json.dumps({k: frozen[k] for k in ("frozen_utc", "checkpoint", "code_sha256")}, indent=1))


def verify_frozen(ufld: Path) -> dict:
    fz = json.loads((OUT / "protocol_frozen.json").read_text())
    if code_hashes() != fz["code_sha256"]:
        raise SystemExit("code changed after freezing")
    if sha256_file(ufld / "weights" / "culane_res18.pth") != fz["checkpoint"]["sha256"]:
        raise SystemExit("checkpoint changed after freezing")
    if env_freeze()["pip_freeze_sha256"] != fz["environment"]["pip_freeze_sha256"]:
        raise SystemExit("environment changed after freezing")
    return fz


# ------------------------------------------------------------------ worker (one fresh process)
def worker(ufld: Path, run_dir: Path) -> None:
    import torch
    run_dir.mkdir(parents=True)
    net, cfg, s1 = U.s1_model(ufld)
    tr = U.make_transform(cfg)
    rows, anch, lsha = [], [], []
    for sev, trial, rec, cond in U.SMOKE_RECORDINGS:
        sids = sorted(U.saved_reference(sev, trial, cond).sample_id.unique())
        for sid in sids:
            pred, w, h = U.infer(net, cfg, tr, REPO / "data/recordings" / rec / "frames" / f"{sid:04d}.png")
            lsha.append({"recording": rec, "sample_id": sid,
                         "loc_row_sha256": hashlib.sha256(pred["loc_row"].numpy().tobytes()).hexdigest(),
                         "exist_row_sha256": hashlib.sha256(pred["exist_row"].numpy().tobytes()).hexdigest()})
            Lp = U.decode_lane(pred, U.EGO_SLOTS[0], cfg.row_anchor, w, h)
            Rp = U.decode_lane(pred, U.EGO_SLOTS[1], cfg.row_anchor, w, h)
            for y in U.ROWS:
                lx, rx = U.x_at_y(Lp, float(y)), U.x_at_y(Rp, float(y))
                rows.append({"recording": rec, "severity": sev, "trial": trial, "sample_id": sid, "row_y": y,
                             "left_x": np.nan if lx is None else lx, "right_x": np.nan if rx is None else rx,
                             "success": int(lx is not None and rx is not None and lx < rx)})
            a = U.anchors_table(pred, cfg, w, h)
            top2 = torch.topk(pred["loc_row"][0], 2, dim=0)                     # (2, 72, 4)
            a["argmax"] = [int(top2.indices[0, k, l]) for l, k in zip(a.lane, a.anchor_k)]
            a["margin"] = [float(top2.values[0, k, l] - top2.values[1, k, l]) for l, k in zip(a.lane, a.anchor_k)]
            a["lane_valid_count"] = a.groupby("lane").valid.transform("sum")
            anch.append(a.assign(recording=rec, sample_id=sid))
    pd.DataFrame(rows).to_csv(run_dir / "per_frame_rows.csv", index=False)
    pd.concat(anch, ignore_index=True).to_csv(run_dir / "anchors.csv.gz", index=False)
    pd.DataFrame(lsha).to_csv(run_dir / "logits_sha256.csv", index=False)
    (run_dir / "run_meta.json").write_text(json.dumps({"utc": datetime.now(timezone.utc).isoformat(),
                                                       "S1": {k: v for k, v in s1.items() if k != "cfg"}}, default=str))


def stage_run(ufld: Path) -> None:
    verify_frozen(ufld)
    runs = OUT / "runs"
    if runs.exists():
        raise SystemExit(f"{runs} exists")
    for i in range(1, N_RUNS + 1):
        subprocess.run([sys.executable, "-m", "continuation.lane_eval.l1_revalidate", "--stage", "_worker",
                        "--ufld-root", str(ufld), "--run-dir", str(runs / f"run_{i}")], cwd=REPO, check=True)
        print(f"run_{i} done")


# ------------------------------------------------------------------ evaluate
def unique_saved() -> pd.DataFrame:
    out = []
    for sev, trial, rec, cond in U.SMOKE_RECORDINGS:
        ref = U.saved_reference(sev, trial, cond)
        a = ref[ref.source == "lane_ufld"].set_index(["sample_id", "row_y"])
        b = ref[(ref.source == "lane_ufld_range") & (ref.row_y == 504)].set_index(["sample_id", "row_y"])
        j = a.join(b, rsuffix="_r", how="inner")
        for c in ("left_x", "right_x", "success"):
            same = ((j[c] == j[c + "_r"]) | (j[c].isna() & j[c + "_r"].isna())).all()
            if not same:
                raise SystemExit(f"saved sources disagree at y=504 ({rec}, {c})")
        u = pd.concat([ref[ref.source == "lane_ufld"], ref[(ref.source == "lane_ufld_range") & (ref.row_y != 504)]])
        out.append(u.assign(recording=rec, severity=sev, trial=trial))
    return pd.concat(out, ignore_index=True).drop(columns="source")


def explain(cell, side, anchors: pd.DataFrame, nt: dict) -> str:
    lane = U.EGO_SLOTS[0] if side == "left" else U.EGO_SLOTS[1]
    a = anchors[(anchors.recording == cell.recording) & (anchors.sample_id == cell.sample_id) & (anchors.lane == lane)]
    a = a.sort_values("anchor_y")
    spacing = float(np.diff(a.anchor_y.values[:2])[0])
    above, below = a[a.anchor_y <= cell.row_y].tail(1), a[a.anchor_y >= cell.row_y].head(1)
    br = pd.concat([above, below]).drop_duplicates("anchor_k")
    ev = []
    m = br[br.margin < nt["loc_argmax_margin_max_logit"]]
    ev += [f"loc near-tie k{int(r.anchor_k)} margin={r.margin:.4f}" for _, r in m.iterrows()]
    nb = a[(a.anchor_y - cell.row_y).abs() <= spacing + 1e-6]
    p = nb[(nb.p_exist - 0.5).abs() < nt["exist_prob_abs_from_half_max"]]
    ev += [f"exist near-tie k{int(r.anchor_k)} p={r.p_exist:.4f}" for _, r in p.iterrows()]
    vc = int(a.lane_valid_count.iloc[0])
    if vc in (nt["lane_valid_count_threshold"], nt["lane_valid_count_threshold"] + 1):
        ev.append(f"lane valid count {vc} at drop threshold")
    return "; ".join(ev)


def stage_evaluate(ufld: Path) -> None:
    fz = verify_frozen(ufld)
    ev_dir = OUT / "evaluation"
    if ev_dir.exists():
        raise SystemExit(f"{ev_dir} exists")
    ev_dir.mkdir()
    P = fz["protocol"]
    nt = P["near_tie_definition"]
    runs = {f"run_{i}": pd.read_csv(OUT / "runs" / f"run_{i}" / "per_frame_rows.csv") for i in range(1, N_RUNS + 1)}
    anchors = pd.read_csv(OUT / "runs" / "run_1" / "anchors.csv.gz")
    saved = unique_saved()
    key = ["recording", "sample_id", "row_y"]
    j = saved.merge(runs["run_1"][key + ["left_x", "right_x", "success"]], on=key, how="left",
                    suffixes=("_saved", "_new"), validate="one_to_one")
    if j.success_new.isna().any():
        raise SystemExit("cells missing from run_1")

    # ---------------- denominators and categories (no double counting)
    j["flag_mismatch"] = j.success_saved.astype(int) != j.success_new.astype(int)
    for s in ("left", "right"):
        a, b = j[f"{s}_x_saved"], j[f"{s}_x_new"]
        j[f"{s}_nan_mismatch"] = a.isna() != b.isna()
        j[f"{s}_both_present"] = a.notna() & b.notna()
        j[f"{s}_abs_diff"] = np.where(j[f"{s}_both_present"], (a - b).abs(), np.nan)
        j[f"{s}_coord_outlier"] = j[f"{s}_abs_diff"] > 0.5
    j["nan_mismatch_cell"] = j.left_nan_mismatch | j.right_nan_mismatch
    j["coord_outlier_cell"] = j.left_coord_outlier | j.right_coord_outlier
    j["outlier_cell"] = j.flag_mismatch | j.nan_mismatch_cell | j.coord_outlier_cell
    diffs = np.r_[j.left_abs_diff.dropna().values, j.right_abs_diff.dropna().values]
    den = {
        "cells_total": int(len(j)),
        "cells_by_row": {int(k): int(v) for k, v in j.groupby("row_y").size().items()},
        "success_flags": {"denominator_cells": int(len(j)), "mismatches": int(j.flag_mismatch.sum()),
                          "agreement": float(1 - j.flag_mismatch.mean())},
        "missing_values": {"denominator_boundaries": int(2 * len(j)),
                           "mismatches": int(j.left_nan_mismatch.sum() + j.right_nan_mismatch.sum()),
                           "cells_with_any": int(j.nan_mismatch_cell.sum())},
        "coordinates": {"denominator_boundaries_both_present": int(len(diffs)),
                        "over_0p5px": int((diffs > 0.5).sum()), "cells_with_any": int(j.coord_outlier_cell.sum()),
                        "median_px": float(np.median(diffs)), "p90_px": float(np.percentile(diffs, 90)),
                        "p99_px": float(np.percentile(diffs, 99)), "max_px": float(diffs.max())},
        "outlier_cells_union": int(j.outlier_cell.sum()),
        "overlap": {"flag_and_nan": int((j.flag_mismatch & j.nan_mismatch_cell).sum()),
                    "flag_and_coord": int((j.flag_mismatch & j.coord_outlier_cell).sum()),
                    "nan_and_coord": int((j.nan_mismatch_cell & j.coord_outlier_cell).sum())},
    }

    # ---------------- per-outlier explanation
    out_rows = []
    for _, c in j[j.outlier_cell].iterrows():
        sides = [s for s in ("left", "right") if c[f"{s}_nan_mismatch"] or c[f"{s}_coord_outlier"]]
        if c.flag_mismatch and not sides:   # flag differs with both boundaries present: crossing flip
            sides = ["left", "right"]
        evid = {s: explain(c, s, anchors, nt) for s in sides}
        out_rows.append({"recording": c.recording, "sample_id": int(c.sample_id), "row_y": int(c.row_y),
                         "flag_mismatch": bool(c.flag_mismatch), "nan_mismatch": bool(c.nan_mismatch_cell),
                         "coord_outlier": bool(c.coord_outlier_cell),
                         "left_saved": c.left_x_saved, "left_new": c.left_x_new,
                         "right_saved": c.right_x_saved, "right_new": c.right_x_new,
                         "differing_boundaries": ",".join(sides),
                         **{f"evidence_{s}": evid.get(s, "") for s in ("left", "right")},
                         "explained": all(bool(evid[s]) for s in sides)})
    outl = pd.DataFrame(out_rows)
    outl.to_csv(ev_dir / "outliers_explained.csv", index=False)
    j.to_csv(ev_dir / "cells_comparison.csv", index=False)
    C = P["criteria"]
    revised = {
        "success_flag_agreement": den["success_flags"]["agreement"],
        "success_flag_agreement_pass": den["success_flags"]["agreement"] >= C["success_flag_agreement_min"],
        "coordinate_p99_px": den["coordinates"]["p99_px"],
        "coordinate_p99_pass": den["coordinates"]["p99_px"] <= C["coordinate_abs_diff_p99_max_px"],
        "outliers": int(len(outl)), "outliers_explained": int(outl.explained.sum()) if len(outl) else 0,
        "outliers_all_explained_pass": bool(outl.explained.all()) if len(outl) else True,
    }
    revised["REVISED_REPRODUCTION_PASS"] = bool(revised["success_flag_agreement_pass"] and revised["coordinate_p99_pass"]
                                                and revised["outliers_all_explained_pass"])

    # ---------------- S4 determinism
    base = runs["run_1"].sort_values(key).reset_index(drop=True)
    s4 = {"runs": list(runs), "pairwise": []}
    sh1 = pd.read_csv(OUT / "runs" / "run_1" / "logits_sha256.csv")
    an1 = pd.read_csv(OUT / "runs" / "run_1" / "anchors.csv.gz")
    for r in list(runs)[1:]:
        o = runs[r].sort_values(key).reset_index(drop=True)
        sh = pd.read_csv(OUT / "runs" / r / "logits_sha256.csv")
        an = pd.read_csv(OUT / "runs" / r / "anchors.csv.gz")
        s4["pairwise"].append({"pair": f"run_1 vs {r}",
                               "decoded_identical": bool(base[["left_x", "right_x", "success"]].equals(o[["left_x", "right_x", "success"]])),
                               "logits_sha_identical": bool(sh1.equals(sh)),
                               "anchor_tables_identical": bool(an1.equals(an))})
    sm = pd.read_csv(SMOKE / "per_frame_rows_run1.csv").sort_values(key).reset_index(drop=True)
    s4["smoke_r2_vs_run_1_decoded_identical"] = bool(sm[["left_x", "right_x", "success"]].equals(base[["left_x", "right_x", "success"]]))
    nt_cells = outl[key].merge(pd.concat([runs[r].assign(run=r) for r in runs]), on=key)
    s4["near_tie_cells_identical_across_runs"] = bool(nt_cells.groupby(key)[["left_x", "right_x", "success"]].nunique(dropna=False).max().max() == 1)
    s4["S4_pass"] = bool(all(p["decoded_identical"] and p["logits_sha_identical"] and p["anchor_tables_identical"]
                             for p in s4["pairwise"]) and s4["smoke_r2_vs_run_1_decoded_identical"]
                         and s4["near_tie_cells_identical_across_runs"])
    nt_cells.to_csv(ev_dir / "s4_near_tie_cells_all_runs.csv", index=False)

    # ---------------- v1 metrics recomputed from new outputs (frozen v1 mask)
    from . import methods as MT
    from . import metrics as M
    el = pd.read_csv(V1 / "eligibility" / "eligibility_frames.csv")
    new = runs["run_1"]
    pred = pd.DataFrame({"dataset": "final", "method": "ufld", "severity": new.severity, "trial": new.trial,
                         "sample_id": new.sample_id, "row_y": new.row_y, "left_x": new.left_x,
                         "right_x": new.right_x, "native_success": new.success})
    fm = M.frame_metrics(MT.attach(pred, el, "eligible"))
    fm = fm[(fm.method == "ufld") & (fm.trial == 1) & (fm.severity.isin([0, 30]))]
    pt_new = M.per_trial(fm)
    pt_v1 = pd.read_csv(V1 / "metrics" / "per_trial_primary.csv")
    pt_v1 = pt_v1[(pt_v1.dataset == "final") & (pt_v1.method == "ufld") & (pt_v1.trial == 1) & (pt_v1.severity.isin([0, 30]))]
    cols = ["n_eligible", "n_available", "availability", "fail_none", "fail_left_only", "cond_mae_px", "cond_mae_m",
            "cond_p90_m", "cond_bias_px", "width_mae_px", "geom_valid_rate", "corridor_correct_tau0.3",
            "legacy_fail_aware_mae_px"]
    cmp_ = pt_v1[["row_y", "severity"] + cols].merge(pt_new[["row_y", "severity"] + cols], on=["row_y", "severity"],
                                                     suffixes=("_v1", "_new"))
    for c in cols:
        cmp_[f"{c}_diff"] = cmp_[f"{c}_new"] - cmp_[f"{c}_v1"]
    cmp_.to_csv(ev_dir / "v1_metrics_recomputed_trial1.csv", index=False)
    R = P["materiality_stop_rules"]
    g = lambda y, s, c: float(cmp_[(cmp_.row_y == y) & (cmp_.severity == s)][c].iloc[0])
    mat = {
        "y504_availability_equal": all(g(504, s, "availability_new") == g(504, s, "availability_v1") for s in (0, 30)),
        "y504_cond_mae_px_change_ok": all(abs(g(504, s, "cond_mae_px_diff")) <= R["y504_cond_mae_px_abs_change_max"] for s in (0, 30)),
        "y410_availability_change_ok": all(abs(g(410, s, "n_available_diff")) <= R["y410_availability_abs_change_max_frames"] for s in (0, 30)),
        "y410_sign_preserved": np.sign(g(410, 0, "availability_new") - g(410, 30, "availability_new")) ==
                               np.sign(g(410, 0, "availability_v1") - g(410, 30, "availability_v1")),
        "y410_cond_mae_m_change_ok": all(abs(g(410, s, "cond_mae_m_diff")) <= R["y410_cond_mae_m_abs_change_max"] for s in (0, 30)),
        "geom_valid_preserved": all(g(y, s, "geom_valid_rate_new") == g(y, s, "geom_valid_rate_v1") for y in (504, 410) for s in (0, 30)),
        "corridor_equals_availability_preserved": all(g(y, s, "corridor_correct_tau0.3_new") == g(y, s, "availability_new")
                                                      for y in (504, 410) for s in (0, 30)),
    }
    mat = {k: bool(v) for k, v in mat.items()}
    mat["NO_MATERIAL_CHANGE"] = all(mat.values())

    rep = {"utc": datetime.now(timezone.utc).isoformat(),
           "original_strict_S3": {"result": "FAIL", **fz["smoke_r2_s3_original"]},
           "denominators": den, "revised_protocol": revised, "S4": s4, "materiality": mat,
           "statement": "Not an exact reproduction. Revised post-hoc cross-environment criteria only."}
    (ev_dir / "revalidation_report.json").write_text(json.dumps(rep, indent=1, default=str))
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 120)
    print(json.dumps({k: rep[k] for k in ("denominators", "revised_protocol", "S4", "materiality")}, indent=1, default=str))
    print(outl.drop(columns=["left_saved", "right_saved", "left_new", "right_new"]).to_string(index=False))
    show = ["row_y", "severity"] + [f"{c}_{s}" for c in ("n_available", "availability", "cond_mae_px", "cond_mae_m", "geom_valid_rate", "legacy_fail_aware_mae_px") for s in ("v1", "new")]
    print(cmp_[show].round(4).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["freeze", "run", "evaluate", "_worker"])
    ap.add_argument("--ufld-root", required=True)
    ap.add_argument("--run-dir")
    a = ap.parse_args()
    ufld = Path(a.ufld_root).expanduser().resolve()
    if a.stage == "_worker":
        worker(ufld, Path(a.run_dir))
    else:
        {"freeze": stage_freeze, "run": stage_run, "evaluate": stage_evaluate}[a.stage](ufld)


if __name__ == "__main__":
    main()
