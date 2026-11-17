#!/usr/bin/env python3
"""Full L1 multi-distance UFLD-v2 inference (35 recordings, frames 51-137).

Re-uses the validated, hash-frozen inference/decoding of run_ufld_l1.py (unchanged). The new
environment is the reference: this is NOT an exact cross-environment reproduction of v1
(original strict S3 FAILED; revised post-hoc protocol PASSED, see l1_revalidation/).

Stages (refuse to overwrite):
  verify_frames  every required PNG is real (not an LFS pointer), its SHA-256 equals the LFS
                 OID in the committed pointer, size matches, decodes as 1280x720 RGB(A).
  freeze         protocol_frozen.json: grid, eligibility source + hash, common-frame set,
                 checkpoint, environment, code hashes, evaluation protocol. Before inference.
  infer --pass k one independent inference pass (fresh process), all 3,045 frames.
Usage (repo root, scdf-ufld env):
  python -m continuation.lane_eval.run_l1_full --stage verify_frames
  python -m continuation.lane_eval.run_l1_full --stage freeze --ufld-root <UFLD>
  python -m continuation.lane_eval.run_l1_full --stage infer --pass 1 --ufld-root <UFLD>
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import run_ufld_l1 as U

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results_continuation" / "lane_eval" / "l1"
FEAS = REPO / "results_continuation" / "lane_eval" / "l1_feasibility"
REVAL = REPO / "results_continuation" / "lane_eval" / "l1_revalidation"
V1 = REPO / "results_continuation" / "lane_eval" / "v1"
COND = {0: "clear_0", 15: "fog_15", 30: "fog_30", 45: "fog_45", 60: "fog_60", 75: "fog_75", 90: "fog_90"}
SIDS = list(range(51, 138))
GRID_PRIMARY = {9: 503, 10: 488, 11: 476, 12: 466, 13: 457, 14: 450, 15: 444, 16: 439, 17: 434,
                19: 426, 21: 420, 23: 415, 25: 410}
GRID_EXTRA = {18: 430, 20: 423, 22: 417, 24: 412}
REFERENCE_ROWS = {504: "v1 near row (8.9 m)", 410: "v1 25.1 m row (= 25 m grid row)"}
ALL_ROWS = sorted(set(GRID_PRIMARY.values()) | set(GRID_EXTRA.values()) | set(REFERENCE_ROWS))


def recordings():
    return [(s, t, f"stop3_{c}_drift_0p75_trial_{t}") for s, c in COND.items() for t in range(1, 6)]


def sha(p: Path) -> str:
    return U.sha256(p)


def code_hashes() -> dict:
    src = "".join(inspect.getsource(f) for f in (U.decode_lane, U.x_at_y, U.infer, U.make_transform, U.anchors_table))
    return {"run_ufld_l1.py": sha(Path(U.__file__)), "run_l1_full.py": sha(Path(__file__)),
            "decode+interp+infer+transform+anchors source": hashlib.sha256(src.encode()).hexdigest()}


# ------------------------------------------------------------------ verify frames
def stage_verify_frames() -> None:
    d = OUT / "frames_verification"
    if d.exists():
        raise SystemExit(f"{d} exists")
    from PIL import Image
    rows = []
    for sev, t, rec in recordings():
        for sid in SIDS:
            rel = f"data/recordings/{rec}/frames/{sid:04d}.png"
            p = REPO / rel
            ptr = subprocess.check_output(["git", "-C", str(REPO), "show", f"HEAD:{rel}"])
            oid = re.search(rb"oid sha256:([0-9a-f]{64})", ptr).group(1).decode()
            size = int(re.search(rb"size (\d+)", ptr).group(1))
            head = p.read_bytes()[:40]
            is_ptr = head.startswith(b"version https://git-lfs")
            digest = sha(p) if not is_ptr else None
            try:
                with Image.open(p) as im:
                    im.load()
                    wh, mode = im.size, im.mode
            except Exception as e:
                wh, mode = None, f"ERROR {type(e).__name__}"
            rows.append({"path": rel, "severity": sev, "trial": t, "sample_id": sid, "is_pointer": is_ptr,
                         "size": p.stat().st_size, "lfs_size": size, "sha256": digest, "lfs_oid": oid,
                         "sha_ok": digest == oid, "size_ok": p.stat().st_size == size,
                         "decoded_wh": str(wh), "mode": mode, "wh_ok": wh == (1280, 720)})
    v = pd.DataFrame(rows)
    d.mkdir(parents=True)
    v.to_csv(d / "frames_verified.csv", index=False)
    summ = {"frames": len(v), "pointers": int(v.is_pointer.sum()), "sha_ok": int(v.sha_ok.sum()),
            "size_ok": int(v.size_ok.sum()), "wh_ok": int(v.wh_ok.sum()), "modes": v["mode"].value_counts().to_dict(),
            "total_bytes": int(v["size"].sum())}
    summ["ALL_OK"] = bool(summ["frames"] == 3045 and summ["pointers"] == 0 and summ["sha_ok"] == 3045
                          and summ["size_ok"] == 3045 and summ["wh_ok"] == 3045)
    (d / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    if not summ["ALL_OK"]:
        raise SystemExit("frame verification FAILED")


# ------------------------------------------------------------------ freeze
def stage_freeze(ufld: Path) -> None:
    f = OUT / "protocol_frozen.json"
    if f.exists():
        raise SystemExit(f"{f} exists")
    fv = json.loads((OUT / "frames_verification" / "summary.json").read_text())
    if not fv["ALL_OK"]:
        raise SystemExit("frames not verified")
    el = pd.read_csv(FEAS / "eligibility_dense_rows.csv")
    el = el[el.row_y.isin(ALL_ROWS)]
    # consistency with the frozen v1 mask at the two v1 rows
    v1 = pd.read_csv(V1 / "eligibility" / "eligibility_frames.csv")
    v1 = v1[(v1.pose_set != "pilot") & v1.row_y.isin([504, 410])][["pose_set", "sample_id", "row_y", "eligible"]]
    chk = v1.merge(el[["pose_set", "sample_id", "row_y", "eligible"]], on=["pose_set", "sample_id", "row_y"], suffixes=("_v1", "_l1"))
    if not (chk.eligible_v1 == chk.eligible_l1).all():
        raise SystemExit("dense eligibility disagrees with frozen v1 mask at 504/410")
    full = sorted(set(GRID_PRIMARY.values()) | set(GRID_EXTRA.values()))
    e = el[el.row_y.isin(full) & (el.eligible == 1)]
    cnt = e.groupby(["pose_set", "sample_id"]).row_y.nunique()
    common = {p: sorted(int(s) for s in g.index.get_level_values(1)) for p, g in cnt[cnt == len(full)].groupby(level=0)}
    elig_counts = el.groupby(["row_y", "pose_set"]).eligible.sum().unstack().astype(int)
    if not all(len(v) == 55 and v == list(range(51, 106)) for v in common.values()):
        raise SystemExit(f"common-frame set is not samples 51-105 in every trial: { {k: len(v) for k, v in common.items()} }")
    if (elig_counts.min(axis=1) < 50).any():
        raise SystemExit("a grid row has < 50 eligible frames in some trial")
    reval = json.loads((REVAL / "protocol_frozen.json").read_text())
    pipf = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    ck = ufld / "weights" / "culane_res18.pth"
    frozen = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "status": "Full L1 in the validated new environment. NOT an exact cross-environment reproduction of v1: "
                  "original strict S3 FAILED (l1_smoke_r2); revised post-hoc protocol PASSED (l1_revalidation).",
        "grid": {"primary_target_m_to_row": GRID_PRIMARY, "extra_target_m_to_row": GRID_EXTRA,
                 "reference_rows": REFERENCE_ROWS, "all_rows": ALL_ROWS,
                 "anchor_note": "UFLD row anchors y = 302.4 + 5.882 k; anchor range step 0.35 m at 9 m to 2.9 m at 25 m"},
        "frames": {"sample_ids": [51, 137], "recordings": 35, "n_frames": 3045,
                   "verification_summary": fv},
        "eligibility": {"rule": "lane_eval v1 rules E1-E4 (frozen v1 config/code), applied to integer rows by "
                                "grid_feasibility.py", "source": str((FEAS / "eligibility_dense_rows.csv").relative_to(REPO)),
                        "source_sha256": sha(FEAS / "eligibility_dense_rows.csv"),
                        "v1_mask_agreement_rows_504_410": True,
                        "eligible_per_trial_by_row": {int(k): v for k, v in elig_counts.to_dict("index").items()}},
        "common_frame_set": {"definition": "frames eligible at all 17 grid rows (primary + extra)",
                             "per_trial": {k: [v[0], v[-1], len(v)] for k, v in common.items()}},
        "checkpoint": {"path": str(ck), "size": ck.stat().st_size, "sha256": sha(ck)},
        "environment": {"pip_freeze_sha256": hashlib.sha256(pipf.encode()).hexdigest(),
                        "equals_revalidation_env": hashlib.sha256(pipf.encode()).hexdigest() == reval["environment"]["pip_freeze_sha256"],
                        "s0": U.s0_environment(ufld)},
        "code_sha256": code_hashes(),
        "protocol": {
            "decoding": "lane slots 1 (left) and 2 (right); local_width 1; np.interp at the row; None outside span",
            "availability": "both boundaries finite, inside image, left < right (lane_eval v1 common rule)",
            "conditional_error": "only on available outputs; |pred centre - GT centre| px and m (depth/fx); "
                                 "no penalty imputation",
            "geometric_validity": "width within 0.5-1.5 x GT corridor and corridor straddles GT centre",
            "correctness": "available AND geometrically valid AND |centre error| <= tau; tau primary 0.30 m, "
                           "sensitivity 0.15 / 0.50 m",
            "reliable_range": "farthest primary-grid distance d such that correctness >= q at EVERY primary grid row "
                              "from 9 m out to d (continuous from the near field); q = 0.90 primary, 0.80 / 0.95 "
                              "sensitivity; computed per trial and on the trial-mean rates; 0 if the 9 m row fails; "
                              "full 17-row grid as sensitivity",
            "frame_sets": "primary = common 55 frames per trial (paired across distances); secondary = all eligible "
                          "frames per row",
            "near_tie": "per boundary: bracketing-anchor loc_row top1-top2 margin < 0.01, or |p_exist-0.5| < 0.01 "
                        "within one anchor spacing, or lane valid count 36/37",
            "min_eligible_per_trial": 50,
            "determinism": "two independent inference passes; per-frame logits SHA-256 and decoded cells identical",
            "v1_comparison": "rows 504 and 410: per-trial availability / conditional error vs frozen v1; "
                             "differences documented, never overwritten",
        },
    }
    if not frozen["environment"]["equals_revalidation_env"]:
        raise SystemExit("environment differs from the revalidated environment")
    if frozen["checkpoint"]["sha256"] != U.CKPT_SHA256:
        raise SystemExit("checkpoint mismatch")
    f.write_text(json.dumps(frozen, indent=1, default=str))
    print(json.dumps({k: frozen[k] for k in ("frozen_utc", "grid", "common_frame_set", "checkpoint", "code_sha256")}, indent=1, default=str))


def verify_frozen(ufld: Path) -> dict:
    fz = json.loads((OUT / "protocol_frozen.json").read_text())
    if code_hashes() != fz["code_sha256"]:
        raise SystemExit("code changed after freezing")
    if sha(ufld / "weights" / "culane_res18.pth") != fz["checkpoint"]["sha256"]:
        raise SystemExit("checkpoint changed")
    pipf = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    if hashlib.sha256(pipf.encode()).hexdigest() != fz["environment"]["pip_freeze_sha256"]:
        raise SystemExit("environment changed")
    return fz


# ------------------------------------------------------------------ inference pass
def stage_infer(ufld: Path, k: int) -> None:
    import torch
    verify_frozen(ufld)
    d = OUT / "inference" / f"pass_{k}"
    if d.exists():
        raise SystemExit(f"{d} exists")
    d.mkdir(parents=True)
    net, cfg, s1 = U.s1_model(ufld)
    if not s1["S1_pass"]:
        raise SystemExit("S1 failed")
    tr = U.make_transform(cfg)
    rows, anch, lsha = [], [], []
    t0 = datetime.now(timezone.utc)
    for sev, t, rec in recordings():
        for sid in SIDS:
            pred, w, h = U.infer(net, cfg, tr, REPO / "data/recordings" / rec / "frames" / f"{sid:04d}.png")
            lsha.append({"recording": rec, "severity": sev, "trial": t, "sample_id": sid,
                         "loc_row_sha256": hashlib.sha256(pred["loc_row"].numpy().tobytes()).hexdigest(),
                         "exist_row_sha256": hashlib.sha256(pred["exist_row"].numpy().tobytes()).hexdigest(),
                         "loc_col_sha256": hashlib.sha256(pred["loc_col"].numpy().tobytes()).hexdigest(),
                         "exist_col_sha256": hashlib.sha256(pred["exist_col"].numpy().tobytes()).hexdigest()})
            Lp = U.decode_lane(pred, U.EGO_SLOTS[0], cfg.row_anchor, w, h)
            Rp = U.decode_lane(pred, U.EGO_SLOTS[1], cfg.row_anchor, w, h)
            for y in ALL_ROWS:
                lx, rx = U.x_at_y(Lp, float(y)), U.x_at_y(Rp, float(y))
                rows.append({"recording": rec, "severity": sev, "trial": t, "sample_id": sid, "row_y": y,
                             "left_x": np.nan if lx is None else lx, "right_x": np.nan if rx is None else rx,
                             "success": int(lx is not None and rx is not None and lx < rx),
                             "n_left_pts": len(Lp), "n_right_pts": len(Rp)})
            a = U.anchors_table(pred, cfg, w, h)
            top2 = torch.topk(pred["loc_row"][0], 2, dim=0)
            a["argmax"] = top2.indices[0].numpy()[a.anchor_k.values, a.lane.values]
            a["margin"] = (top2.values[0] - top2.values[1]).numpy()[a.anchor_k.values, a.lane.values]
            a["lane_valid_count"] = a.groupby("lane").valid.transform("sum")
            anch.append(a.assign(severity=sev, trial=t, sample_id=sid))
        print(f"pass {k}: {rec} done", flush=True)
    pd.DataFrame(rows).to_csv(d / "per_frame_grid_predictions.csv", index=False)
    pd.concat(anch, ignore_index=True).to_csv(d / "anchors_all_lanes.csv.gz", index=False)
    pd.DataFrame(lsha).to_csv(d / "logits_sha256.csv", index=False)
    (d / "pass_meta.json").write_text(json.dumps({"started_utc": t0.isoformat(),
                                                  "finished_utc": datetime.now(timezone.utc).isoformat(),
                                                  "S1": {kk: v for kk, v in s1.items() if kk != "cfg"}}, default=str))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["verify_frames", "freeze", "infer"])
    ap.add_argument("--ufld-root")
    ap.add_argument("--pass", dest="k", type=int, default=1)
    a = ap.parse_args()
    ufld = Path(a.ufld_root).expanduser().resolve() if a.ufld_root else None
    if a.stage == "verify_frames":
        stage_verify_frames()
    elif a.stage == "freeze":
        stage_freeze(ufld)
    else:
        stage_infer(ufld, a.k)


if __name__ == "__main__":
    main()
