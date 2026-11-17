#!/usr/bin/env python3
"""server_v2: STOP re-evaluation with a frozen, GT-only frame-eligibility rule.

Two commands:
  --freeze  compute the eligibility decisions from GT geometry only and write
            continuation/stop_eval/eligibility_v2_frozen.json (refuses to overwrite).
  --run X   verify the frozen file (code hash + identical decisions), gate on the
            manuscript parity check computed on the UNFILTERED data, then run the
            unchanged v1 pipeline (run_stop_reeval.main: same config, same 0.05 FP
            budget, same 2 m / 0.8 sustained definition) on eligible frames only.

The v1 pipeline is reused unchanged: its loader is swapped for one that returns
the eligible subset, and its parity gate is fed the result computed on the full
data (the manuscript numbers are defined on all frames).

Usage (from repo root):
  python -m continuation.stop_eval.run_stop_reeval_v2 --freeze
  python -m continuation.stop_eval.run_stop_reeval_v2 --run server_v2 --rule gt_touches_border
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import data, eligibility as E
from . import run_stop_reeval as R

REPO = Path(__file__).resolve().parents[2]
FROZEN = Path(__file__).with_name("eligibility_v2_frozen.json")
KEY = ["detector", "role", "recording", "sample_id"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def decisions(frames: pd.DataFrame, rule: str) -> list[list]:
    m = E.eligible(frames, rule)
    x = frames.loc[~m, KEY].sort_values(KEY)
    return x.astype(str).values.tolist()


def freeze() -> None:
    if FROZEN.exists():
        raise SystemExit(f"{FROZEN} already exists; frozen rules are never overwritten")
    frames, _ = data.load_all(REPO)
    payload = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "status": "POST-HOC correction motivated by server_v1; frozen before server_v2 was run",
        "primary_rule": E.PRIMARY_RULE,
        "rules": {
            "gt_touches_border": "ineligible iff gt_x1<=0 or gt_y1<=0 or gt_x2>=W-1 or gt_y2>=H-1",
            "gt_border_and_aspect": f"ineligible iff touches border AND (gt_w/gt_h) < {E.ASPECT_MIN}",
            "none": "all frames eligible (server_v1)",
        },
        "image_size": [E.IMAGE_W, E.IMAGE_H],
        "inputs_used": "saved GT boxes only (gt_x1..gt_y2); no detector output, score, IoU or severity",
        "applies_to": "every detector, every severity, calibration (pilot) and evaluation frames",
        "unchanged_from_v1": {"fp_budget_primary": 0.05, "sustained_primary": {"window_m": 2.0, "min_fraction": 0.8},
                              "iou": 0.5, "config_sha256": sha(Path(__file__).with_name("config.py"))},
        "eligibility_code_sha256": sha(Path(E.__file__)),
        "excluded": {r: decisions(frames, r) for r in E.RULES if r != "none"},
    }
    payload["excluded_counts"] = {r: len(v) for r, v in payload["excluded"].items()}
    FROZEN.write_text(json.dumps(payload, indent=1))
    print(json.dumps({k: payload[k] for k in ("frozen_utc", "primary_rule", "excluded_counts",
                                               "eligibility_code_sha256")}, indent=2))
    print(f"frozen -> {FROZEN}  sha256={sha(FROZEN)}")


def run(run_name: str, rule: str, stage: str) -> None:
    fz = json.loads(FROZEN.read_text())
    if sha(Path(E.__file__)) != fz["eligibility_code_sha256"]:
        raise SystemExit("eligibility.py changed after freezing")
    if sha(Path(__file__).with_name("config.py")) != fz["unchanged_from_v1"]["config_sha256"]:
        raise SystemExit("config.py changed after freezing")
    if rule not in fz["excluded"]:
        raise SystemExit(f"rule {rule} was not frozen")
    out = REPO / "results_continuation" / "stop_reeval" / run_name
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists; v2 never overwrites")

    frames, boxes = data.load_all(REPO)
    if decisions(frames, rule) != fz["excluded"][rule]:
        raise SystemExit("eligibility decisions differ from the frozen list")
    parity_full = R.parity_check(frames, boxes)  # manuscript definition: all frames
    if not parity_full["pass"].all():
        raise SystemExit("parity failed on unfiltered data")
    kept, kept_boxes, dropped = E.apply(frames, boxes, rule)
    # identical decisions across detectors and severities (same poses -> same frames)
    pose = dropped.assign(trial=dropped.trial.astype(int))[["detector", "trial", "sample_id", "severity"]]
    per = pose.groupby(["trial", "sample_id"]).agg(n_det=("detector", "nunique"), n_sev=("severity", "nunique"))

    R.data.load_all = lambda repo: (kept, kept_boxes)
    R.parity_check = lambda f, b: parity_full.assign(
        note="computed on UNFILTERED data (manuscript definition) before eligibility filtering")
    sys.argv = ["run_stop_reeval", "--stage", stage, "--run", run_name]
    R.main()

    dropped.to_csv(out / "excluded_frames.csv", index=False)
    per.reset_index().to_csv(out / "excluded_pose_consistency.csv", index=False)
    meta = {"wrapper": "continuation.stop_eval.run_stop_reeval_v2", "rule": rule,
            "label": "POST-HOC eligibility correction", "frozen_file": str(FROZEN.relative_to(REPO)),
            "frozen_file_sha256": sha(FROZEN), "frozen_utc": fz["frozen_utc"],
            "run_utc": datetime.now(timezone.utc).isoformat(),
            "frames_total": len(frames), "frames_kept": len(kept), "frames_excluded": len(dropped),
            "boxes_total": len(boxes), "boxes_kept": len(kept_boxes),
            "excluded_by_detector_role": dropped.groupby(["detector", "role"]).size().astype(int)
            .rename("n").reset_index().to_dict("records")}
    (out / "eligibility_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    (out / "eligibility_v2_frozen.json").write_text(FROZEN.read_text())
    print(json.dumps({k: meta[k] for k in ("rule", "frames_total", "frames_kept", "frames_excluded",
                                           "boxes_total", "boxes_kept")}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--run")
    ap.add_argument("--rule", default=E.PRIMARY_RULE)
    ap.add_argument("--stage", default="all", choices=["calibrate", "all"])
    a = ap.parse_args()
    if a.freeze:
        freeze()
    elif a.run:
        run(a.run, a.rule, a.stage)
    else:
        ap.error("--freeze or --run")


if __name__ == "__main__":
    main()
