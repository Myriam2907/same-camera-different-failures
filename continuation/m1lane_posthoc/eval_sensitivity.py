"""POST-HOC, EXPLORATORY sensitivity analysis. NOT the frozen M1-Lane evaluation (the frozen run STOPPED at VB1).

Runs the frozen, unmodified continuation.m1lane.pipeline.cmd_evaluate (same monitors, normalisation on calibration
routes only, same thresholds rule, same scene split, same bootstrap seeds) on the frozen saved outputs, with all
writes redirected to results_continuation/m1_lane_posthoc/<variant>/.  Inputs are read-only.

variant 'town07_included' : exactly the frozen inputs (12 evaluation routes).
variant 'town07_excluded' : E12_Town07 removed from the evaluation route list and from a *filtered copy* of the
                            label table (11 evaluation routes). Calibration routes untouched.
Run: ~/miniconda3/envs/scdf-carla/bin/python -I continuation/m1lane_posthoc/eval_sensitivity.py <variant> <run>
"""
import copy
import gzip
import os
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path.home() / "Do_with_collected_data/scdf"
sys.path.insert(0, str(REPO))
import pandas as pd  # noqa: E402

from continuation.m1lane import pipeline as PL  # noqa: E402  (frozen code, imported unmodified)

VARIANTS = {"town07_included": [], "town07_excluded": ["E12_Town07"]}
OUTROOT = REPO / "results_continuation/m1_lane_posthoc"


def main(variant, run):
    drop = VARIANTS[variant]
    cfg = PL.CONFIGS["full"]
    vroot = OUTROOT / variant
    frozen_paths = PL.Paths(cfg)
    view = vroot / "validation_view"

    class PostHocPaths(PL.Paths):
        def __init__(self, cfg_):
            super().__init__(cfg_)          # frozen, inference -> frozen m1_lane (read-only use)
            self.analysis = vroot / "analysis"
            self.stale = vroot / "stale"
            self.validation = view if drop else frozen_paths.validation

    if drop:
        view.mkdir(parents=True, exist_ok=True)
        lab_out = view / "labels_eligible_cells.csv.gz"
        if not lab_out.exists():
            lab = pd.read_csv(frozen_paths.validation / "labels_eligible_cells.csv.gz")
            lab = lab[~lab.route.isin(drop)]
            tmp = view / f".tmp{os.getpid()}.csv.gz"
            with gzip.open(tmp, "wt", compresslevel=6) as fh:
                lab.to_csv(fh, index=False, float_format=None)
            os.replace(tmp, lab_out)
        for n in ("image_features.csv", "image_profiles.npy"):   # read-only links to the frozen files
            if not (view / n).exists():
                os.symlink(frozen_paths.validation / n, view / n)

    orig_load = PL.load_frozen

    def load_frozen_filtered(P):
        fz = orig_load(PL.Paths(cfg))    # full frozen integrity check (code, route csv, GT hashes)
        if drop:
            fz = copy.deepcopy(fz)
            fz["routes"] = [r for r in fz["routes"] if r["route"] not in drop]
        return fz

    PL.Paths = PostHocPaths
    PL.load_frozen = load_frozen_filtered
    PL.log("POST-HOC EXPLORATORY evaluate", variant, "run", run, "dropped", drop)
    PL.cmd_evaluate(cfg, SimpleNamespace(run=run))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
