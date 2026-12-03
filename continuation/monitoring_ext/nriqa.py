"""POST-HOC: standard no-reference image quality (NIQE, Mittal et al. 2013; BRISQUE, Mittal et al. 2012) for the
M0 frame set, using the pyiqa reference implementations (pyiqa 0.1.13, CPU). Higher = worse quality.
Outputs: results_continuation/monitoring/m0_ext/nriqa/. Env: scdf-iqa (separate; existing envs untouched).
Run: ~/miniconda3/envs/scdf-iqa/bin/python -I continuation/monitoring_ext/nriqa.py
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.home() / "Do_with_collected_data/scdf"
OUT = REPO / "results_continuation/monitoring/m0_ext/nriqa"
SEVS = [0, 15, 30, 45, 60, 75, 90]
_M = {}


def path(s, t, sid):
    d = f"stop3_clear_0_drift_0p75_trial_{t}" if s == 0 else f"stop3_fog_{s}_drift_0p75_trial_{t}"
    return REPO / f"data/recordings/{d}/frames/{sid:04d}.png"


def init():
    import torch
    torch.set_num_threads(1)
    import pyiqa
    _M["niqe"] = pyiqa.create_metric("niqe", device="cpu")
    _M["brisque_matlab"] = pyiqa.create_metric("brisque_matlab", device="cpu")


def job(a):
    import torch
    from PIL import Image
    s, t, sid = a
    with Image.open(path(s, t, sid)) as im:
        x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        return {"severity": s, "trial": t, "sample_id": sid,
                "niqe": float(_M["niqe"](x)), "brisque_matlab": float(_M["brisque_matlab"](x))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    init()  # download/verify weights once in the parent before forking
    import pyiqa
    meta = {"pyiqa": pyiqa.__version__, "niqe_lower_better": bool(_M["niqe"].lower_better),
            "brisque_matlab_lower_better": bool(_M["brisque_matlab"].lower_better), "note": "pyiqa brisque (torch) raised a shape error on ~40% of fog frames; brisque_matlab (MATLAB-compatible BRISQUE model) used instead (post-hoc implementation choice)"}
    jobs = [(s, t, sid) for s in SEVS for t in range(1, 6) for sid in range(51, 138)]
    with ProcessPoolExecutor(24, initializer=init) as ex:
        rows = list(ex.map(job, jobs, chunksize=4))
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "nriqa_raw.csv", index=False)
    meta["frames"] = len(D)
    meta["by_severity_mean"] = D.groupby("severity")[["niqe", "brisque_matlab"]].mean().round(3).to_dict()
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main())
