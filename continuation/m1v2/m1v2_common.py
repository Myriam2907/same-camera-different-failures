"""M1 v2 pilot: shared paths and helpers. All outputs under results_continuation/m1v2/."""
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path.home() / "Do_with_collected_data/scdf"
OUT = REPO / "results_continuation/m1v2"
FROZEN = OUT / "frozen"
RENDERS = OUT / "renders"
LOGS = OUT / "logs"
XODR = REPO.parent / "third_party/carla_0.9.16/CARLA/CarlaUE4/Content/Carla/Maps/OpenDrive"
SEED = 20261119
LANE_FOGS = {"A": [0, 60, 90], "B": [0, 60]}
STOP_FOGS = {"A": [0, 60, 90], "B": [0, 60]}
LANE_POSES = list(range(0, 100, 2))            # 50 poses over 50 m
TARGETS = [9, 15, 21, 25, 30, 35]
STOP_RANGE_M = (8.0, 60.0)
THR = {"yolo": {"original": 0.041, "fpb_0.05": 0.034}, "rfdetr": {"original": 0.043, "fpb_0.05": 0.292}}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(*a):
    print(f"[{now()}]", *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, default=str)); os.replace(tmp, p)


def read_json(p):
    return json.loads(Path(p).read_text())


def batch_dir(kind, unit, fog, session):
    return RENDERS / kind / unit / f"fog{fog:02d}" / f"session_{session}"


def done(d):
    return (Path(d) / "DONE").exists()
