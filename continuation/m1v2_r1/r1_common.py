"""M1 v2 pilot remediation r1: shared paths/helpers. Reads the original pilot (results_continuation/m1v2) READ-ONLY;
writes only under results_continuation/m1v2_r1/."""
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

REPO = Path.home() / "Do_with_collected_data/scdf"
ORIG = REPO / "results_continuation/m1v2"                 # original pilot, never written
ORIG_FROZEN = ORIG / "frozen"
OUT = Path(os.environ.get("SCDF_R1_OUT", str(REPO / "results_continuation/m1v2_r1")))  # override only for dry runs
FROZEN = OUT / "frozen_r1"
RENDERS = OUT / "renders"
LOGS = OUT / "logs"
AN = OUT / "analysis"
XODR = REPO.parent / "third_party/carla_0.9.16/CARLA/CarlaUE4/Content/Carla/Maps/OpenDrive"
SEED = 20261120
LANE_POSES = list(range(0, 100, 2))
TARGETS = [9, 15, 21, 25, 30, 35]
TAU_M = 0.30
D1_UNITS = ["P_straight_Town06", "P_curve_Town04"]       # offset-pose sanity units (pilot units, excluded from evaluation)
D1_LAT_M = 0.8                                            # lateral offset ~ U(-0.8, 0.8) m
D1_YAW_DEG = 3.0                                          # yaw offset ~ U(-3, 3) deg
D2_POSES = 20                                             # STOP screen poses per encounter (evenly spaced over eligible)
D2_FOGS = [0, 60]
STOP_RANGE_M = (8.0, 60.0)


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


def tree_manifest(root):
    """sha256 of every file under root (relative path -> sha)."""
    root = Path(root)
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}
