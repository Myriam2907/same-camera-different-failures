"""M1 v2 r2 (final design remediation) shared constants. Reads r1 / pilot outputs read-only; writes only under OUT2."""
import os
import sys
from pathlib import Path

REPO = Path.home() / "Do_with_collected_data/scdf"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "continuation/m1v2"))
sys.path.insert(0, str(REPO / "continuation/m1v2_r1"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import r1_common as C1  # noqa: E402  (read-only paths of the pilot and r1)

OUT2 = Path(os.environ.get("SCDF_R2_OUT", str(REPO / "results_continuation/m1v2_r2")))
FROZEN2 = OUT2 / "frozen_r2"
AN2 = OUT2 / "analysis"
LOGS2 = OUT2 / "logs"
RENDERS2 = OUT2 / "renders"
STATE2 = OUT2 / "state"
MAPS = REPO.parent / "third_party/carla_0.9.16/CARLA/CarlaUE4/Content/Carla/Maps"
INV = REPO / "results_continuation/m1v2_design/inventory"
R1 = C1.OUT
SEED = 20261121
STOP_FOGS_FULL = [0, 15, 30, 45, 60, 75, 90]     # v1 / design fog levels
STOP_RANGE_M = C1.STOP_RANGE_M
D3_POSES = 20                                    # per encounter, evenly spaced over eligible poses (same rule as D2)

now, log, sha, write_json, read_json = C1.now, C1.log, C1.sha, C1.write_json, C1.read_json


def xodr(town):
    base = town.replace("_Opt", "")
    p = MAPS / "OpenDrive" / f"{base}.xodr"
    return p if p.exists() else MAPS / base / "OpenDrive" / f"{base}.xodr"


def done(d):
    return (d / "DONE").exists()


def batch_dir(kind, unit, fog, session):
    return RENDERS2 / kind / unit / f"fog{fog:02d}" / f"session_{session}"
