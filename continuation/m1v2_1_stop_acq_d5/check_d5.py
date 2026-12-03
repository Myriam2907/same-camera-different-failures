"""D-5 coordinate-frame correction of the STOP v2.1a acquisition pose check (re-check only; no rendering, no image change).

The frozen check (stop_acq_v21a.py cmd_check, sha256 106402ec...) compares image.transform (sensor-frame header, recorded
in frames_rendered.csv) with the planned camera position in the CARLA API/map frame. On large maps CARLA rebases the UE
world origin; image.transform is reported relative to the rebased origin O while the API/map frame is global, so
global = recorded + O. O per unit is taken from the frozen D-5 table, measured independently via the CARLA API probe
(camera.get_transform() - image.transform), see evidence/d5_coordinate_frame/. This script executes the frozen cmd_check
with exactly ONE source line replaced (the pose-deviation line); tolerance 0.01 m, completeness, S-INIT, SG1 and exit
codes are unchanged. Non-large towns use O = 0 (identical to the original check).
Usage: python -I check_d5.py
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

REPO = Path.home() / "Do_with_collected_data/scdf"
SRC = REPO / "continuation/m1v2_1_stop_acq/stop_acq_v21a.py"
OUT = REPO / "results_continuation/m1v2_1_stop_acq"
TABLE = OUT / "protocol/D5_ORIGIN_TABLE.json"
SRC_SHA = "106402ec0e46f45a396381e52ea883fb88b9ddb67264841d30045c53fa1612e2"
OLD = "dev = [float(np.linalg.norm(np.array([x.cam_x, x.cam_y, x.cam_z]) - want[x.name])) for x in fr.itertuples()]"
NEW = "dev = [float(np.linalg.norm(np.array([x.cam_x, x.cam_y, x.cam_z]) + D5_ORIGIN[unit] - want[x.name])) for x in fr.itertuples()]"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert sha(SRC) == SRC_SHA, "frozen stop_acq_v21a.py changed"
    tab = json.loads(TABLE.read_text())
    assert tab.get("frozen") is True, "D-5 origin table not frozen"
    src = SRC.read_text()
    assert src.count(OLD) == 1, "pose-deviation line not found exactly once"
    patched = src.replace(OLD, NEW)
    assert sum(a != b for a, b in zip(src.splitlines(), patched.splitlines())) == 1
    sys.path.insert(0, str(REPO))
    ns = {"__name__": "stop_acq_v21a_d5", "__file__": str(SRC)}
    exec(compile(patched, f"{SRC} [D-5 one-line patch]", "exec"), ns)
    origin = {u: np.array(v["origin_xyz"], dtype=float) for u, v in tab["units"].items()}
    import pandas as pd
    units = sorted(pd.read_csv(OUT / "frozen/acq_frames.csv").unit.unique())
    missing = [u for u in units if u not in origin]
    assert not missing, f"no D-5 origin for {missing}"
    ns["D5_ORIGIN"] = origin
    ns["cmd_check"](None)          # writes analysis/*, logs, exits 0 (pass) or 3 (fail) exactly as the frozen check


if __name__ == "__main__":
    main()
