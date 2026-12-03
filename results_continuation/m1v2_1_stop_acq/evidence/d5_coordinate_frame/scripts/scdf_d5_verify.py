"""D-5 read-only verification: recorded image.transform vs planned global pose; test rule
recorded = planned - tile_center(planned), tile 2000 m, for large maps. Writes nothing in the repo."""
import sys, json, math
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from pathlib import Path
from continuation.lane_eval import geometry as G
from continuation.m1 import lane_pilot as LP
import carla_r2 as CR
LARGE = set(getattr(CR, "LARGE", []))
T = 2000.0
def tile_center(v): return math.floor(v / T) * T + T / 2

def audit(base, F):
    rows = []
    for unit, g in F.groupby("unit"):
        town = unit.split("_")[1]
        route = pd.read_csv(Path(".") / g.route_csv.iloc[0])
        want = {}
        for p in g.pose:
            fr = LP.pose_frame(route.iloc[int(p)])
            want[f"{int(p):03d}"] = (G.world_to_camera(fr)[1], route.iloc[int(p)])
        for d in sorted((base / unit).glob("fog*/session_*")):
            if not (d / "frames_rendered.csv").exists(): continue
            fr = pd.read_csv(d / "frames_rendered.csv", dtype={"name": str})
            for x in fr.itertuples():
                if x.name not in want: continue
                w, r = want[x.name]
                rec = np.array([x.cam_x, x.cam_y, x.cam_z])
                off_obs = rec - w
                if town in LARGE:
                    off_pred = np.array([-tile_center(w[0]), -tile_center(w[1]), 0.0])
                else:
                    off_pred = np.zeros(3)
                rows.append({"unit": unit, "town": town, "large": town in LARGE, "batch": f"{d.parent.name}/{d.name}", "name": x.name,
                             "off_x": off_obs[0], "off_y": off_obs[1], "off_z": off_obs[2],
                             "pred_x": off_pred[0], "pred_y": off_pred[1],
                             "raw_dev_m": float(np.linalg.norm(off_obs)),
                             "corrected_dev_m": float(np.linalg.norm(rec - off_pred - w)),
                             "dyaw": (x.cam_yaw - r.yaw + 180) % 360 - 180, "dpitch_rec_minus_route": x.cam_pitch - r.pitch, "droll": x.cam_roll - r.roll})
    return pd.DataFrame(rows)

print("LARGE maps in carla_r2:", sorted(LARGE))
F = pd.read_csv("results_continuation/m1v2_1_stop_acq/frozen/acq_frames.csv")
A = audit(Path("results_continuation/m1v2_1_stop_acq/renders"), F)
A["pred_match"] = (A.off_x.round(-3) == A.pred_x) & (A.off_y.round(-3) == A.pred_y)
print("ACQ frames:", len(A), "batches:", A.groupby(["unit", "batch"]).ngroups)
S = A.groupby("unit").agg(town=("town", "first"), large=("large", "first"), batches=("batch", "nunique"), frames=("name", "size"),
                          off_x_u=("off_x", lambda s: sorted(set(s.round(-3)))), off_y_u=("off_y", lambda s: sorted(set(s.round(-3)))),
                          pred_match=("pred_match", "all"), raw_max=("raw_dev_m", "max"), corr_max=("corrected_dev_m", "max"),
                          dz_max=("off_z", lambda s: s.abs().max()), dyaw_max=("dyaw", lambda s: s.abs().max()), droll_max=("droll", lambda s: s.abs().max()))
pd.set_option("display.width", 250)
print(S.to_string())
print("ALL pred_match:", bool(A.pred_match.all()), " max corrected dev m:", A.corrected_dev_m.max(), " frames corrected<0.01:", int((A.corrected_dev_m < 0.01).sum()), "/", len(A))
bad_b = A.groupby(["unit", "batch"]).corrected_dev_m.max()
print("batches corrected max<0.01:", int((bad_b < 0.01).sum()), "/", len(bad_b))
# Screen-stage renders (same render function, earlier sessions)
Fs = F.copy()
scr = Path("results_continuation/m1v2_1_stop_screen/renders/stop")
B = audit(scr, F)
if len(B):
    B["pred_match"] = (B.off_x.round(-3) == B.pred_x) & (B.off_y.round(-3) == B.pred_y)
    print("SCREEN frames matching acq pose names:", len(B), "units:", B.unit.nunique(), "pred_match all:", bool(B.pred_match.all()), "max corrected:", B.corrected_dev_m.max())
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
A.to_csv(out / "d5_acq_frames.csv", index=False); S.to_csv(out / "d5_acq_units.csv")
if len(B): B.to_csv(out / "d5_screen_frames.csv", index=False)
