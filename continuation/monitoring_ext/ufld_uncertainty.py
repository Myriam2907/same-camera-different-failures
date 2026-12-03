"""POST-HOC: UFLD-v2 uncertainty / novelty features on CPU for the M0 frame set (plan section 7).

L1 saved decoded anchors but not the full logits or backbone features, so published scores that need them
(maximum softmax probability, energy, feature-space Mahalanobis) require a re-run. CPU only (no GPU used).
Reuses the frozen L1 loader (continuation/lane_eval/run_ufld_l1.py: s1_model, make_transform) unmodified;
only .cuda() is replaced by a no-op at runtime. Outputs: results_continuation/monitoring/m0_ext/ufld_cpu/.
Run: ~/miniconda3/envs/scdf-ufld/bin/python -I continuation/monitoring_ext/ufld_uncertainty.py
"""
import json
import sys
from pathlib import Path

REPO = Path.home() / "Do_with_collected_data/scdf"
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

torch.nn.Module.cuda = lambda self, *a, **k: self      # CPU only: neutralise .cuda() inside the frozen loader
torch.set_num_threads(24)
from continuation.lane_eval import run_ufld_l1 as L1R  # noqa: E402

UFLD = REPO.parent / "third_party/Ultra-Fast-Lane-Detection-v2"
OUT = REPO / "results_continuation/monitoring/m0_ext/ufld_cpu"
COND = {0: "clear_0", 15: "fog_15", 30: "fog_30", 45: "fog_45", 60: "fog_60", 75: "fog_75", 90: "fog_90"}
FAR = list(range(17, 25))      # same far anchors as M0 lane_pexist_far / lane_margin_far
LANES = [1, 2]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    net, cfg, info = L1R.s1_model(UFLD)
    if not info["S1_pass"]:
        raise SystemExit(f"checkpoint check failed: {info}")
    net.eval()
    tf = L1R.make_transform(cfg)
    feats = {}

    def hook(_m, _i, out):
        feats["fea"] = out[2].mean(dim=(2, 3))        # global average of the backbone's last stage (B, 512)
    net.model.register_forward_hook(hook)
    rows, F = [], []
    for s, c in COND.items():
        for t in range(1, 6):
            d = REPO / ("data/recordings/stop3_clear_0_drift_0p75_trial_%d/frames" % t if s == 0
                        else f"data/recordings/stop3_fog_{s}_drift_0p75_trial_{t}/frames")
            for sid in range(51, 138):
                with Image.open(d / f"{sid:04d}.png") as pil:
                    x = tf(pil.convert("RGB"))
                x = x[:, -cfg.train_height:, :].unsqueeze(0)
                with torch.no_grad():
                    pred = net(x)
                loc = pred["loc_row"][0][:, FAR][:, :, LANES].double()        # (cells, 8, 2)
                ex = pred["exist_row"][0][:, FAR][:, :, LANES].double()       # (2, 8, 2)
                sm = loc.softmax(0)
                rows.append({"severity": s, "trial": t, "sample_id": sid,
                             "pexist_far_cpu": float(ex.softmax(0)[1].mean()),
                             "msp_far": float(sm.max(0).values.mean()),
                             "neg_energy_far": float(torch.logsumexp(loc, 0).mean()),
                             "exist_neg_energy_far": float(torch.logsumexp(ex, 0).mean())})
                F.append(feats["fea"][0].double().numpy())
        print("done severity", s, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "ufld_cpu_scores_raw.csv", index=False)
    np.save(OUT / "backbone_gap_features.npy", np.stack(F).astype(np.float64))
    # validation against the frozen L1 GPU outputs used by M0 (lane_pexist_far = 1 - mean p_exist)
    m0 = pd.read_csv(REPO / "results_continuation/monitoring/m0/run_1/scores_lane_model.csv")
    j = R.merge(m0, on=["severity", "trial", "sample_id"])
    diff = (1 - j.pexist_far_cpu - j.lane_pexist_far).abs()
    val = {"frames": int(len(R)), "matched_to_m0": int(len(j)), "checkpoint": info["sha256"], "S1_pass": info["S1_pass"],
           "pexist_far_cpu_vs_gpu_max_abs_diff": float(diff.max()), "pexist_far_cpu_vs_gpu_median_abs_diff": float(diff.median()),
           "torch": torch.__version__, "device": "cpu", "threads": torch.get_num_threads()}
    (OUT / "validation.json").write_text(json.dumps(val, indent=1))
    print(json.dumps(val, indent=1))


if __name__ == "__main__":
    main()
