"""POST-HOC extension of M0 (plan sections 6-7). Frozen M0 code imported UNMODIFIED; new monitors are registered
in memory only. Labels, LOO-by-trial clear calibration, strata, support rule, metrics and alert budgets are M0's.

New monitors (all post-hoc, primary=False):
  four_<variant>_pooled   image_only            Fourier ablation variants, reference-free pooled clear reference
  four_<variant>_paired   diagnostic_reference  same-position clear reference (needs a paired clear image; not deployable)
  iqa_niqe, iqa_brisque   image_only            standard no-reference IQA (pyiqa)
  lane_msp_far            model_dependent       1 - max softmax prob of UFLD row classification (Hendrycks & Gimpel 2017)
  lane_energy_far         model_dependent       energy = -logsumexp(row-classification logits) (Liu et al. 2020)
  lane_exist_energy_far   model_dependent       energy of the existence logits
  lane_maha_feat          model_dependent       Mahalanobis distance of UFLD backbone GAP features to clear frames of the
                                                other four trials, Ledoit-Wolf shrinkage (Lee et al. 2018, single class)
STOP: the published MSP baseline is M0's existing stop_maxconf_neg (1 - max detection confidence); no new STOP score.
Run: ~/miniconda3/envs/scdf-ufld/bin/python -I continuation/monitoring_ext/m0_ext_eval.py <run>
"""
import json
import sys
from pathlib import Path

REPO = Path.home() / "Do_with_collected_data/scdf"
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from continuation.monitoring import m0 as M0  # noqa: E402  (frozen, unmodified)

M0R = REPO / "results_continuation/monitoring/m0/run_1"
EXT = REPO / "results_continuation/monitoring/m0_ext"
FA = REPO / "results_continuation/fourier_ablation"
VARIANTS = ["O", "A1_meansub", "A2_noDC", "A3_nolog", "A4_paperorder"]
KEY = ["severity", "trial", "sample_id"]
NEW = {}
for v in VARIANTS:
    NEW[f"four_{v}_pooled"] = ("image_only", True, False, "all")
    NEW[f"four_{v}_paired"] = ("diagnostic_reference", False, False, "all")
NEW.update({"iqa_niqe": ("image_only", True, False, "all"), "iqa_brisque": ("image_only", True, False, "all"),
            "lane_msp_far": ("model_dependent", True, False, "lane"), "lane_energy_far": ("model_dependent", True, False, "lane"),
            "lane_exist_energy_far": ("model_dependent", True, False, "lane"), "lane_maha_feat": ("model_dependent", True, False, "lane")})


def ledoit_wolf(X):
    n, p = X.shape
    Xc = X - X.mean(0)
    S = Xc.T @ Xc / n
    m = np.trace(S) / p
    d2 = np.sum((S - m * np.eye(p)) ** 2)
    sq = np.sum(Xc ** 2, axis=1)
    b2 = (np.sum(sq ** 2) - 2 * np.einsum("ij,jk,ik->", Xc, S, Xc) + n * np.sum(S ** 2)) / n ** 2
    shrink = min(b2, d2) / d2
    return shrink * m * np.eye(p) + (1 - shrink) * S, float(shrink)


def new_scores():
    four = pd.read_csv(FA / "scores_fourier_variants_m0set.csv")
    iqa = pd.read_csv(EXT / "nriqa/nriqa_raw.csv").rename(columns={"niqe": "iqa_niqe", "brisque_matlab": "iqa_brisque"})
    u = pd.read_csv(EXT / "ufld_cpu/ufld_cpu_scores_raw.csv")
    Fe = np.load(EXT / "ufld_cpu/backbone_gap_features.npy")
    lane = u[KEY].copy()
    lane["lane_msp_far"] = 1 - u.msp_far
    lane["lane_energy_far"] = -u.neg_energy_far
    lane["lane_exist_energy_far"] = -u.exist_neg_energy_far
    maha, shr = np.zeros(len(u)), {}
    for t in M0.TRIALS:
        cal = ((u.severity == 0) & (u.trial != t)).to_numpy()
        tgt = (u.trial == t).to_numpy()
        mu = Fe[cal].mean(0)
        cov, shr[t] = ledoit_wolf(Fe[cal])
        P = np.linalg.inv(cov)
        D = Fe[tgt] - mu
        maha[tgt] = np.sqrt(np.einsum("ij,jk,ik->i", D, P, D))
    lane["lane_maha_feat"] = maha
    img_new = four.merge(iqa, on=KEY)
    return img_new, lane, shr


def main(k):
    out = EXT / f"run_{k}"
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    M0.MONITORS.update(NEW)                     # in-memory registration only
    lab = pd.read_csv(M0R / "labels.csv")
    img = pd.read_csv(M0R / "scores_image.csv")
    lanes = pd.read_csv(M0R / "scores_lane_model.csv")
    stops = pd.read_csv(M0R / "scores_stop_model.csv")
    img_new, lane_new, shr = new_scores()
    leak = sorted(set(img_new.columns) | set(lane_new.columns))
    forbidden = {"fail", "distance_m", "distance_to_sign_m", "gt_x", "camera_range_m", "route_s_m"}
    assert not (set(leak) & forbidden)
    img_new.merge(lane_new, on=KEY, how="left").to_csv(out / "new_scores.csv", index=False)
    seed = M0.PROTOCOL["random_seed"]
    acc = {n: [] for n in ("metrics", "riskcov", "trialvar", "alerts")}
    for target in sorted(lab.target.unique()):
        x = lab[lab.target == target].reset_index(drop=True)
        x = x.merge(img, on=KEY, how="left").merge(img_new, on=KEY, how="left")
        if target.startswith("lane"):
            x = x.merge(lanes, on=KEY, how="left").merge(lane_new, on=KEY, how="left")
            x["distance_oracle"] = x.distance_m
        else:
            det = target.split("_")[-1]
            x = x.merge(stops[stops.detector == det].drop(columns="detector"), on=KEY, how="left")
            x["distance_oracle"] = x.distance_m if target.startswith("stop_miss") else -x.distance_m
        x["fog_oracle"] = x.severity.astype(float)
        x["random"] = np.random.default_rng(seed).random(len(x))
        mt, rc, tv, ab, z = M0.evaluate_target(x, target, seed)
        for n, v in (("metrics", mt), ("riskcov", rc), ("trialvar", tv), ("alerts", ab)):
            acc[n].append(v)
        keep = KEY + ["distance_m", "fail"] + (["band"] if "band" in z.columns else []) + [m for m in M0.monitors_for(target) if m in z.columns]
        z[keep].to_csv(out / f"z_{target}.csv.gz", index=False)
    for n, v in acc.items():
        pd.concat(v, ignore_index=True).to_csv(out / f"{n}.csv", index=False)
    # regression check: original M0 monitors must reproduce m0/run_1 exactly
    new = pd.concat(acc["metrics"], ignore_index=True)
    old = pd.read_csv(M0R / "metrics.csv")
    j = old.dropna(subset=["monitor"]).merge(new, on=["target", "stratum", "key", "monitor"], suffixes=("_old", "_new"))
    reg = {"rows_old": int(old.monitor.notna().sum()), "rows_matched": int(len(j)),
           "max_abs_diff_auroc": float((j.auroc_old - j.auroc_new).abs().max()),
           "max_abs_diff_auprc": float((j.auprc_old - j.auprc_new).abs().max()),
           "mahalanobis_ledoit_wolf_shrinkage_by_heldout_trial": shr}
    reg["PASS"] = bool(reg["rows_old"] == reg["rows_matched"] and reg["max_abs_diff_auroc"] == 0 and reg["max_abs_diff_auprc"] == 0)
    (out / "regression_check.json").write_text(json.dumps(reg, indent=1))
    print(json.dumps(reg, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
