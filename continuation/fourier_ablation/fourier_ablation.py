"""POST-HOC Fourier ablation (plan section 6). Original score preserved; one change at a time.

Reads data/recordings (35 x 181 frames) and results/final/fourier_monitor (read-only).
Writes only results_continuation/fourier_ablation/. CPU only. Env: scdf-ufld (cv2, numpy, pandas).

Variants (each differs from O in exactly one step):
  O   original frozen monitor/spectrum.py: gray(0-255) -> FFT -> shift -> |F|^2 -> log1p -> circle r<360
      -> normalise 2-D log-power to unit sum -> radial mean
  A1  mean subtraction: gray - mean(gray) before the FFT
  A2  DC removal: DC pixel (r = 0) excluded from normalisation and profile (bin 0 = 0)
  A3  no log: |F|^2 normalised (log1p removed)
  A4  paper-described order: log1p -> radial mean -> normalise the 1-D profile to unit sum
Distances: 'paired' = L1 to the same-position mean clear profile of the other four trials (original protocol,
reference-assisted); 'pooled' = L1 to the mean clear profile over all M0 frames (samples 51-137) of the other four
trials (reference-free at run time, as M0's img_specdist_pooled_full).
Run: ~/miniconda3/envs/scdf-ufld/bin/python -I continuation/fourier_ablation/fourier_ablation.py
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path.home() / "Do_with_collected_data/scdf"
REC = REPO / "data/recordings"
ORIG = REPO / "results/final/fourier_monitor"
OUT = REPO / "results_continuation/fourier_ablation"
SEVS = [0, 15, 30, 45, 60, 75, 90]
TRIALS = [1, 2, 3, 4, 5]
M0_SIDS = list(range(51, 138))
VARIANTS = ["O", "A1_meansub", "A2_noDC", "A3_nolog", "A4_paperorder"]
H, W = 720, 1280
_yy, _xx = np.indices((H, W))
R = np.sqrt((_xx - W // 2) ** 2 + (_yy - H // 2) ** 2).astype(np.int32)
RMAX = min(W // 2, H // 2)
VALID = R < RMAX
RV = R[VALID]
CNT = np.bincount(RV, minlength=RMAX)
VALID_NODC = VALID & (R > 0)
RV_NODC = R[VALID_NODC]
CNT_NODC = np.bincount(RV_NODC, minlength=RMAX)


def rec_dir(s, t):
    w = "clear" if s == 0 else "fog"
    return REC / f"stop3_{w}_{s}_drift_0p75_trial_{t}"


def _radial(vals, rv, cnt):
    return (np.bincount(rv, weights=vals, minlength=RMAX) / np.maximum(cnt, 1))[:RMAX]


def variant_profiles(gray):
    """gray: float64 0-255 (cv2 BGR2GRAY of the uint8 image, as the original)."""
    P = np.abs(np.fft.fftshift(np.fft.fft2(gray))) ** 2
    Pm = np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean()))) ** 2
    lp = np.log1p(P)
    out = {}
    v = lp[VALID]; out["O"] = _radial(v / v.sum(), RV, CNT)
    v = np.log1p(Pm)[VALID]; out["A1_meansub"] = _radial(v / v.sum(), RV, CNT)
    v = lp[VALID_NODC]; out["A2_noDC"] = _radial(v / v.sum(), RV_NODC, CNT_NODC)
    v = P[VALID]; out["A3_nolog"] = _radial(v / v.sum(), RV, CNT)
    p = _radial(lp[VALID], RV, CNT); out["A4_paperorder"] = p / p.sum()
    return out


def m0_style_profile(gray255):
    """Exact M0 radial_profile (gray/255, A4 order) to validate the pooled machinery against M0 scores."""
    g = gray255 / 255.0
    p = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2)
    prof = np.bincount(R[VALID], p[VALID], minlength=RMAX) / np.maximum(CNT, 1)
    return prof / prof.sum()


def job(args):
    s, t, sid = args
    img = cv2.imread(str(rec_dir(s, t) / "frames" / f"{sid:04d}.png"), cv2.IMREAD_COLOR)
    if img is None or img.shape[:2] != (H, W):
        raise RuntimeError(f"bad image {s} {t} {sid}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    pr = variant_profiles(gray)
    pr["M0style"] = m0_style_profile(gray) if sid in M0_SIDS else None
    return (s, t, sid), pr


# ---------------------------------------------------------------- brightness sensitivity
GAINS = [0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 2.0]
OFFSETS = [-40, -20, 20, 40]
GAMMAS = [0.7, 1.4]


def transforms(img, matched_gain):
    f = img.astype(np.float64)
    out = [("gain", g, f * g) for g in GAINS] + [("offset", o, f + o) for o in OFFSETS]
    out += [("gamma", gm, 255.0 * (f / 255.0) ** gm) for gm in GAMMAS]
    out.append(("matched_gain_fog30", matched_gain, f * matched_gain))
    return out


def image_only(img_u8):
    gray = cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    dark = cv2.erode(img_u8.min(axis=2), np.ones((15, 15), np.uint8)).astype(np.float64) / 255.0
    return {"contrast": float(gray.std()), "darkchannel": float(dark.mean()), "brightness": float(gray.mean())}


def bjob(args):
    t, sid, matched_gain = args
    img = cv2.imread(str(rec_dir(0, t) / "frames" / f"{sid:04d}.png"), cv2.IMREAD_COLOR)
    rows = []
    for kind, val, f in transforms(img, matched_gain):
        clip_hi = float((f > 255).mean()); clip_lo = float((f < 0).mean())
        u8 = np.clip(np.rint(f), 0, 255).astype(np.uint8)
        gray = cv2.cvtColor(u8, cv2.COLOR_BGR2GRAY).astype(np.float64)
        pr = variant_profiles(gray)
        rows.append({"trial": t, "sample_id": sid, "transform": kind, "value": val, "clip_hi_frac": clip_hi,
                     "clip_lo_frac": clip_lo, **image_only(u8), **{f"prof_{k}": v for k, v in pr.items()}})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {(s, t): pd.read_csv(rec_dir(s, t) / "frames.csv") for s in SEVS for t in TRIALS}
    # Only samples 51-137 have real PNGs for 34/35 recordings on this server (others are LFS pointers; not pulled,
    # to leave data/ untouched). Restrict to the M0 frame set; position-level reproduction stays exact.
    sids = [s for s in sorted(set.intersection(*[set(m.sample_id) for m in meta.values()])) if s in M0_SIDS]
    jobs = [(s, t, sid) for s in SEVS for t in TRIALS for sid in sids]
    with ProcessPoolExecutor(32) as ex:
        res = dict(ex.map(job, jobs, chunksize=8))
    print(f"profiles: {len(res)} frames, {len(sids)} positions", flush=True)
    dist = {(r.severity if False else s, t, int(r.sample_id)): float(r.distance_to_sign_m)
            for (s, t), m in meta.items() for r in m.itertuples()}

    # ---- paired (original protocol) distances for every variant
    rows = []
    for v in VARIANTS:
        for t in TRIALS:
            others = [o for o in TRIALS if o != t]
            for sid in sids:
                ref = np.mean([res[(0, o, sid)][v] for o in others], axis=0)
                for s in SEVS:
                    rows.append({"variant": v, "severity": s, "trial": t, "sample_id": sid,
                                 "distance_to_sign_m": dist[(s, t, sid)],
                                 "paired_l1": float(np.abs(res[(s, t, sid)][v] - ref).sum())})
    PD = pd.DataFrame(rows)
    PD.to_csv(OUT / "position_distances_paired_variants.csv", index=False)

    # ---- reproduction check of O against the frozen saved output
    orig = pd.read_csv(ORIG / "position_distances.csv")
    o = PD[PD.variant == "O"].merge(orig, on=["severity", "trial", "sample_id"])
    orig = orig[orig.sample_id.isin(sids)]
    rep = {"position_subset": "samples 51-137 (M0 frame set); trial aggregates and threshold use 87 of 181 positions "
                              "and therefore differ from the saved 181-position values (informational only)",
           "n_compared": int(len(o)), "n_saved": int(len(orig)),
           "max_abs_diff": float((o.paired_l1 - o.spectral_distance_l1).abs().max()),
           "max_rel_diff": float(((o.paired_l1 - o.spectral_distance_l1).abs() / o.spectral_distance_l1).max())}
    trial_O = o.groupby(["severity", "trial"]).paired_l1.mean()
    ot = pd.read_csv(ORIG / "trial_distances.csv").set_index(["severity", "trial"]).spectral_distance
    rep["trial_max_abs_diff"] = float((trial_O - ot).abs().max())
    thr_saved = float(pd.read_csv(ORIG / "threshold.csv").threshold_mu0_plus_3sigma0.iloc[0])

    # ---- per-variant summaries (original protocol: position-aggregate, clear mu0 + 3 sigma0 over 5 trials)
    clear_win = [set(PD[(PD.variant == "O") & (PD.severity == 0) & (PD.trial == t) & PD.distance_to_sign_m.between(20, 26)].sample_id)
                 for t in TRIALS]
    win = sorted(set.intersection(*clear_win))
    sev_rows, abl, f3045 = [], [], []
    for v in VARIANTS:
        d = PD[PD.variant == v]
        tr = d.groupby(["severity", "trial"]).paired_l1.mean().rename("D").reset_index()
        c = tr[tr.severity == 0].D.to_numpy()
        mu0, s0 = float(c.mean()), float(c.std(ddof=1)); thr = mu0 + 3 * s0
        tr["alert"] = (tr.D > thr).astype(int)
        wtr = d[d.sample_id.isin(win)].groupby(["severity", "trial"]).paired_l1.mean().rename("Dwin").reset_index()
        tr = tr.merge(wtr, on=["severity", "trial"])
        for s, g in tr.groupby("severity"):
            sev_rows.append({"variant": v, "severity": s, "mean_D": g.D.mean(), "sd_D": g.D.std(ddof=1),
                             "alerts_of_5": int(g.alert.sum()), "mean_D_20_26m": g.Dwin.mean(), "sd_D_20_26m": g.Dwin.std(ddof=1),
                             "mean_D_over_mu0": g.D.mean() / mu0})
        p = tr.pivot(index="trial", columns="severity", values="Dwin")
        pfull = tr.pivot(index="trial", columns="severity", values="D")
        f3045.append({"variant": v, "fog45_minus_fog30_full_mean": float((pfull[45] - pfull[30]).mean()),
                      "trials_fog30_gt_fog45_full": int((pfull[30] > pfull[45]).sum()),
                      "fog45_minus_fog30_20_26m_mean": float((p[45] - p[30]).mean()),
                      "trials_fog30_gt_fog45_20_26m": int((p[30] > p[45]).sum())})
        ms = tr.groupby("severity").Dwin.mean()
        abl.append({"variant": v, "mu0": mu0, "sigma0": s0, "threshold": thr,
                    "alert_trials_by_severity": "/".join(str(int(tr[tr.severity == s].alert.sum())) for s in SEVS),
                    "monotone_full": bool(np.all(np.diff(tr.groupby("severity").D.mean().to_numpy()) > 0)),
                    "peak_severity_20_26m": int(ms.idxmax()), "local_peak_at_fog30_20_26m": bool(ms[30] > ms[15] and ms[30] > ms[45]),
                    "spearman_with_O_positions": float(pd.Series(d.paired_l1.to_numpy()).rank().corr(
                        pd.Series(PD[PD.variant == "O"].paired_l1.to_numpy()).rank()))})
    if True:
        o_sev = pd.DataFrame(sev_rows).query("variant == 'O'")
        saved_w = pd.read_csv(REPO / "results/final/figures_trustworthiness/fourier_20_26m_summary.csv")
        rep["window_ids"] = [int(win[0]), int(win[-1]), len(win)]
        rep["window_mean_max_abs_diff"] = float((o_sev.set_index("severity").mean_D_20_26m - saved_w.set_index("severity").mean_spectral_distance).abs().max())
        rep["threshold_recomputed"] = float(abl[0]["threshold"]); rep["threshold_saved"] = thr_saved
    rep["window_subset_of_m0_set"] = bool(set(win) <= set(sids))
    rep["PASS_position_level"] = bool(rep["n_compared"] == rep["n_saved"] and rep["max_rel_diff"] < 1e-9)
    rep["PASS_window_20_26m"] = bool(rep["window_subset_of_m0_set"] and
                                     rep["window_mean_max_abs_diff"] < 1e-9 * saved_w.mean_spectral_distance.abs().max())
    pd.DataFrame(sev_rows).to_csv(OUT / "severity_summary_variants.csv", index=False)
    pd.DataFrame(abl).merge(pd.DataFrame(f3045), on="variant").to_csv(OUT / "ablation_table.csv", index=False)

    # ---- frame scores on the M0 frame set (paired = reference-assisted diagnostic; pooled = reference-free)
    sc = []
    for s in SEVS:
        for t in TRIALS:
            for sid in M0_SIDS:
                sc.append({"severity": s, "trial": t, "sample_id": sid})
    SC = pd.DataFrame(sc)
    for v in VARIANTS:
        SC = SC.merge(PD[(PD.variant == v)][["severity", "trial", "sample_id", "paired_l1"]].rename(columns={"paired_l1": f"four_{v}_paired"}),
                      on=["severity", "trial", "sample_id"], how="left")
        pooled = np.zeros(len(SC))
        for t in TRIALS:
            ref = np.mean([res[(0, o, sid)][v] for o in TRIALS if o != t for sid in M0_SIDS], axis=0)
            m = (SC.trial == t).to_numpy()
            pooled[m] = [np.abs(res[(s, t, sid)][v] - ref).sum() for s, sid in zip(SC.severity[m], SC.sample_id[m])]
        SC[f"four_{v}_pooled"] = pooled
    # M0-style pooled reproduction vs M0's saved img_specdist_pooled_full
    m0s = np.zeros(len(SC))
    for t in TRIALS:
        ref = np.mean([res[(0, o, sid)]["M0style"] for o in TRIALS if o != t for sid in M0_SIDS], axis=0)
        m = (SC.trial == t).to_numpy()
        m0s[m] = [np.abs(res[(s, t, sid)]["M0style"] - ref).sum() for s, sid in zip(SC.severity[m], SC.sample_id[m])]
    m0 = pd.read_csv(REPO / "results_continuation/monitoring/m0/run_1/scores_image.csv")
    chk = SC[["severity", "trial", "sample_id"]].assign(m0s=m0s).merge(m0, on=["severity", "trial", "sample_id"])
    rep["m0_pooled_specdist_max_abs_diff"] = float((chk.m0s - chk.img_specdist_pooled_full).abs().max())
    rep["m0_pooled_specdist_rows"] = int(len(chk))
    SC.to_csv(OUT / "scores_fourier_variants_m0set.csv", index=False)
    (OUT / "reproduction_check.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)

    # ---- brightness sensitivity (clear frames; subset of M0 positions, every 2nd)
    br = []
    fog30_gray = {}
    bj = []
    for t in TRIALS:
        for sid in M0_SIDS[::2]:
            a = cv2.cvtColor(cv2.imread(str(rec_dir(0, t) / "frames" / f"{sid:04d}.png")), cv2.COLOR_BGR2GRAY).mean()
            b = cv2.cvtColor(cv2.imread(str(rec_dir(30, t) / "frames" / f"{sid:04d}.png")), cv2.COLOR_BGR2GRAY).mean()
            bj.append((t, sid, float(b / a)))
    with ProcessPoolExecutor(32) as ex:
        for rows in ex.map(bjob, bj, chunksize=2):
            br.extend(rows)
    out = []
    for r in br:
        t, sid = r["trial"], r["sample_id"]
        row = {k: r[k] for k in ("trial", "sample_id", "transform", "value", "clip_hi_frac", "clip_lo_frac", "contrast", "darkchannel", "brightness")}
        for v in VARIANTS:
            ref = np.mean([res[(0, o, sid)][v] for o in TRIALS if o != t], axis=0)
            row[f"paired_{v}"] = float(np.abs(r[f"prof_{v}"] - ref).sum())
        out.append(row)
    BR = pd.DataFrame(out)
    # fog references at the same positions for scale: paired distance at fog 30 / 45 / 90
    ref_rows = PD[PD.sample_id.isin(M0_SIDS[::2]) & PD.severity.isin([0, 30, 45, 90])]
    BR.to_csv(OUT / "brightness_sensitivity_frames.csv", index=False)
    ref_rows.groupby(["variant", "severity"]).paired_l1.mean().rename("mean_paired_l1").reset_index().to_csv(
        OUT / "brightness_sensitivity_fog_reference.csv", index=False)
    summ = BR.groupby(["transform", "value"]).agg(n=("trial", "size"), clip_hi_frac=("clip_hi_frac", "mean"),
                                                  clip_lo_frac=("clip_lo_frac", "mean"), brightness=("brightness", "mean"),
                                                  contrast=("contrast", "mean"), darkchannel=("darkchannel", "mean"),
                                                  **{f"paired_{v}": (f"paired_{v}", "mean") for v in VARIANTS}).reset_index()
    summ.to_csv(OUT / "brightness_sensitivity_summary.csv", index=False)
    print("brightness rows", len(BR), flush=True)


if __name__ == "__main__":
    sys.exit(main())
