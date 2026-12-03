"""Build (and, with --freeze, freeze) the M1 v2.1 protocols from r2 outputs. CPU only.
  M1 v2.1-Lane  (confirmatory)  and  M1 v2.1-STOP (limited)  are separate documents with separate gates and stopping rules.
Without --freeze: writes a feasibility check to OUT2/protocols/feasibility.json (overwritable).
With --freeze: refuses to overwrite; writes protocol JSON + Markdown + sha256 manifest; refuses if any feasibility check
fails or an input is missing/pending. Budgets use render timings measured in r2 (DONE files), not assumptions.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_common as C  # noqa: E402

FOGS = C.STOP_FOGS_FULL
LANE_POSES = 50                         # 1 m spacing (pilot geometry: route points 0..98 step 2)
LANE_REPEAT_FOGS = [0, 60]
STOP_POSES = 30                         # evenly spaced over eligible 8-60 m poses (~10 per distance band)
STOP_REPEAT_FOGS = [0, 60]
G1_FRAMES_PER_CANDIDATE = 20 * 2 * 2    # 20 poses x fog 0/60 x 2 sessions
STOP_TARGET, STOP_MIN_CONF, STOP_MAX_SCREEN = 16, 10, 40
LANE_MIN_ROUTES, LANE_MIN_TOWNS = 12, 4
MB_PER_PNG = 0.89


def timings():
    rows = []
    for d in C.RENDERS2.glob("*/*/fog*/session_*"):
        f = d / "DONE"
        if f.exists():
            j = json.loads(f.read_text())
            rows.append({"kind": d.parts[-4], "unit": d.parts[-3], "s": j["seconds"], "n": j["frames"]})
    T = pd.DataFrame(rows)
    if not len(T):
        return None
    T["large"] = T.unit.str.contains("Town12|Town13")
    T["town15"] = T.unit.str.contains("Town15")
    out = {}
    for name, m in (("small_map", ~T.large & ~T.town15), ("town15", T.town15), ("large_map_12_13", T.large)):
        g = T[m]
        if len(g):
            out[name] = {"batches": int(len(g)), "s_per_frame_incl_warmup": round(float(g.s.sum() / g.n.sum()), 2),
                         "s_per_batch_median": round(float(g.s.median()), 1)}
    return out


def main(freeze):
    pdir = C.OUT2 / "protocols"
    pdir.mkdir(parents=True, exist_ok=True)
    checks, missing = {}, []
    need = [C.AN2 / "lane_g1_summary.json", C.AN2 / "lane_g1_routes.csv", C.AN2 / "stop_r2_encounters.json",
            C.FROZEN2 / "diag_plan.json", C.OUT2 / "lane_design/selection.csv"]
    for p in need:
        if not p.exists():
            missing.append(str(p))
    if missing:
        C.write_json(pdir / "feasibility.json", {"utc": C.now(), "missing": missing}); C.log("missing", missing); return
    tm = timings()
    plan = C.read_json(C.FROZEN2 / "diag_plan.json")
    # ------------------------------------------------------------ lane
    LG = C.read_json(C.AN2 / "lane_g1_summary.json")
    LR = pd.read_csv(C.AN2 / "lane_g1_routes.csv")
    ev = LR[LR.final_evaluation]
    cal = LR[LR.final_calibration]
    primary = ev[ev.inband_far_cells_21_30 >= 10]
    checks["lane_no_pending_g1"] = int(LG["pending"]) == 0
    checks["lane_primary_routes_ge_12"] = len(primary) >= LANE_MIN_ROUTES
    checks["lane_primary_towns_ge_4"] = primary.town.nunique() >= LANE_MIN_TOWNS
    checks["lane_calibration_ge_2"] = len(cal) >= 2
    n_lane = len(ev) + len(cal)
    lane_frames = n_lane * LANE_POSES * (len(FOGS) + len(LANE_REPEAT_FOGS))
    spf_s = (tm or {}).get("small_map", {}).get("s_per_frame_incl_warmup")
    lane_gpu_h = round(lane_frames * spf_s / 3600, 1) if spf_s else None
    lane = {
        "name": "M1 v2.1-Lane (confirmatory)", "status": "FROZEN" if freeze else "DRAFT", "utc": C.now(),
        "supersedes": "M1 v2 pilot design (results_continuation/m1v2_design/M1V2_DESIGN.md); pilot NO-GO and r1 NO-GO preserved",
        "routes": {"evaluation": ev[["route", "tier", "town", "inband_far_cells_21_30", "outband_far_cells_21_30", "disc_cells_25", "near_m1v1_route"]].to_dict("records"),
                   "calibration": cal[["route", "tier", "town"]].to_dict("records"),
                   "primary_analysis_routes": list(primary.route),
                   "selection": "continuation/m1v2_r2/design_r2_lane.py (geometry only, seeded 20261121); G1 + reserve replacement: analyze_r2_lane.py",
                   "g1_screen": "done in r2 (results_continuation/m1v2_r2/analysis/lane_g1_*); adopted as the protocol G1"},
        "acquisition": {"fogs": FOGS, "poses_per_route": LANE_POSES, "pose_spacing_m": 1.0, "session_A": "all fogs",
                        "session_B_repeat_fogs": LANE_REPEAT_FOGS, "render": "P1 (settle 60, warm-up 60, wind 0, ClearNoon + fog) + role_name=hero",
                        "gpu_policy": "only GPUs idle for 3 checks (util < 10 %, > 20 GB free); sessions A/B on opposite GPUs; never preempt other users"},
        "models": ["UFLD-v2 (L1 decode)", "CLRNet R18", "LaneATT R18"],
        "labels": {"rows": "per-pose GT rows at 9/15/21/25/30/35 m (r1 fix)", "eligibility": "E1-E4 (r1)",
                   "error": "curve-aware perpendicular lateral error on the local sloped road plane (primary); frozen row-scaled label = sensitivity",
                   "tau_m": {"primary": 0.30, "sensitivity": [0.15, 0.50]},
                   "cell_strata": "in-band |heading_rel| <= 10 deg vs out-of-band (GT geometry); GT-B3 fail at 25 m (positivity)"},
        "hypotheses": {
            "H-L1 (per model, 3 tests, Holm)": "on in-band eligible cells at 21/25/30 m, route-level correctness at fog 0 exceeds the mean over fog 60/75/90 (fog-induced far-lane loss generalises beyond the single §5 route)",
            "H-L2 (2 tests, Holm)": "the H-L1 fog loss of UFLD-v2 exceeds that of CLRNet and of LaneATT (model-specific loss seen on the §5 straight route)",
            "unit": "route (n = primary_analysis_routes); test: one-sided exact sign-flip permutation test on route-level differences; alpha 0.05 after Holm within each family",
            "effect_sizes": "mean route-level difference with route-cluster bootstrap 95 % CI (B = 10,000) and town-cluster bootstrap 95 % CI; leave-one-town-out direction check reported"},
        "secondary_descriptive": ["per-tier results (curve, strong curve, junction, mild, straight)",
                                  "out-of-band curvature floor (clear-weather correctness on |heading| > 10 deg cells; pilot: 0-14 %)",
                                  "discriminative cells (in-band AND GT-B3 fails) - only %d evaluation routes have >= 10; descriptive" % int((ev.disc_cells_25 >= 10).sum()),
                                  "Q2 junction phantom outputs", "Q3 monitoring within fog x distance x band strata (exploratory; support >= 30/30)"],
        "gates": {
            "L-G0 freeze": "this file + code sha256 frozen before acquisition",
            "L-G1 stability screen": "done in r2 (pixel); result recorded",
            "L-G2 completeness": "every batch decoded, frame count and camera pose verified (< 1 cm)",
            "L-G3 per-route repeat stability": "session B at fog 0/60: pixel p95 <= 1e-3 AND per model label flips <= 1 % of eligible cells and <= 5 % of failure cells; failing route excluded by rule",
            "L-G4 inference reproducibility": "two passes byte-identical per model",
            "L-G5 model sanity": "PG6r criteria on calibration routes (clear, offset-free); a failing model is excluded from H-L1/H-L2",
            "L-G6 support": "confirmatory analysis only if >= %d primary routes from >= %d towns remain after L-G3" % (LANE_MIN_ROUTES, LANE_MIN_TOWNS),
            "L-G7 leakage": "monitor normalisation / thresholds from calibration routes' clear frames only"},
        "stopping_rules": ["L-G2 or L-G4 failure: stop, fix pipeline, never overwrite",
                           "> 25 % of routes fail L-G3: stop; all lane results descriptive",
                           "L-G6 not met: no confirmatory claim; descriptive report only",
                           "no interim looks at correctness before all renders and both inference passes complete"],
        "power_statement": "route-level sign-flip test with n = %d routes: smallest attainable one-sided p = 2^-%d; only consistent directions across routes can be confirmed; town-level uncertainty uses %d towns (wide intervals)" % (len(primary), len(primary), primary.town.nunique()),
        "budget": {"routes": n_lane, "renders": lane_frames, "storage_gb": round(lane_frames * MB_PER_PNG / 1024, 1),
                   "measured_s_per_frame_small_maps": spf_s, "gpu_hours": lane_gpu_h, "wall_hours_2_gpus": round(lane_gpu_h / 2, 1) if lane_gpu_h else None,
                   "cpu_inference": "3 models x 2 passes on CPU"},
    }
    # ------------------------------------------------------------ STOP
    E = pd.DataFrame(json.loads((C.AN2 / "stop_r2_encounters.json").read_text()))
    cnt = E[E.counts_as_encounter]
    lm = E[E.group == "LM"]
    lm_scr = lm[~lm["class"].isin(["PENDING"])]
    lm_rate = float(lm_scr.counts_as_encounter.mean()) if len(lm_scr) else None
    pool = plan["lm_pool"]
    remaining_lm = sum(v["independent_candidates_150m"] for v in pool.values()) - len(lm)
    checks["stop_no_pending"] = not (E["class"] == "PENDING").any()
    need_more = max(STOP_TARGET - len(cnt), 0)
    to_screen = int(min(np.ceil(need_more / lm_rate), STOP_MAX_SCREEN, remaining_lm)) if (lm_rate and need_more) else 0
    exp_n = len(cnt) + (int(np.floor(to_screen * lm_rate)) if lm_rate else 0)
    checks["stop_expected_n_ge_min_conf"] = exp_n >= STOP_MIN_CONF
    spf_l = (tm or {}).get("large_map_12_13", {}).get("s_per_frame_incl_warmup")
    acq_per_enc = STOP_POSES * (len(FOGS) + len(STOP_REPEAT_FOGS))
    n_large = int((cnt.town.isin(["Town12", "Town13"])).sum()) + (exp_n - len(cnt))
    n_small = exp_n - n_large
    lm_fog0_only = cnt[cnt.group == "LM"]
    rescreen_frames = int(len(lm_fog0_only)) * 20 * 2          # 20 poses x fog 60 x 2 sessions
    stop_frames = exp_n * acq_per_enc + to_screen * G1_FRAMES_PER_CANDIDATE + rescreen_frames
    stop_gpu_h = None
    if spf_s and spf_l:
        stop_gpu_h = round((n_small * acq_per_enc * spf_s + (n_large * acq_per_enc + to_screen * G1_FRAMES_PER_CANDIDATE + rescreen_frames) * spf_l) / 3600, 1)
    stop = {
        "name": "M1 v2.1-STOP (limited)", "status": "FROZEN" if freeze else "DRAFT", "utc": C.now(),
        "encounters_from_r2": cnt[["unit", "group", "town", "junction_id", "class"]].to_dict("records"),
        "expansion": {"pool": "Town12/Town13/Town15 independent junctions (>= 150 m apart) in the frozen seeded order of plan_r2.py, continuing after the r2 sample",
                      "screen": "STOP G1 (SG1g/SG1r every fog 0/60, SG1s, SG3, SG4a-d, SG5) before any detector run; first passing junctions are added until the target or the screening cap is reached",
                      "target_encounters": STOP_TARGET, "screening_cap": STOP_MAX_SCREEN, "measured_lm_pass_rate_r2": lm_rate,
                      "planned_screen": to_screen, "expected_encounters": exp_n,
                      "r2_lm_fog60_rescreen": {"units": list(lm_fog0_only.unit), "rule": "r2 large-map encounters were screened at fog 0 only; each must pass SG1r (and SG1g for PRIMARY) at fog 60 in fresh sessions A/B before the encounter list is frozen; a failure removes it (or demotes PRIMARY->ROI_ONLY if only SG1g fails) and the seeded expansion continues", "frames": rescreen_frames},
                      "encounter_list_freeze": "the final encounter list is frozen (sha256) after the re-screen and expansion and BEFORE any detector run"},
        "unit": "encounter (one approach per junction; adjacent frames, fog levels and repeated renders are never independent samples)",
        "acquisition": {"poses": f"{STOP_POSES} evenly spaced over eligible 8-60 m poses", "fogs": FOGS, "session_B_repeat_fogs": STOP_REPEAT_FOGS},
        "detectors": "YOLO26s and RF-DETR-L with thresholds frozen from the development route (original + fpb 0.05); HSV and template baselines; no retuning",
        "gt": "projected 3-D box of the ego-applicable sign (identity by trigger, SG4a); other STOP/sign boxes projected as ego-irrelevant signage",
        "hypotheses": {
            "H-S1": "per encounter, YOLO26s miss rate at 25-40 m (mean over fogs) < RF-DETR-L miss rate (development: 0.09 vs 0.24)",
            "H-S2 (2 tests)": "per encounter and detector, miss rate at 25-40 m at fog 60/75/90 > fog 0",
            "H-S3": "per PRIMARY encounter with >= 5 spurious frames: > 50 % of spurious boxes overlap projected ego-irrelevant signage (IoU >= 0.1)",
            "test": "exact two-sided sign (binomial) test over encounters; Holm across H-S1..H-S3 (4 tests); ROI_ONLY encounters enter H-S1/H-S2 only",
            "confirmatory_condition": f">= {STOP_MIN_CONF} encounters from >= 2 towns after SG2; otherwise all STOP results are descriptive per encounter"},
        "gates": {"SG1-SG5": plan["gates"], "SG2 (in acquisition, blind)": "per detector, fog and label: flips between sessions at the repeated fogs <= 1 (or <= 1 % if >= 100 poses); failing encounter excluded by rule (r1 rule)"},
        "stopping_rules": ["screen reaches the cap with < %d encounters: no confirmatory STOP claim" % STOP_MIN_CONF,
                           "> 25 % of encounters fail SG2: stop; descriptive only", "no detector output is inspected before the encounter list is frozen", "expected_encounters assumes the r2 large-map pass rate also holds at fog 60; if the fog-60 re-screen + expansion cannot reach %d within the cap, STOP is descriptive only" % STOP_MIN_CONF],
        "power_statement": "sign test with n encounters: two-sided p for n/n = 2^(1-n); n = 10 -> 10/10 p = 0.002, 9/10 p = 0.021, 8/10 p = 0.109 (not significant); n = 16 -> 13/16 p = 0.021",
        "domain_caveat": "large-map encounters (Town12/13/15) are a different asset set from the Town10HD development route; transfer is the question, not a nuisance",
        "budget": {"renders": stop_frames, "storage_gb": round(stop_frames * MB_PER_PNG / 1024, 1), "measured_s_per_frame": tm,
                   "gpu_hours": stop_gpu_h, "wall_hours_2_gpus": round(stop_gpu_h / 2, 1) if stop_gpu_h else None},
    }
    feas = {"utc": C.now(), "checks": checks, "lane_primary_routes": len(primary), "lane_towns": int(primary.town.nunique()),
            "stop_counting_now": int(len(cnt)), "stop_expected": exp_n, "timings": tm, "lane_budget": lane["budget"], "stop_budget": stop["budget"]}
    C.write_json(pdir / "feasibility.json", feas)
    C.log(feas)
    if not freeze:
        C.write_json(pdir / "draft_lane.json", lane); C.write_json(pdir / "draft_stop.json", stop)
        return
    for name, doc, keys in (("M1V2_1_LANE_PROTOCOL", lane, [k for k in checks if k.startswith("lane")]),
                            ("M1V2_1_STOP_PROTOCOL", stop, [k for k in checks if k.startswith("stop")])):
        if (pdir / f"{name}.json").exists():
            raise SystemExit(f"{name} already frozen")
        if not all(checks[k] for k in keys):
            doc["status"] = "NOT_FROZEN_FEASIBILITY_FAILED"; doc["failed_checks"] = [k for k in keys if not checks[k]]
            C.write_json(pdir / f"{name}.NOT_FROZEN.json", doc); continue
        doc["code_sha256"] = {p.name: C.sha(p) for p in sorted(Path(__file__).resolve().parent.glob("*.py"))}
        C.write_json(pdir / f"{name}.json", doc)
    C.write_json(pdir / "frozen_sha256.json", {p.name: C.sha(p) for p in sorted(pdir.glob("M1V2_1_*.json"))})


if __name__ == "__main__":
    main("--freeze" in sys.argv)
