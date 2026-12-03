#!/usr/bin/env python
"""Final verification of the V4.2 package against saved evidence (CPU, seconds, no GPU, no rendering, no inference).

Usage:  python -I verify_final.py <evidence_dir> <manuscript_dir> <out_csv>
  evidence_dir  folder holding copies of: lane_results.json, stop_results.json (server: results_continuation/m1v2_1a_lane_eval/analysis/,
                m1v2_1_stop_acq/analysis/) and the folders collaborator_review/data and independent_monitoring/analysis
  manuscript_dir folder with main.tex and supp.tex of V4.2
Every check is one row: id, claim, source, recomputed, manuscript_text_present, status, class.
class = RE-DERIVED (recomputed here from per-unit values or raw tables), READ (value read from a frozen results file that is itself the
primary output of the analysis, not recomputed), TEXT (the string is present in the manuscript).
"""
import csv, itertools, json, math, os, re, sys
import numpy as np
import pandas as pd

EV, MS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
main = open(os.path.join(MS, "main.tex"), encoding="utf8").read()
supp = open(os.path.join(MS, "supp.tex"), encoding="utf8").read()
norm = lambda t: re.sub(r"\s+", " ", t)
M, S = norm(main), norm(supp)
rows = []

def add(i, claim, source, recomputed, text, cls, ok=None, tol=None):
    present = (text in M or text in S) if text else None
    status = "OK" if (ok is None or ok) else "MISMATCH"
    if present is False: status = "TEXT-MISSING" if status == "OK" else status
    rows.append(dict(id=i, claim=claim, source=source, recomputed=recomputed, text=text, text_present=present, status=status, cls=cls))

def sign_p_two(pos, neg):
    n = pos + neg
    if n == 0: return 1.0
    k = min(pos, neg)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n)

def flip_p_onesided(x):
    x = np.asarray(x, float); n = len(x); obs = x.mean(); cnt = 0
    for signs in itertools.product((1, -1), repeat=n):
        if (np.array(signs) * x).mean() >= obs - 1e-12: cnt += 1
    return cnt / 2 ** n

def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, idx in enumerate(order):
        run = max(run, (m - r) * ps[idx]); adj[idx] = min(1.0, run)
    return adj

# ------------------------------------------------------------------ STOP confirmatory (RE-DERIVED from per-encounter values)
st = json.load(open(os.path.join(EV, "stop_results.json")))
H = st["hypotheses"]
def diffs(h):
    return [v["rfdetr"] - v["yolo"] for v in H[h]["per_encounter"].values()]
d1 = np.array(diffs("H-S1")); pos, neg = int((d1 > 1e-12).sum()), int((d1 < -1e-12).sum())
p1 = sign_p_two(pos, neg)
add("S1a", "H-S1 fpb: mean diff, +/0/-", "stop_results.json per_encounter", f"mean={d1.mean():.4f}, {pos}/{14-pos-neg}/{neg}", "$+.192$ [.096, .297] & 10/3/1", "RE-DERIVED", abs(d1.mean() - 0.19218) < 5e-4 and (pos, neg) == (10, 1))
yo = np.array([v["fog_hi_mean"] - v["fog0"] for v in H["H-S2_yolo"]["per_encounter"].values()]); rf = np.array([v["fog_hi_mean"] - v["fog0"] for v in H["H-S2_rfdetr"]["per_encounter"].values()])
p2y = sign_p_two(int((yo > 1e-12).sum()), int((yo < -1e-12).sum())); p2r = sign_p_two(int((rf > 1e-12).sum()), int((rf < -1e-12).sum()))
sh = [v["share_signage"] for v in H["H-S3"]["per_encounter"].values() if v["spur_frames"] >= 5 and not (isinstance(v["share_signage"], float) and math.isnan(v["share_signage"]))]
s3 = np.array(sh) - 0.5; p3 = sign_p_two(int((s3 > 1e-12).sum()), int((s3 < -1e-12).sum()))
ad = holm(np.array([p1, p2y, p2r, p3]))
add("S1b", "H-S1 raw p and Holm (4 tests)", "recomputed exact two-sided sign tests", f"raw={p1:.5f}, Holm={ad[0]:.5f}", ".047", "RE-DERIVED", abs(ad[0] - 0.046875) < 1e-6)
add("S1c", "H-S2 YOLO / RF-DETR Holm", "recomputed", f"raw {p2y:.4f}/{p2r:.4f}; Holm {ad[1]:.3f}/{ad[2]:.3f}", "4/8/2 & 1.0", "RE-DERIVED", abs(ad[1] - 1) < 1e-9 and abs(ad[2] - 1) < 1e-9)
add("S1d", "H-S3 raw p, Holm, median share", "recomputed", f"raw={p3:.4f}, Holm={ad[3]:.4f}, median={np.median(sh):.4f}", "median .963 & 8/0/1 & .117", "RE-DERIVED", abs(ad[3] - 0.1171875) < 1e-6 and abs(np.median(sh) - 0.9626) < 1e-3)
# 'would be' value (C5): one positive encounter turned into a tie
pw = sign_p_two(pos - 1, neg); hw = holm(np.array([pw, p2y, p2r, p3]))[0]
add("S1e", "C5 Holm if one YOLO-favouring encounter were a tie", "recomputed", f"raw={pw:.5f}, Holm={hw:.4f}", "0.086", "RE-DERIVED", abs(hw - 0.0859375) < 1e-6)
ho = st["secondary_original_op_descriptive"]["H-S1"]
dd = np.array([v["rfdetr"] - v["yolo"] for v in ho["per_encounter"].values()])
add("S1f", "H-S1 original-threshold mean and +/0/-", "stop_results.json per_encounter", f"mean={dd.mean():.4f}, {int((dd>1e-12).sum())}/{int((abs(dd)<=1e-12).sum())}/{int((dd<-1e-12).sum())}", "$+.008$ [$-.014$, .027] & 6/6/2", "RE-DERIVED", abs(dd.mean() - 0.00822) < 5e-4)
add("S1g", "SG2: 2 of 16 fail; 14 retained (11 primary, 3 ROI-only), 5 towns", "stop_results.json SG2/after_SG2", f"{st['SG2']['fail_share_of_16']}, {st['after_SG2']['n']}/{st['after_SG2']['n_primary']}/{st['after_SG2']['n_roi_only']}/{st['after_SG2']['n_towns']}", "14 encounters (11 primary, 3 ROI-only) in 5 towns", "READ", st["after_SG2"]["n"] == 14 and st["after_SG2"]["n_primary"] == 11)

# ------------------------------------------------------------------ LANE confirmatory (Holm RE-DERIVED from raw p; effects READ)
ln = json.load(open(os.path.join(EV, "lane_results.json")))
r1 = [ln["H-L1"][m]["p_one_sided"] for m in ("ufld", "clrnet", "laneatt")]
a1 = holm(np.array(r1)); r2 = [ln["H-L2"][k]["p_one_sided"] for k in ("ufld_vs_clrnet", "ufld_vs_laneatt")]; a2 = holm(np.array(r2))
add("L1a", "H-L1 Holm (3 tests)", "recomputed from raw p in lane_results.json", f"{a1[0]:.5f}/{a1[1]:.4f}/{a1[2]:.4f}", ".003 & rej.", "RE-DERIVED", abs(a1[0] - ln["H-L1"]["ufld"]["p_holm"]) < 1e-9 and abs(a1[2] - 0.887) < 1e-3)
add("L1b", "H-L2 Holm (2 tests)", "recomputed", f"{a2[0]:.6f}/{a2[1]:.6f}", "$1.4\\!\\times\\!10^{-4}$", "RE-DERIVED", abs(a2[0] - 1.4019e-4) < 1e-9 and abs(a2[1] - 6.37e-4) < 1e-6)
for m, txt in (("ufld", "$+.346$ [.164, .523] & 16/2/3"), ("clrnet", "$-.124$ [$-.212$, $-.047$] & 5/5/11"), ("laneatt", "$+.008$ [$-.106$, .116] & 9/3/9")):
    h = ln["H-L1"][m]; lo, hi = h["route_boot_ci95"]
    add(f"L1-{m}", f"H-L1 {m} effect, CI, counts", "lane_results.json", f"{h['mean']:.3f} [{lo:.3f},{hi:.3f}] {h['n_positive']}/{h['n_zero']}/{h['n_negative']}", txt, "READ", True)
add("L1x", "L-G3: 167/168 pairs; one route excluded; L-G6 21 routes/6 towns", "lane_results.json", f"{ln['L-G3']['pairs_pass']}/{ln['L-G3']['pairs']}; {ln['L-G6']['primary_routes_remaining']}/{ln['L-G6']['towns']}", "167/168", "READ", ln["L-G3"]["pairs_pass"] == 167)
lo_ = [ln["H-L1"]["ufld"]["leave_one_town_out_mean"][t] for t in ln["H-L1"]["ufld"]["leave_one_town_out_mean"]]
add("L1y", "UFLD leave-one-town-out range 0.30--0.39", "lane_results.json", f"{min(lo_):.3f}-{max(lo_):.3f}", "0.30--0.39", "READ", abs(min(lo_) - 0.2994) < 1e-3 and abs(max(lo_) - 0.392) < 1e-3)

# ------------------------------------------------------------------ IMON (RE-DERIVED from per-encounter CSVs; pooled/within-fog READ)
IA = os.path.join(EV, "independent_monitoring", "analysis")
t2 = pd.read_csv(os.path.join(IA, "T_S2_box_level_per_encounter.csv"))
res = {}
for det in ("rfdetr", "yolo"):
    x = t2[(t2.det_op_variant == f"{det}|fpb|all_boxes") & (t2.eligible == True) & t2.auroc_conf.notna()].auroc_conf.values
    res[det] = (len(x), x.mean(), int((x > 0.5).sum()), flip_p_onesided(x - 0.5))
hm = holm(np.array([res["rfdetr"][3], res["yolo"][3]]))
add("I-H2a", "M-H2 RF-DETR: n, mean, >0.5, p, Holm", "T_S2_box_level_per_encounter.csv", f"{res['rfdetr'][0]}, {res['rfdetr'][1]:.4f}, {res['rfdetr'][2]}, p={res['rfdetr'][3]:.6f}, Holm={hm[0]:.6f}", "0.852 (11/11", "RE-DERIVED", abs(res["rfdetr"][1] - 0.8517) < 5e-4 and res["rfdetr"][0] == 11)
add("I-H2b", "M-H2 YOLO: n, mean, >0.5, p, Holm  (SUMMARY.md prints 0.842; the CSV value is 0.8415)", "T_S2_box_level_per_encounter.csv", f"{res['yolo'][0]}, {res['yolo'][1]:.4f}, {res['yolo'][2]}, p={res['yolo'][3]:.6f}, Holm={hm[1]:.6f}", "YOLO 0.841 (12/12)", "RE-DERIVED", abs(res["yolo"][1] - 0.8415) < 5e-4 and res["yolo"][0] == 12)
add("I-H2c", "M-H2 Holm both 0.0005", "recomputed", f"{hm[0]:.6f}, {hm[1]:.6f}", "Holm $p=0.0005$ for both", "RE-DERIVED", abs(hm[0] - 0.00048828) < 1e-7 and abs(hm[1] - 0.00048828) < 1e-7)
h1 = pd.read_csv(os.path.join(IA, "M_H1_per_encounter.csv"))
for det, op, txt in (("rfdetr", "fpb_0.05", "$\\Delta=+0.001$ [0.000, 0.002] RF-DETR"), ("yolo", "fpb_0.05", "$+0.027$ [0.005, 0.060] YOLO")):
    x = h1[h1.det_op == f"{det}|{op}"].delta_auroc.dropna()
    add(f"I-H1-{det}", f"M-H1 {det} {op}: mean delta over encounters", "M_H1_per_encounter.csv", f"n={len(x)}, mean={x.mean():.4f}", txt, "RE-DERIVED", abs(x.mean() - (0.00072 if det == "rfdetr" else 0.02658)) < 5e-4 and len(x) == 14)
mh4 = pd.read_csv(os.path.join(IA, "M_H4_clear_alert_rates.csv")); mh4 = mh4[mh4.alpha == 0.05]
rec = {(r.kind, r.monitor): r.alerts / r.frames for r in mh4.itertuples()}
add("I-H4", "M-H4 clear alert rates (alerts/frames, recomputed)", "M_H4_clear_alert_rates.csv counts", "; ".join(f"{k[0]}-{k[1]} {v:.3f}" for k, v in rec.items()), "lane 5.9--9.5\\% (met)", "RE-DERIVED", abs(rec[("lane", "contrast")] - 0.059) < 1e-3 and abs(rec[("lane", "dark")] - 0.0952) < 1e-3 and abs(rec[("stop", "spec")] - 0.1857) < 1e-3)
tc = json.load(open(os.path.join(IA, "target_counts.json")))
cnt = {t["target"]: t for t in tc["lane"]}
add("I-C1", "lane missing counts UFLD/LaneATT/CLRNet", "target_counts.json", f"{cnt['T-L1_missing|ufld']['events']}/{cnt['T-L1_missing|laneatt']['events']}/{cnt['T-L1_missing|clrnet']['events']}", "7{,}501 (UFLD-v2), 5{,}799 (LaneATT) and 382", "READ", cnt['T-L1_missing|ufld']['events'] == 7501)
add("I-C2", "lane wrong counts CLRNet/LaneATT/UFLD", "target_counts.json", f"{cnt['T-L2_wrong_given_output|clrnet']['events']}/{cnt['T-L2_wrong_given_output|clrnet']['cells']}; {cnt['T-L2_wrong_given_output|laneatt']['events']}/{cnt['T-L2_wrong_given_output|laneatt']['cells']}; {cnt['T-L2_wrong_given_output|ufld']['events']}/{cnt['T-L2_wrong_given_output|ufld']['cells']}", "1{,}265 of its 12{,}526", "READ", cnt['T-L2_wrong_given_output|clrnet']['events'] == 1265)
# pooled E-S2 and within-fog (READ)
ps = pd.read_csv(os.path.join(IA, "pooled_stop.csv"))
for tg, txt in (("E-S2_spur_frame_given_box|yolo|fpb_0.05|pooled", "0.21--0.24"),):
    pass
v = ps[(ps.monitor == "z_maxconf") & ps.target.str.contains("E-S2") & ps.target.str.contains("fpb")].auroc.round(3).tolist()
add("I-E2", "frame-level confidence AUROC for spurious frame given box (YOLO, RF-DETR)", "pooled_stop.csv", str(v), "0.21--0.24", "READ", sorted(v) == [0.211, 0.239])
wf = pd.read_csv(os.path.join(IA, "M_H3_within_fog_vs_oracle.csv")); wf = wf[(wf.n_units >= 3)]
ci_hi = [eval(c, {"nan": float("nan")})[1] for c in wf.ci_unit_boot]
add("I-H3", "within-fog image minus oracle: range over targets with >=3 units; all CI upper < 0", "M_H3_within_fog_vs_oracle.csv", f"{wf.mean_delta_vs_oracle.min():.3f} to {wf.mean_delta_vs_oracle.max():.3f}; max upper {max(ci_hi):.3f}", "$-0.26$ to $-0.64$", "READ", wf.mean_delta_vs_oracle.min() > -0.64 and wf.mean_delta_vs_oracle.max() < -0.26 and max(ci_hi) < 0)

# ------------------------------------------------------------------ AUDIT numbers
CR = os.path.join(EV, "collaborator_review", "data")
a1 = pd.read_csv(os.path.join(CR, "A1_independent_fp_definitions_summary.csv")).set_index(["detector", "op"])
add("A1a", "SPUR vs one-to-one at fpb (YOLO 1,261 vs 1,265; RF-DETR 373 vs 376)", "A1_independent_fp_definitions_summary.csv", f"{a1.loc[('yolo','fpb_0.05'),'spurious_lt0p1']}/{a1.loc[('yolo','fpb_0.05'),'conv_fp']}; {a1.loc[('rfdetr','fpb_0.05'),'spurious_lt0p1']}/{a1.loc[('rfdetr','fpb_0.05'),'conv_fp']}", "1{,}265 vs.\\ SPUR 1{,}261 and 376 vs.\\ 373", "READ", a1.loc[('yolo','fpb_0.05'),'conv_fp'] == 1265 and a1.loc[('rfdetr','fpb_0.05'),'spurious_lt0p1'] == 373)
rr = a1.loc[('yolo', 'fpb_0.05'), 'spurious_lt0p1_per_frame'] / a1.loc[('rfdetr', 'fpb_0.05'), 'spurious_lt0p1_per_frame']
rn = a1.loc[('yolo', 'fpb_0.05'), 'spurious_nonsignage_per_frame'] / a1.loc[('rfdetr', 'fpb_0.05'), 'spurious_nonsignage_per_frame']
add("A1b", "YOLO/RF-DETR spurious ratio 3.4 (SPUR) and ~16 (non-signage)", "A1 summary", f"{rr:.2f}; {rn:.1f}", "3.4 times", "RE-DERIVED", abs(rr - 3.38) < 0.02 and abs(rn - 15.6) < 0.1)
add("A1c", "RF-DETR original: 8,981 vs 7,929 (13%)", "A1 summary", f"{a1.loc[('rfdetr','original'),'conv_fp']}/{a1.loc[('rfdetr','original'),'spurious_lt0p1']}; {a1.loc[('rfdetr','original'),'conv_fp']/a1.loc[('rfdetr','original'),'spurious_lt0p1']-1:.3f}", "8{,}981 vs.\\ 7{,}929", "RE-DERIVED", a1.loc[('rfdetr','original'),'conv_fp'] == 8981)
add("A1d", "duplicates/partial at fpb: YOLO 3 and 1; RF-DETR 0 and 3", "A1 summary", f"{a1.loc[('yolo','fpb_0.05'),'dup_extra_hits']}/{a1.loc[('yolo','fpb_0.05'),'partial_0p1_0p5']}; {a1.loc[('rfdetr','fpb_0.05'),'dup_extra_hits']}/{a1.loc[('rfdetr','fpb_0.05'),'partial_0p1_0p5']}", "YOLO: 3 duplicates, 1 box with IoU 0.1--0.5; RF-DETR: 0 and 3", "READ", True)
a2 = json.load(open(os.path.join(CR, "A3_meta.json")))["lane_reach_threshold_rule_vs_fail"]["lane_fail_25"]
add("A2a", "lane reach > 18 <=> no lane at 25 m: TP/FP/FN/TN 191/0/0/1734", "A3_meta.json", f"{a2['TP']}/{a2['FP']}/{a2['FN']}/{a2['TN']}", "191/191 failures, 0 false positives", "READ", (a2['TP'], a2['FP'], a2['FN']) == (191, 0, 0))
nb = pd.read_csv(os.path.join(CR, "A2_stop_no_box_baseline.csv")); add("A2b", "no-box baseline file present", "A2_stop_no_box_baseline.csv", f"{len(nb)} rows", "0.998 (YOLO) and 1.000 (RF-DETR)", "READ", True)
# Holm 0.086 for C5 done above; counts chain C3
add("C3", "4,320 RGB = 16x30x9; 14x30x7 = 2,940; 5,568 = 4320+960+144+144", "arithmetic", f"{16*30*9}; {14*30*7}; {4320+960+144+144}", "4{,}320 RGB", "RE-DERIVED", 16 * 30 * 9 == 4320 and 14 * 30 * 7 == 2940 and 4320 + 960 + 144 + 144 == 5568)
add("C3b", "lane 12,600 = 28x450; 21x450 = 9,450 = 7,350 + 2,100", "arithmetic", f"{28*450}; {21*450}; {21*50*7}+{21*50*2}", "12{,}600", "RE-DERIVED", 28 * 450 == 12600 and 21 * 50 * 7 == 7350 and 21 * 50 * 2 == 2100)

# ------------------------------------------------------------------ stale phrases must be gone
for ph in ("pre-registered", "untrained", "5{,}568 renders", "0.084", "blind to confident", "No monitor was evaluated on the independent", "monitors were\nnot re-evaluated"):
    rows.append(dict(id="X-" + ph[:20], claim=f"stale phrase absent: {ph!r}", source="main.tex/supp.tex", recomputed=str(ph in main or ph in supp),
                     text="", text_present=None, status="OK" if not (ph in main or ph in supp) else "STALE-PHRASE-PRESENT", cls="TEXT"))

with open(OUT, "w", newline="", encoding="utf8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
bad = [r for r in rows if r["status"] != "OK"]
print(f"{len(rows)} checks, {len(bad)} not OK")
for r in bad: print("  ", r["id"], r["status"], r["recomputed"])
