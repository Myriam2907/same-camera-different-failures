"""One-off: freezes the STOP detector-stage analysis plan + code sha256 BEFORE any detector output exists. Refuses to overwrite."""
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path
REPO = Path.home() / "Do_with_collected_data/scdf"
OUT = REPO / "results_continuation/m1v2_1_stop_acq"; HERE = REPO / "continuation/m1v2_1_stop_acq"
p = OUT / "frozen/analysis_plan.json"; assert not p.exists()
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
plan = {"name": "M1 v2.1-STOP detector-stage analysis plan", "status": "FROZEN", "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
  "preregistration_note": "frozen before any detector-stage render was complete and before any detector was run on them; code smoke-tested on synthetic GT-derived boxes only",
  "protocol_sha256": sha(REPO / "results_continuation/m1v2_r2/protocols/M1V2_1_STOP_PROTOCOL.json"),
  "amendment_sha256": sha(OUT / "protocol/M1V2_1A_STOP_ACQ_AMENDMENT.json"),
  "acq_frames_sha256": sha(OUT / "frozen/acq_frames.csv"), "acq_other_signs_sha256": sha(OUT / "frozen/acq_other_signs.csv"),
  "implementation_choices": {
    "primary_operating_point": "fpb_0.05 (YOLO 0.034, RF-DETR 0.292): the operating point of the protocol's development figures (miss 25-40 m 0.09 vs 0.24; docs/monitoring_m0_design.md); 'original' (0.041 / 0.043) reported as secondary",
    "SG2_rule": "protocol text: flips <= 1 (or <= 1 % if >= 100 poses) per encounter x detector (YOLO, RF-DETR) x fog (0, 60) x op (both) x label (miss, spur); r1 code variant g1_ok (0 flips if < 100 poses) reported as sensitivity only",
    "SG2_detectors": "YOLO26s and RF-DETR-L (as in r1); HSV flips reported descriptively",
    "H-S1_H-S2_rate": "per encounter: per-fog miss rate over poses at 25-40 m (frozen GT distance), session A; H-S1 mean over 7 fogs; H-S2 mean over fogs 60/75/90 vs fog 0",
    "H-S3": "PRIMARY encounters after SG2; YOLO + RF-DETR spurious boxes pooled, session A, all fogs; qualifies with >= 5 spurious detector-frames; share of spurious boxes with IoU >= 0.1 to a projected ego-irrelevant sign; test share > 0.5",
    "tests": "exact two-sided binomial sign tests, ties dropped; Holm across the tests run (<= 4)",
    "template_baseline": "not run: frozen template image (results/sign_template_iou/stop_template.png) is a Git-LFS pointer on the server and locally; needs user approval to fetch",
    "effect_sizes": "encounter bootstrap 95 % CI of mean difference, B = 10,000, seed 20261121"},
  "code_sha256": {"analyze_stop_v21a.py": sha(HERE / "analyze_stop_v21a.py")}, "inference_code_sha256": {"infer_stop_v21a.py": sha(HERE / "infer_stop_v21a.py")}}
p.write_text(json.dumps(plan, indent=1)); print(sha(p), plan["code_sha256"])
