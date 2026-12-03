"""M1 v2.1-STOP detector inference (CPU, env scdf-det) on the v2.1a-S acquisition renders (read-only).
Detectors with the ORIGINAL inference settings (identical to continuation/m1v2/infer_stop.py): YOLO26s (imgsz 1280,
conf 0.001, iou 0.7, class 11, max_det 50) and RF-DETR-L (resolution 704, threshold 0.001), all STOP boxes saved;
operating thresholds are applied later in the analysis (frozen: server_v2 operating_points.csv). HSV baseline: the frozen
runtime detector sign/hsv_stop.detect_stop_sign (highest-scoring candidate; no threshold), box + score saved.
(Template baseline: frozen template image is a Git-LFS pointer on the server -> not run; see report.)
Writes results_continuation/m1v2_1_stop_acq/inference/stop_<det>_pass<k>.csv (atomic; existing -> skip).
Usage: python infer_stop_v21a.py {yolo,rfdetr,hsv} <pass>"""
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path.home() / "Do_with_collected_data/scdf"
OUT = REPO / "results_continuation/m1v2_1_stop_acq"
FOGS = [0, 15, 30, 45, 60, 75, 90]
REPEAT = [0, 60]


def log(*a):
    print(f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}]", *a, flush=True)


def main(det, k):
    out = OUT / "inference" / f"stop_{det}_pass{k}.csv"
    if out.exists():
        log("exists", out); return
    F = pd.read_csv(OUT / "frozen/acq_frames.csv")
    if det == "yolo":
        from ultralytics import YOLO
        m = YOLO(str(REPO / "yolo26s.pt"))

        def run(p):
            r = m.predict(source=str(p), imgsz=1280, conf=0.001, iou=0.7, classes=[11], max_det=50, device="cpu", verbose=False)[0]
            return [(b.tolist(), float(c)) for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())] if r.boxes is not None else []
    elif det == "rfdetr":
        from PIL import Image
        from rfdetr import RFDETRLarge
        m = RFDETRLarge(resolution=704)

        def run(p):
            d = m.predict(Image.open(p).convert("RGB"), threshold=0.001)
            nm = d.data["class_name"]
            return [(d.xyxy[i].tolist(), float(d.confidence[i])) for i in range(len(d)) if nm[i] == "stop sign"]
    elif det == "hsv":
        import cv2
        sys.path.insert(0, str(REPO / "sign"))
        import hsv_stop as HS

        def run(p):
            best, _, _ = HS.detect_stop_sign(cv2.imread(str(p)))
            b = HS.candidate_box(best)
            return [(list(b), float(best["score"]))] if b is not None else []
    else:
        raise SystemExit(f"unknown detector {det}")
    rows, t0, n = [], time.time(), 0
    for unit, g in F.groupby("unit"):
        poses = sorted(g.pose.astype(int))
        for fog in FOGS:
            for ses in (["A", "B"] if fog in REPEAT else ["A"]):
                d = OUT / "renders" / unit / f"fog{fog:02d}" / f"session_{ses}"
                if not (d / "DONE").exists():
                    raise SystemExit(f"missing batch {d}")
                for pose in poses:
                    p = d / f"{pose:03d}.png"
                    for b, c in run(p):
                        rows.append({"detector": det, "unit": unit, "fog": fog, "session": ses, "pose": pose,
                                     "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3], "confidence": c})
                    n += 1
        log(f"{det} pass {k}: {unit} done ({n} frames)")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp"); pd.DataFrame(rows, columns=["detector", "unit", "fog", "session", "pose", "x1", "y1", "x2", "y2", "confidence"]).to_csv(tmp, index=False); tmp.rename(out)
    log(f"{det} pass {k}: {n} frames, {(time.time() - t0) / max(n, 1):.3f} s/frame")


if __name__ == "__main__":
    import torch
    torch.set_num_threads(16)
    main(sys.argv[1], sys.argv[2])
