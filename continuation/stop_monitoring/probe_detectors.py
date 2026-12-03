"""Feasibility probe (read-only): can YOLO26s / RF-DETR-L be re-run to reproduce saved raw boxes, and where are
class logits and backbone features? Env scdf-det. Usage: python probe_detectors.py <device>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path.home() / "Do_with_collected_data/scdf"
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
img = REPO / "data/recordings/stop3_fog_30_drift_0p75_trial_1/frames/0100.png"


def match(new, saved):
    """greedy IoU match of re-run boxes to saved boxes"""
    out = []
    for _, s in saved.iterrows():
        best = None
        for n in new:
            b = n[0]
            ix = max(0, min(b[2], s.x2) - max(b[0], s.x1)); iy = max(0, min(b[3], s.y2) - max(b[1], s.y1))
            inter = ix * iy; u = (b[2] - b[0]) * (b[3] - b[1]) + (s.x2 - s.x1) * (s.y2 - s.y1) - inter
            iou = inter / u if u else 0
            if best is None or iou > best[0]:
                best = (iou, abs(n[1] - s.confidence))
        out.append(best or (0, 1))
    return out


# ---------------- YOLO26s
from ultralytics import YOLO
m = YOLO(str(REPO / "yolo26s.pt"))
print("YOLO names[11] =", m.names[11], "| task", m.task)
head = m.model.model[-1]
print("YOLO head:", type(head).__name__, "end2end:", getattr(head, "end2end", None), "nc:", head.nc,
      "children:", [n for n, _ in head.named_children()][:12])
print("YOLO layer types:", [type(l).__name__ for l in m.model.model][:30])
r = m.predict(source=str(img), imgsz=1280, conf=0.001, iou=0.7, classes=[11], max_det=50, device=dev, verbose=False)[0]
new = [(b.tolist(), float(c)) for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]
sv = pd.read_csv(REPO / "results/final/stop_yolo/fog30_trial_1_raw_boxes.csv").query("sample_id == 100")
mt = match(new, sv)
print(f"YOLO frame fog30 t1 s100: rerun {len(new)} boxes, saved {len(sv)}; matched IoU>0.99 & |dconf|<1e-3: "
      f"{sum(1 for i, d in mt if i > 0.99 and d < 1e-3)}/{len(sv)}; worst {min(mt) if mt else None}")

# ---------------- RF-DETR-L
import rfdetr
from rfdetr import RFDETRLarge
print("rfdetr version:", getattr(rfdetr, "__version__", None))
d = RFDETRLarge(resolution=704)
from PIL import Image
det = d.predict(Image.open(img).convert("RGB"), threshold=0.001)
names = det.data.get("class_name") if isinstance(det.data, dict) else None
keep = [i for i in range(len(det)) if (names[i] if names is not None else "") == "stop sign"]
new = [(det.xyxy[i].tolist(), float(det.confidence[i])) for i in keep]
sv = pd.read_csv(REPO / "results/final/stop_rfdetr/fog30_trial_1_raw_boxes.csv").query("sample_id == 100")
mt = match(new, sv)
print(f"RF-DETR frame fog30 t1 s100: rerun {len(new)} stop boxes, saved {len(sv)}; matched IoU>0.99 & |dconf|<1e-3: "
      f"{sum(1 for i, dd in mt if i > 0.99 and dd < 1e-3)}/{len(sv)}; worst {min(mt) if mt else None}")
core = d.model.model if hasattr(d.model, "model") else d.model
print("RF-DETR core:", type(core).__name__, "children:", [n for n, _ in core.named_children()][:12])
