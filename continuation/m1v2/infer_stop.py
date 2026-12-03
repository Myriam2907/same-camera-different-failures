"""M1 v2 pilot STOP inference (CPU, env scdf-det) with the ORIGINAL inference settings; saves all STOP boxes.
Usage: python infer_stop.py {yolo,rfdetr} <pass>"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m1v2_common as CM  # noqa: E402


def main(det, k):
    out = CM.OUT / "inference" / f"stop_{det}_pass{k}.csv"
    if out.exists():
        CM.log("exists", out); return
    from PIL import Image
    if det == "yolo":
        from ultralytics import YOLO
        m = YOLO(str(CM.REPO / "yolo26s.pt"))

        def run(p):
            r = m.predict(source=str(p), imgsz=1280, conf=0.001, iou=0.7, classes=[11], max_det=50, device="cpu", verbose=False)[0]
            return [(b.tolist(), float(c)) for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())] if r.boxes is not None else []
    else:
        from rfdetr import RFDETRLarge
        m = RFDETRLarge(resolution=704)

        def run(p):
            d = m.predict(Image.open(p).convert("RGB"), threshold=0.001)
            nm = d.data["class_name"]
            return [(d.xyxy[i].tolist(), float(d.confidence[i])) for i in range(len(d)) if nm[i] == "stop sign"]
    rows, t0, n = [], time.time(), 0
    for d in sorted((CM.RENDERS / "stop").glob("*/fog*/session_*")):
        if not CM.done(d):
            continue
        unit, fog, ses = d.parent.parent.name, int(d.parent.name[3:]), d.name[-1]
        for p in sorted(d.glob("*.png")):
            for b, c in run(p):
                rows.append({"detector": det, "unit": unit, "fog": fog, "session": ses, "pose": int(p.stem),
                             "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3], "confidence": c})
            n += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp"); pd.DataFrame(rows).to_csv(tmp, index=False); tmp.rename(out)
    CM.log(f"{det} pass {k}: {n} frames, {(time.time() - t0) / max(n, 1):.3f} s/frame")


if __name__ == "__main__":
    import torch
    torch.set_num_threads(16)
    main(sys.argv[1], sys.argv[2])
