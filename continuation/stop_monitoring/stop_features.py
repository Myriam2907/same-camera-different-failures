"""POST-HOC (plan §7): re-run YOLO26s / RF-DETR-L on the M0 frame set (35 recordings x samples 51-137) with the
ORIGINAL inference settings, recording (a) the STOP boxes (to verify reproduction of the frozen raw boxes/labels),
(b) the class logits of the top STOP-scoring anchor/query, (c) a global-average-pooled backbone feature.
No model is modified or retrained. Env scdf-det. CPU by default.
Usage: python stop_features.py {yolo,rfdetr} [device]
Outputs: results_continuation/stop_monitoring/features_<det>/ (per_frame.csv, boxes.csv, features.npy, meta.json)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path.home() / "Do_with_collected_data/scdf"
OUT = REPO / "results_continuation/stop_monitoring"
SEVS = [0, 15, 30, 45, 60, 75, 90]
FRAMES = [(s, t, sid) for s in SEVS for t in range(1, 6) for sid in range(51, 138)]


def frame_path(s, t, sid):
    d = f"stop3_clear_0_drift_0p75_trial_{t}" if s == 0 else f"stop3_fog_{s}_drift_0p75_trial_{t}"
    return REPO / f"data/recordings/{d}/frames/{sid:04d}.png"


def gap_last4d(obj):
    """global average pool of the last 4-D tensor found in a (nested) module output"""
    found = []

    def walk(o):
        if torch.is_tensor(o) and o.dim() == 4:
            found.append(o)
        elif isinstance(o, (list, tuple)):
            for x in o:
                walk(x)
        elif isinstance(o, dict):
            for x in o.values():
                walk(x)
        elif hasattr(o, "tensors") and torch.is_tensor(o.tensors):   # NestedTensor
            walk(o.tensors)
    walk(obj)
    return found[-1].float().mean(dim=(2, 3))[0].cpu().numpy() if found else None


def run_yolo(dev):
    from ultralytics import YOLO
    m = YOLO(str(REPO / "yolo26s.pt"))
    args = dict(imgsz=1280, conf=0.001, iou=0.7, classes=[11], max_det=50, device=dev, verbose=False)   # sign/yolo_stop.py
    m.predict(source=str(frame_path(0, 1, 51)), **args)          # first call builds/fuses the predictor model
    net = m.predictor.model.model                                 # the module actually used by predict
    head = net.model[-1]
    cap = {}
    net.model[10].register_forward_hook(lambda mod, i, o: cap.__setitem__("feat", o))              # C2PSA = end of backbone
    for k, conv in enumerate(head.cv3):
        conv.register_forward_hook(lambda mod, i, o, k=k: cap.__setitem__(f"cls{k}", o))           # class logits per scale
    rows, boxes, feats = [], [], []
    for s, t, sid in FRAMES:
        cap.clear()
        r = m.predict(source=str(frame_path(s, t, sid)), **args)[0]
        L = torch.cat([cap[f"cls{k}"][0].flatten(1).T for k in range(len(head.cv3))]).float()     # (anchors, 80)
        q = int(torch.argmax(L[:, 11]))
        conf = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros(0)
        rows.append({"severity": s, "trial": t, "sample_id": sid, "top_stop_logit": float(L[q, 11]),
                     "top_stop_sigmoid": float(torch.sigmoid(L[q, 11])), "max_box_conf": float(conf.max()) if len(conf) else 0.0,
                     "neg_energy_top": float(torch.logsumexp(L[q], 0)), "n_boxes": int(len(conf))})
        for b, c in zip(r.boxes.xyxy.cpu().numpy() if len(conf) else [], conf):
            boxes.append({"severity": s, "trial": t, "sample_id": sid, "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3], "confidence": float(c)})
        feats.append(cap["feat"][0].float().mean(dim=(1, 2)).cpu().numpy())
    return rows, boxes, feats, {"model": "yolo26s.pt", "feature": "C2PSA (layer 10) GAP", "logits": "Detect.cv3 per-scale class logits",
                                "stop_class_index": 11, "predict_args": args}


def run_rfdetr(dev):
    from PIL import Image
    from rfdetr import RFDETRLarge
    d = RFDETRLarge(resolution=704)                               # weights rf-detr-large-2026.pth (MD5-validated by rfdetr)
    core = d.model.model
    cap = {}
    core.backbone.register_forward_hook(lambda mod, i, o: cap.__setitem__("feat", o))
    core.register_forward_hook(lambda mod, i, o: cap.__setitem__("out", o))
    rows, boxes, feats = [], [], []
    stop_idx = None
    for s, t, sid in FRAMES:
        cap.clear()
        det = d.predict(Image.open(frame_path(s, t, sid)).convert("RGB"), threshold=0.001)
        out = cap["out"]
        L = (out["pred_logits"] if isinstance(out, dict) else out[0])[0].float()                   # (queries, classes)
        nm = det.data["class_name"]
        st = [i for i in range(len(det)) if nm[i] == "stop sign"]
        if stop_idx is None:                                                                         # resolve the logit column once
            cid = int(det.class_id[st[0]]) if st else 13
            stop_idx = cid if cid < L.shape[1] else 13
        q = int(torch.argmax(L[:, stop_idx]))
        conf = np.array([float(det.confidence[i]) for i in st])
        rows.append({"severity": s, "trial": t, "sample_id": sid, "top_stop_logit": float(L[q, stop_idx]),
                     "top_stop_sigmoid": float(torch.sigmoid(L[q, stop_idx])), "max_box_conf": float(conf.max()) if len(conf) else 0.0,
                     "neg_energy_top": float(torch.logsumexp(L[q], 0)), "n_boxes": int(len(conf))})
        for i in st:
            b = det.xyxy[i]
            boxes.append({"severity": s, "trial": t, "sample_id": sid, "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3],
                          "confidence": float(det.confidence[i])})
        o = cap["feat"]                                   # backbone returns (features, positional encodings)
        fl = o[0] if isinstance(o, (tuple, list)) else o  # take the FEATURE list, not the positional encodings
        last = fl[-1] if isinstance(fl, (tuple, list)) else fl
        last = last.tensors if hasattr(last, "tensors") else last
        feats.append(last.float().mean(dim=(2, 3))[0].cpu().numpy())
    return rows, boxes, feats, {"model": "RFDETRLarge(resolution=704), rf-detr-large-2026.pth", "feature": "backbone last 4-D map GAP",
                                "logits": "LWDETR pred_logits (300 queries)", "stop_class_index": stop_idx}


if __name__ == "__main__":
    det, dev = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "cpu")
    torch.set_num_threads(24)
    d = OUT / f"features_{det}"
    if len(sys.argv) > 3:                       # smoke mode: first N frames into a separate directory
        FRAMES[:] = FRAMES[:int(sys.argv[3])]
        d = OUT / f"smoke_{det}"
    if d.exists():
        raise SystemExit(f"{d} exists")
    d.mkdir(parents=True)
    t0 = time.time()
    rows, boxes, feats, meta = (run_yolo if det == "yolo" else run_rfdetr)(dev)
    pd.DataFrame(rows).to_csv(d / "per_frame.csv", index=False)
    pd.DataFrame(boxes).to_csv(d / "boxes.csv", index=False)
    Fa = np.stack(feats).astype(np.float64)
    np.save(d / "features.npy", Fa)
    R = pd.DataFrame(rows)
    meta["feature_dims"] = int(Fa.shape[1]); meta["feature_zero_variance_dims"] = int((Fa.std(0) == 0).sum())
    if meta["feature_zero_variance_dims"] == Fa.shape[1]:
        meta["FEATURE_CHECK"] = "FAIL: features constant across frames"
    meta.update({"frames": len(rows), "device": dev, "seconds": round(time.time() - t0, 1), "torch": torch.__version__,
                 "hook_check_max_abs(sigmoid(top STOP logit) - max STOP box conf)": float((R.top_stop_sigmoid - R.max_box_conf).abs().max())})
    (d / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps(meta, indent=1, default=str))
