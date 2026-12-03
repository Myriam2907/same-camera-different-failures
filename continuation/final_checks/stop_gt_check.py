"""Read-only STOP GT-completeness check: crops of RF-DETR spurious boxes by spatial cluster (scdf env).
Writes results_continuation/stop_gt_check/."""
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

REPO = Path.home() / "Do_with_collected_data/scdf"
OUT = REPO / "results_continuation/stop_gt_check"
OUT.mkdir(parents=True, exist_ok=True)
B = pd.concat([pd.read_csv(f) for f in glob.glob(str(REPO / "results/final/stop_rfdetr/*_raw_boxes.csv"))])
B["cx"] = (B.x1 + B.x2) / 2; B["cy"] = (B.y1 + B.y2) / 2


def recdir(ds):
    t = ds.split("_")[-1]                      # dataset names: clear_trial_N, fogXX_trial_N
    sev = 0 if ds.startswith("clear") else int(ds.split("_")[0][3:])
    return REPO / ("data/recordings/stop3_clear_0_drift_0p75_trial_%s" % t if sev == 0 else f"data/recordings/stop3_fog_{sev}_drift_0p75_trial_{t}")


def real(p):
    return p.exists() and open(p, "rb").read(8) == b"\x89PNG\r\n\x1a\n"


clusters = {"centre x600-720 (original thr 0.043)": (B.confidence >= 0.043) & B.cx.between(600, 720) & B.cy.between(300, 380),
            "centre x600-720 (fpb0.05 thr 0.292)": (B.confidence >= 0.292) & B.cx.between(600, 720) & B.cy.between(300, 380),
            "left x160-280 (thr 0.292)": (B.confidence >= 0.292) & B.cx.between(160, 280) & B.cy.between(300, 380),
            "far left x0-120 (thr 0.292)": (B.confidence >= 0.292) & B.cx.between(0, 120) & B.cy.between(300, 380),
            "left x480-560 (original thr)": (B.confidence >= 0.043) & B.cx.between(480, 560) & B.cy.between(300, 380)}
rows, crops = [], []
rng = np.random.default_rng(0)
for name, m in clusters.items():
    s = B[m & (B.iou_with_gt < 0.1)]
    s = s[[real(recdir(d) / "frames" / f"{i:04d}.png") for d, i in zip(s.dataset, s.sample_id)]]
    rows.append({"cluster": name, "boxes_with_real_image": len(s), "datasets": s.dataset.nunique(),
                 "sample_range": f"{s.sample_id.min()}-{s.sample_id.max()}" if len(s) else "-"})
    pick = s.sort_values("confidence", ascending=False).head(3)
    if len(s) > 3:
        pick = pd.concat([pick, s.iloc[rng.choice(len(s), 3, replace=False)]])
    for _, r in pick.iterrows():
        fr = pd.read_csv(recdir(r.dataset) / "frames.csv").set_index("sample_id").loc[r.sample_id]
        im = Image.open(recdir(r.dataset) / "frames" / f"{r.sample_id:04d}.png").convert("RGB")
        dr = ImageDraw.Draw(im)
        dr.rectangle([r.x1, r.y1, r.x2, r.y2], outline=(255, 0, 255), width=2)
        if fr.sign_in_view == 1 and np.isfinite(fr.sign_bbox_x1):
            dr.rectangle([fr.sign_bbox_x1, fr.sign_bbox_y1, fr.sign_bbox_x2, fr.sign_bbox_y2], outline=(0, 255, 0), width=2)
        cx, cy = r.cx, r.cy
        box = (int(max(0, cx - 110)), int(max(0, cy - 70)), int(min(1280, cx + 110)), int(min(720, cy + 70)))
        crops.append((name, r, im.crop(box).resize((440, 280), Image.NEAREST), im))
pd.DataFrame(rows).to_csv(OUT / "cluster_summary.csv", index=False)
n = len(crops); cols = 4; rws = int(np.ceil(n / cols))
fig, axs = plt.subplots(rws, cols, figsize=(20, 3.3 * rws))
for ax, (name, r, c, _) in zip(axs.ravel(), crops):
    ax.imshow(c); ax.axis("off")
    ax.set_title(f"{name}\n{r.dataset} s{r.sample_id} conf {r.confidence:.2f} d_sign {r.distance_to_sign_m:.1f} m", fontsize=7)
for ax in axs.ravel()[n:]:
    ax.axis("off")
fig.suptitle("RF-DETR boxes with IoU<0.1 to GT (magenta), GT sign box (green); 2x zoom crops")
fig.tight_layout(); fig.savefig(OUT / "spurious_crops.png", dpi=80)
# full-frame context for 4 examples
fig, axs = plt.subplots(2, 2, figsize=(18, 10))
for ax, (name, r, _, im) in zip(axs.ravel(), crops[::max(1, n // 4)][:4]):
    ax.imshow(im); ax.axis("off"); ax.set_title(f"{name}: {r.dataset} s{r.sample_id}", fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "spurious_context.png", dpi=70)
print(pd.DataFrame(rows).to_string(index=False))
