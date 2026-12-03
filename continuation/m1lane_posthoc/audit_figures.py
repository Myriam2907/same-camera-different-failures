"""POST-HOC, EXPLORATORY. Figures for the Town07 render-stability audit. Writes only to m1_lane_posthoc/audit/figures."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

REPO = Path.home() / "Do_with_collected_data/scdf"
SRC = REPO / "results_continuation/m1_lane"
A = REPO / "results_continuation/m1_lane_posthoc/audit"
FIG = A / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def img(route, fog, ses, pose):
    return np.asarray(Image.open(SRC / f"renders/{route}/fog{fog:02d}/session_{ses}/{pose:03d}.png").convert("RGB"))


# 1. mean |diff| and mean signed diff maps
fig, ax = plt.subplots(2, 4, figsize=(18, 6))
for j, (route, fog) in enumerate([("E12_Town07", 0), ("E12_Town07", 60), ("C1_Town03", 60), ("E08_Town06", 60)]):
    m = np.load(A / f"diffmap_{route}_fog{fog:02d}.npy")
    im = ax[0, j].imshow(np.abs(m).mean(0) * 255, cmap="magma", vmin=0, vmax=8)
    ax[0, j].set_title(f"{route} fog{fog}: mean |s2-s1| (grey levels)", fontsize=9)
    plt.colorbar(im, ax=ax[0, j], fraction=0.03)
    im = ax[1, j].imshow(m.mean(0) * 255, cmap="RdBu_r", vmin=-4, vmax=4)
    ax[1, j].set_title("mean signed s2-s1 (red = s2 brighter)", fontsize=9)
    plt.colorbar(im, ax=ax[1, j], fraction=0.03)
for a in ax.ravel():
    a.axis("off")
fig.tight_layout(); fig.savefig(FIG / "diffmaps_mean.png", dpi=90); plt.close(fig)

# 2. example triplets for E12 fog60: poses with label flips and the largest image change
EP = pd.read_csv(A / "E12_fog60_per_pose.csv")
poses = list(EP.sort_values("label_flips", ascending=False).pose.head(2)) + list(EP.sort_values("mean_absdiff", ascending=False).pose.head(1)) + [0]
fig, ax = plt.subplots(len(poses), 3, figsize=(16, 3.1 * len(poses)))
for i, p in enumerate(poses):
    a1, a2 = img("E12_Town07", 60, 1, p), img("E12_Town07", 60, 2, p)
    d = (a2.astype(float) - a1.astype(float)).mean(2)
    ax[i, 0].imshow(a1); ax[i, 0].set_title(f"pose {p} session 1", fontsize=9)
    ax[i, 1].imshow(a2); ax[i, 1].set_title(f"pose {p} session 2 (flips {int(EP.set_index('pose').at[p, 'label_flips'])})", fontsize=9)
    ax[i, 2].imshow(d, cmap="RdBu_r", vmin=-20, vmax=20); ax[i, 2].set_title("s2 - s1 (grey, +/-20)", fontsize=9)
    for a in ax[i]:
        a.axhline(410, color="y", lw=0.5); a.axhline(502, color="y", lw=0.5); a.axis("off")
fig.tight_layout(); fig.savefig(FIG / "E12_fog60_triplets.png", dpi=80); plt.close(fig)

# same for fog0
fig, ax = plt.subplots(2, 3, figsize=(16, 6.2))
P0 = pd.read_csv(A / "pixel_pair_stats.csv"); P0 = P0[(P0.route == "E12_Town07") & (P0.fog == 0)]
for i, p in enumerate(list(P0.sort_values("mean_absdiff", ascending=False).pose.head(2))):
    a1, a2 = img("E12_Town07", 0, 1, p), img("E12_Town07", 0, 2, p)
    d = (a2.astype(float) - a1.astype(float)).mean(2)
    ax[i, 0].imshow(a1); ax[i, 0].set_title(f"fog0 pose {p} s1", fontsize=9)
    ax[i, 1].imshow(a2); ax[i, 1].set_title(f"fog0 pose {p} s2", fontsize=9)
    ax[i, 2].imshow(d, cmap="RdBu_r", vmin=-20, vmax=20); ax[i, 2].set_title("s2 - s1", fontsize=9)
    for a in ax[i]:
        a.axis("off")
fig.tight_layout(); fig.savefig(FIG / "E12_fog00_triplets.png", dpi=80); plt.close(fig)

# 3. per-pose series E12 fog60
fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
ax[0].plot(EP.pose, EP.signed_dgray * 255, ".-"); ax[0].axhline(0, c="k", lw=0.5); ax[0].set_ylabel("signed s2-s1\n(grey levels)")
ax[1].plot(EP.pose, EP.pexist_far_1, ".-", label="s1"); ax[1].plot(EP.pose, EP.pexist_far_2, ".-", label="s2"); ax[1].set_ylabel("UFLD p_exist far"); ax[1].legend()
ax[2].bar(EP.pose, EP.label_flips); ax[2].set_ylabel("label flips"); ax[2].set_xlabel("pose index (route order)")
fig.suptitle("E12_Town07 fog60: session 2 vs session 1 per pose (POST-HOC)")
fig.tight_layout(); fig.savefig(FIG / "E12_fog60_per_pose.png", dpi=90); plt.close(fig)

# 4. per route x fog stability p95 incl. brightness
ST = pd.read_csv(A / "stability_per_route_fog.csv")
lab = ST.route + " f" + ST.fog.astype(str)
fig, ax = plt.subplots(figsize=(11, 6))
x = np.arange(len(ST)); w = 0.2
for k, s in enumerate(["contrast", "darkchannel", "spectrum", "brightness"]):
    ax.bar(x + (k - 1.5) * w, ST[f"{s}_n2s_p95"].clip(upper=2), w, label=s + (" (not in frozen gate)" if s == "brightness" else ""))
ax.axhline(0.05, c="r", lw=1, label="frozen VA3 limit 0.05")
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(lab, rotation=75, fontsize=8); ax.set_ylabel("P95 noise-to-signal (log)")
ax.legend(fontsize=8); ax.set_title("Per route x fog repeat-render stability (POST-HOC; frozen VA3 pooled all 2300 pairs)")
fig.tight_layout(); fig.savefig(FIG / "stability_per_route_fog.png", dpi=90); plt.close(fig)
print("figures done")
