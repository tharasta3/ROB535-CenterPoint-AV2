import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

out = Path.home() / "rob535-results/figures"
out.mkdir(parents=True, exist_ok=True)

labels = [
    "1 seq.\n1 epoch",
    "1 seq.\n10 epochs",
    "20 seq.\n10 epochs",
    "20 seq.\n30 epochs"
]

ap = np.array([
    [1.4, 0.6, 0.0],
    [32.8, 22.2, 0.0],
    [79.9, 40.4, 0.0],
    [80.2, 34.9, 0.0]
])

x = np.arange(4)
w = 0.24

fig, ax = plt.subplots(figsize=(9, 5))

for i, name in enumerate([
    "Vehicle", "Pedestrian", "Bicyclist"
]):
    bars = ax.bar(
        x + (i-1)*w, ap[:, i], w, label=name
    )
    ax.bar_label(bars, fmt="%.1f", fontsize=8)

ax.set_xticks(x, labels)
ax.set_ylabel("Average precision (%)")
ax.set_ylim(0, 100)
ax.set_title("CenterPoint Detection on AV2 Holdout")
ax.legend()
fig.tight_layout()
fig.savefig(out / "ap_comparison.png", dpi=300)
plt.close(fig)

# Accuracy vs computational cost
fig, ax = plt.subplots(figsize=(7, 4))

times = [27.855, 81.135]
maps = ap[2:].mean(axis=1)

ax.scatter(times, maps, s=100)

for t, m, label in zip(
    times, maps, ["10 epochs", "30 epochs"]
):
    ax.annotate(
        label, (t, m), xytext=(0, 10),
        textcoords="offset points", ha="center"
    )

ax.set_xlabel("Execution time (minutes)")
ax.set_ylabel("Three-class mAP (%)")
ax.set_ylim(0, 50)
ax.set_xlim(0, 100)
ax.set_title("Accuracy vs. Computational Cost")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(out / "accuracy_vs_compute.png", dpi=300)
plt.close(fig)

# Class imbalance
fig, ax = plt.subplots(figsize=(7, 4))

bars = ax.bar(
    ["Vehicle", "Pedestrian", "Bicyclist"],
    [51406, 23747, 183]
)

ax.set_yscale("log")
ax.bar_label(bars, fmt="%.0f")
ax.set_ylabel("Training annotations (log scale)")
ax.set_title("Argoverse 2 Training Class Imbalance")
fig.tight_layout()
fig.savefig(out / "class_imbalance.png", dpi=300)
plt.close(fig)

print("All quantitative figures saved to:", out)
