import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

root = Path("data/argo2_holdout")
out = Path.home() / "rob535-results/figures"

pred_path = Path(
    "output/argo2_models/centerpoint_av2_small/"
    "20seq_10epoch/eval/epoch_10/val/holdout10/result.pkl"
)

with open(root / "argo2_infos_val.pkl", "rb") as f:
    infos = pickle.load(f)

with open(pred_path, "rb") as f:
    preds = pickle.load(f)

pred_by_id = {str(p["frame_id"]): p for p in preds}
assert len(pred_by_id) == len(infos)

classes = ["Regular_vehicle", "Pedestrian", "Bicyclist"]

def draw_box(ax, box, color, style="-"):
    x, y, z, l, w, h, yaw = box[:7]

    corners = np.array([
        [-l/2, -w/2],
        [ l/2, -w/2],
        [ l/2,  w/2],
        [-l/2,  w/2],
        [-l/2, -w/2]
    ])

    rotation = np.array([
        [np.cos(yaw), -np.sin(yaw)],
        [np.sin(yaw),  np.cos(yaw)]
    ])

    corners = corners @ rotation.T + [x, y]

    ax.plot(
        corners[:, 0], corners[:, 1],
        color=color, linewidth=1.2,
        linestyle=style
    )

# Choose reproducible examples across the holdout sequences
seen = set()

for info in sorted(infos, key=lambda x: x["uuid"]):
    log_id = info["uuid"].split("/")[0]

    if log_id in seen:
        continue

    frame_id = str(info["sample_idx"])
    pred = pred_by_id[frame_id]

    points = np.fromfile(
        root / info["point_cloud"]["velodyne_path"],
        dtype=np.float32
    ).reshape(-1, 4)

    ann = info["annos"]

    gt = np.column_stack([
        ann["location"],
        ann["dimensions"],
        ann["rotation_y"]
    ])

    fig, ax = plt.subplots(figsize=(9, 9))

    ax.scatter(
        points[:, 0], points[:, 1],
        s=0.15, c="#777777", alpha=0.5
    )

    for box, name in zip(gt, ann["name"]):
        if name in classes:
            draw_box(ax, box, "#159947", "--")

    for box, score in zip(
        pred["boxes_lidar"], pred["score"]
    ):
        if score >= 0.3:
            draw_box(ax, box, "#E34A33")

    ax.scatter(0, 0, marker="^", c="blue", s=60)

    ax.set_xlim(-51.2, 51.2)
    ax.set_ylim(-51.2, 51.2)
    ax.set_aspect("equal")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("CenterPoint on Argoverse 2 — BEV")

    ax.legend(handles=[
        Line2D([0], [0], color="#159947",
               linestyle="--", label="Ground truth"),
        Line2D([0], [0], color="#E34A33",
               label="Prediction"),
        Line2D([0], [0], marker="^", color="blue",
               linestyle="None", label="Ego vehicle")
    ], loc="upper right")

    fig.tight_layout()
    path = out / f"bev_{frame_id}.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)

    print("Saved:", path)
    seen.add(log_id)

print("Generated", len(seen), "BEV visualizations")
