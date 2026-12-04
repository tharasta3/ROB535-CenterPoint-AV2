from pathlib import Path
import yaml

src = Path("tools/cfgs/waymo_models/centerpoint.yaml")
dst = Path("tools/cfgs/argo2_models/centerpoint_av2_small.yaml")

cfg = yaml.safe_load(src.read_text())

classes = ["Regular_vehicle", "Pedestrian", "Bicyclist"]
pc_range = [-51.2, -51.2, -2.0, 51.2, 51.2, 4.0]

cfg["CLASS_NAMES"] = classes

data = cfg["DATA_CONFIG"]
data["_BASE_CONFIG_"] = "cfgs/dataset_configs/argo2_dataset.yaml"
data["POINT_CLOUD_RANGE"] = pc_range
data["EVALUATE_RANGE"] = 51.2

data["DATA_PROCESSOR"] = [
    {
        "NAME": "mask_points_and_boxes_outside_range",
        "REMOVE_OUTSIDE_BOXES": True,
    },
    {
        "NAME": "shuffle_points",
        "SHUFFLE_ENABLED": {"train": True, "test": False},
    },
    {
        "NAME": "transform_points_to_voxels",
        "VOXEL_SIZE": [0.2, 0.2, 0.15],
        "MAX_POINTS_PER_VOXEL": 5,
        "MAX_NUMBER_OF_VOXELS": {
            "train": 60000,
            "test": 100000,
        },
    },
]

head = cfg["MODEL"]["DENSE_HEAD"]
head["CLASS_NAMES_EACH_HEAD"] = [classes]
head["POST_PROCESSING"]["POST_CENTER_LIMIT_RANGE"] = pc_range

cfg["MODEL"]["POST_PROCESSING"]["EVAL_METRIC"] = "argo2"

cfg["OPTIMIZATION"]["BATCH_SIZE_PER_GPU"] = 1
cfg["OPTIMIZATION"]["NUM_EPOCHS"] = 1
cfg["OPTIMIZATION"]["LR"] = 0.001

dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(yaml.safe_dump(cfg, sort_keys=False))

print("Created:", dst)
