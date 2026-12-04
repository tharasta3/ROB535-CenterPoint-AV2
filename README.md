# ROB 535 — Group 7: Argoverse 2 local training and computational efficiency

## Start here

This is the AV2 training contribution, not the full group project. Four single-stage CenterPoint experiments were trained locally from scratch and evaluated on the same 10 held-out AV2 validation logs (1,570 frames). The expanded training set contains 20 logs / 3,135 frames. The 10-epoch expanded run is the best overall of the four observed runs; the 30-epoch run is also retained.

- `handoff/`: raw per-frame detections, validation metadata, frame ID to AV2 log/timestamp mapping, configurations, OpenPCDet revision, patches, and environment snapshot.
- `extra_checkpoints/`: directory for the 30-epoch checkpoint. The original small-run checkpoints are not included, but their evaluation logs and baseline metadata are retained.
- `figures/`: class AP, accuracy vs compute, class imbalance, ten BEV images, training loss, GPU telemetry, recall vs distance and point count.
- `analysis/`: derived tables, including per-class AP/ATE/ASE/AOE/CDS, training-only and whole-monitoring-interval GPU summaries, epoch losses, and custom diagnostic recall and per-annotation outcomes. `bev_frame_diagnostics.csv` identifies matching outcomes in the existing BEV frames at the diagnostic threshold.
- `scripts/`: original configuration and plotting scripts plus `finalize_analysis.py` and a reconstructed subset download script. Raw AV2 data, maps and ego poses are not embedded; use the included log lists and download script.
- `train_*.log`, `eval_holdout_*.log`, `gpu_*.csv`: original logs and telemetry. `baseline/`: original 157-frame training and validation metadata.

## Key results

| Training logs / epochs | Vehicle AP | Pedestrian AP | Bicyclist AP | Three-class mAP | Three-class CDS |
|---|---:|---:|---:|---:|---:|
| 1 / 1 | 1.4% | 0.6% | 0.0% | 0.67% | 0.30% |
| 1 / 10 | 32.8% | 22.2% | 0.0% | 18.33% | 11.47% |
| 20 / 10 | 79.9% | 40.4% | 0.0% | 40.10% | 32.23% |
| 20 / 30 | 80.2% | 34.9% | 0.0% | 38.37% | 31.50% |

AP/CDS averages are arithmetic means over three supported classes using the rounded evaluator output, not full-category AV2 leaderboard scores. ATE is in meters, AOE in radians, ASE is unitless. The 20-log runs consumed about 27m51s and 81m08s end-to-end respectively. The training-only log intervals were 26m57s and 80m14s; device telemetry during training averaged 38.12%/38.24% GPU utilization and 118.22/118.64 W, peaking at 3,141/3,098 MiB device memory. Estimated sampled GPU energy during training was 0.0531/0.1586 kWh (timestamp-integrated power, not wall-socket/system energy). Whole-run values are also retained. The 10-epoch expanded model generated labels at 24.3 ms/frame (~41.2 FPS), including pipeline overhead, not a synchronized model-only benchmark. Final logged training loss was 1.52 vs 0.938. Despite lower training loss, the longer run had lower observed held-out mAP; the learning-rate schedules differ and runs are single-seed, so this is not proof of overfitting.

Training counts (approximate 51.2 m radial filter and vertical bounds): vehicle 51,406, pedestrian 23,747, bicyclist 183. Severe imbalance is a plausible contributor to bicyclist failure. Repeated frame annotations are not unique objects.

### Supplemental diagnostic analysis

`distance_point_recall.csv` uses the 20-log/10-epoch model, predictions with score >= 0.3, target-class ground truth with positive LiDAR point count, radial distance <= 51.2 m and z in [-2, 4] m. Per frame and class, predictions are processed in descending confidence and matched greedily to the nearest unmatched eligible ground-truth XY center within 2 m. Recall is matched GT / eligible GT in each bin; this is a custom diagnostic, not official AV2 AP or a 3D IoU metric. No map ROI filtering is applied. Bin labels on plots are GT counts; empty bins are undefined. Vehicle recall is 95.2% at 0–20 m vs 79.7% at 35–51.2 m; for 1–5 vs 21+ points it is 26.6% vs 92.3%. Pedestrian recall likewise drops with distance and low point count. All 102,464 archived holdout `occluded` values are zero; no meaningful occlusion grouping can be obtained from this field. Point count is a sparsity proxy, not ground-truth occlusion. Large vehicles other than regular vehicles are outside the model's supported categories. Existing BEV images use score >= 0.3 and show boxes, not official AP matches.

## Model Checkpoints

Both trained model checkpoints are available under [GitHub Releases](../../releases/tag/v1.0).

Download and place the files in the following locations:

- `handoff/checkpoint_epoch_10.pth` — 20-log, 10-epoch model (40.10% mAP).
- `extra_checkpoints/checkpoint_epoch_30.pth` — 20-log, 30-epoch model (38.37% mAP).

The checkpoints are hosted separately due to their file sizes.

## Reproduction instructions

Observed environment: Windows/WSL2 Ubuntu 22.04 setup, RTX 4090, Python 3.10, CUDA toolkit 12.4, torch 2.5.1+cu124, spconv-cu124 2.3.8, AV2 0.2.0, Kornia 0.7.4, NumPy 1.26.4. The Python package snapshot is in `handoff/requirements_frozen.txt`. Exact CPU/RAM/driver version were not captured in the archive. Set up NVIDIA WSL GPU access and CUDA toolkit 12.4 (without a separate Linux display driver), build tools, Python venv, and s5cmd. The following is a reconstructed recipe, not a clean-room rerun.

```bash
export RESULTS=/absolute/path/to/rob535-results
cd ~
git clone https://github.com/open-mmlab/OpenPCDet.git
cd OpenPCDet
git checkout "$(cat "$RESULTS/handoff/openpcdet_revision.txt")"
git apply "$RESULTS/handoff/openpcdet_changes.patch"
python3 -m venv ~/venvs/rob535
source ~/venvs/rob535/bin/activate
python -m pip install -U pip setuptools wheel ninja
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install 'numpy==1.26.4' 'av2==0.2.0' 'kornia==0.7.4' 'spconv-cu124==2.3.8'
pip install -r requirements.txt
export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS=4
pip install --no-build-isolation -e .
mkdir -p tools/cfgs/argo2_models
cp "$RESULTS/handoff/centerpoint_av2_small.yaml" tools/cfgs/argo2_models/
cp "$RESULTS/handoff/argo2_dataset.yaml" tools/cfgs/dataset_configs/
bash "$RESULTS/scripts/download_av2_subset.sh" "$PWD" "$RESULTS"
python -m pcdet.datasets.argo2.argo2_dataset --root_path data/argo2/sensor --output_dir data/argo2
python -m pcdet.datasets.argo2.argo2_dataset --root_path data/argo2_holdout/sensor --output_dir data/argo2_holdout
```

Run commands from `OpenPCDet/tools`:

```bash
for ep in 10 30; do
  python train.py --cfg_file cfgs/argo2_models/centerpoint_av2_small.yaml --batch_size 1 --epochs "$ep" --workers 0 --extra_tag "repro_20seq_${ep}epoch" --fix_random_seed --ckpt_save_interval 5 --max_ckpt_save_num 6 --num_epochs_to_eval 1 --max_waiting_mins 0 --wo_gpu_stat
done
python test.py --cfg_file cfgs/argo2_models/centerpoint_av2_small.yaml --ckpt "$RESULTS/handoff/checkpoint_epoch_10.pth" --batch_size 1 --workers 0 --extra_tag repro_10 --eval_tag holdout10 --set DATA_CONFIG.DATA_PATH ../data/argo2_holdout
python test.py --cfg_file cfgs/argo2_models/centerpoint_av2_small.yaml --ckpt "$RESULTS/extra_checkpoints/checkpoint_epoch_30.pth" --batch_size 1 --workers 0 --extra_tag repro_30 --eval_tag holdout10 --set DATA_CONFIG.DATA_PATH ../data/argo2_holdout
```

For small training runs, restore only `baseline/argo2_infos_train.pkl` as training metadata (back up expanded metadata first; verify files still resolve to the original log, or preprocess the original log alone into a separate root). Use the same command with 1 or 10 epochs and new tags; the original smoke run's exact random seed is not established here. GPU logging used `nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu --format=csv -l 1` concurrently with training/evaluation. To regenerate supplemental figures from the supplied logs and metadata without a GPU, run `python "$RESULTS/scripts/finalize_analysis.py" "$RESULTS"` (numpy, pandas, matplotlib). The two original plotting scripts retain their original local paths; see their source. No need to rerun training for the supplied results.

## Tracking handoff

Use `handoff/holdout_predictions.pkl` and `handoff/frame_index.csv` (or `argo2_infos_val.pkl`) to associate frame IDs with exact log IDs and nanosecond timestamps. Detections have `boxes_lidar` (x, y, z, length, width, height, yaw), `name`, `score`, and `frame_id`. To fetch only the matching holdout ego poses, run `bash "$RESULTS/scripts/download_av2_subset.sh" /path/to/OpenPCDet "$RESULTS" poses`. Transform detections into a common coordinate frame and reset tracks at log boundaries. No learned velocity head or second-stage refinement is present; a separate motion/association tracker is an adaptation rather than the paper's learned-velocity tracker. Tracking evaluation itself belongs to the tracking teammate. No raw dataset redistribution is necessary.

## Scope and limitations

This is a restricted single-stage CenterPoint configuration with x/y ±51.2 m, z −2 to 4 m, 0.2 × 0.2 × 0.15 m voxels, batch size 1, one-cycle Adam schedule and three classes; weights were trained from scratch, not transferred from Waymo or nuScenes. Dataset-size comparison also changes optimization steps, and only one seed per run is available. Results are not full AV2 benchmark scores and are not directly comparable with KITTI AP without protocol alignment. Holdout evaluation covered all 1,570 frames with nonempty predictions; frame-level coverage does not by itself establish every detail of evaluator correctness. Cross-dataset zero-shot evaluation, KITTI training, and tracking metrics are not established by this package.
