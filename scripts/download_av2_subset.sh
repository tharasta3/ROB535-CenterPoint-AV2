#!/usr/bin/env bash
# Usage: bash download_av2_subset.sh /path/to/OpenPCDet /path/to/rob535-results [all|poses]
# Requires s5cmd. Run with 'poses' to obtain only holdout poses for tracking.
set -euo pipefail
repo=$(realpath "$1"); results=$(realpath "$2"); mode=${3:-all}
fetch() {
  local split=$1 id=$2 root=$3 src dest
  src="s3://argoverse/datasets/av2/sensor/$split/$id"
  dest="$repo/$root/sensor/$split/$id"
  mkdir -p "$dest"
  if [[ "$mode" == poses ]]; then
    s5cmd --no-sign-request cp --no-clobber "$src/city_SE3_egovehicle.feather" "$dest/"
    return
  fi
  mkdir -p "$dest/sensors/lidar"
  s5cmd --no-sign-request cp --no-clobber "$src/annotations.feather" "$dest/"
  s5cmd --no-sign-request cp --no-clobber "$src/sensors/lidar/*" "$dest/sensors/lidar/"
  s5cmd --no-sign-request cp --no-clobber "$src/city_SE3_egovehicle.feather" "$dest/"
  if [[ "$split" == val ]]; then
    mkdir -p "$dest/map"
    s5cmd --no-sign-request cp --no-clobber "$src/map/*" "$dest/map/"
  fi
}
mkdir -p "$repo/data/argo2_holdout/sensor/train"
if [[ "$mode" == all ]]; then
  while read -r id; do [[ -z "$id" ]] || fetch train "$id" data/argo2; done < "$results/train_20_ids.txt"
  fetch val 02678d04-cc9f-3148-9f95-1ba66347dff9 data/argo2
fi
while read -r id; do [[ -z "$id" ]] || fetch val "$id" data/argo2_holdout; done < "$results/val_10_ids.txt"
