#!/bin/bash
# Reproduce every result of the paper from scratch (50k iterations per scene, geometry warm-up included):
#   object-centric segmentation (LERF-Mask, Mip-NeRF 360), panoptic segmentation (MOS),
#   3D Gaussian-level results on Replica.
# Each step runs two scenes in parallel, one per GPU of GPUS.
#
#   GPUS=0,1 bash scripts/reproduce_all.sh
#
# Outputs: ./output/{lerf,mipnerf360,mos,replica}; metrics in ./output/{lerf,mipnerf360,mos}/eval_results.txt and
# in the printed Replica tables (also <model>/eval3d/*.json).
set -euo pipefail
export GPUS=${GPUS:-0,1}
cd "$(dirname "$0")/.."

bash scripts/train_lerf.sh
bash scripts/eval_lerf.sh

bash scripts/train_mipnerf360.sh
bash scripts/eval_mipnerf360.sh

bash scripts/train_mos.sh
bash scripts/eval_mos.sh

bash scripts/train_replica.sh
bash scripts/eval_replica.sh
