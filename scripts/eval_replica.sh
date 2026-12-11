#!/bin/bash
# 3D Gaussian-level results on Replica (7 scenes): evaluate the trained Gaussians against the GT mesh
# (see evaluation/EVAL3D.md). Run scripts/train_replica.sh first. CPU only.
#   1) align the Gaussians to the mesh frame (<model>/eval3d/align.json)
#   2) per-point accuracy + per-instance Chamfer distance
#   3) Hungarian-matched 3D mIoU / Acc / PQ
#
#   bash scripts/eval_replica.sh
#
# Env: OUT    output root of the trained models (default ./output/replica)
set -euo pipefail

output_dir=${OUT:-./output/replica}
suffix="_test"

python -m evaluation.eval3d_align       --model_root "${output_dir}" --suffix "${suffix}"
python -m evaluation.eval3d_acc_chamfer --model_root "${output_dir}" --suffix "${suffix}"
python -m evaluation.run_eval3d_all     --model_root "${output_dir}" --suffix "${suffix}"
