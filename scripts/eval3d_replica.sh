#!/bin/bash
# 3D Gaussian-level instance evaluation on Replica against the GT mesh (see evaluation/EVAL3D.md):
# align the Gaussians to the mesh frame, then per-point accuracy / Chamfer and Hungarian mIoU / Acc / PQ.
#
#   bash scripts/eval3d_replica.sh ./output/replica
#
# Models trained on Mask2Former labels are scored on the objects of the reduced label set (--rs_filter).
set -euo pipefail

DIR=${1:-./output/replica}
SUF=${SUFFIX:-_test}

python -m evaluation.eval3d_align       --ablation_root "${DIR}" --suffix "${SUF}"
python -m evaluation.eval3d_acc_chamfer --ablation_root "${DIR}" --suffix "${SUF}" --rs_filter
python -m evaluation.run_eval3d_all     --ablation_root "${DIR}" --suffix "${SUF}" --rs_filter
