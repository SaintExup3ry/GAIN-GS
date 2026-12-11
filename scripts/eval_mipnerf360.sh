#!/bin/bash
# Object-centric segmentation, Mip-NeRF 360 (5 scenes): render the test views of every trained scene and evaluate
# per-object IoU / Acc. Two scene groups run in parallel, one per GPU. Run scripts/train_mipnerf360.sh first.
#
#   GPUS=0,1 bash scripts/eval_mipnerf360.sh
#
# Env: GPUS   comma-separated GPU ids (one GPU renders all scenes sequentially)
#      DATA   dataset root (default ./data_legacy/mipNerf360)
#      OUT    output root of the trained models (default ./output/mipnerf360)
# Writes ${OUT}/eval_results.txt (one line per scene + the mean).
set -euo pipefail

DATA=${DATA:-./data_legacy/mipNerf360}
output_dir=${OUT:-./output/mipnerf360}
IFS=, read -r -a GPU <<< "${GPUS:-0,1}"
suffix="test"
SCENES="bonsai counter kitchen room garden"

trap 'kill 0' INT TERM

eval_scene() {
    local scene_name=$1 gpu=$2
    local model_dir="${output_dir}/${scene_name}_${suffix}"
    local scene_dir="${DATA}/${scene_name}"

    echo "=========================================="
    echo "Rendering + evaluating ${scene_name} [GPU=${gpu}]"
    echo "=========================================="
    CUDA_VISIBLE_DEVICES=${gpu} python render.py -m "${model_dir}" --quiet
    CUDA_VISIBLE_DEVICES=${gpu} python -m evaluation.evaluate_ovs -m "${model_dir}" -s "${scene_dir}" \
        | tee "${model_dir}/eval_ovs.log"
}

eval_group() {
    local gpu=$1; shift
    for scene_name in "$@"; do
        eval_scene "${scene_name}" "${gpu}" || return 1
    done
}

if [[ ${#GPU[@]} -ge 2 ]]; then
    eval_group "${GPU[0]}" bonsai counter garden &
    pid_a=$!
    eval_group "${GPU[1]}" kitchen room &
    pid_b=$!
    status=0
    wait "${pid_a}" || status=1
    wait "${pid_b}" || status=1
    [[ ${status} -eq 0 ]] || exit 1
else
    eval_group "${GPU[0]}" ${SCENES}
fi

# Summary: per-scene lines from evaluate_ovs ("[scene] mIoU=... mAcc=...") and the mean.
for scene_name in ${SCENES}; do
    grep -E "^\[${scene_name}\] " "${output_dir}/${scene_name}_${suffix}/eval_ovs.log"
done > "${output_dir}/eval_results.txt"
awk '{ for (i = 2; i <= 3; i++) { split($i, kv, "="); s[kv[1]] += kv[2] } n++ }
     END { printf "[Mip-NeRF 360 mean] mIoU=%.4f mAcc=%.4f\n", s["mIoU"] / n, s["mAcc"] / n }' \
    "${output_dir}/eval_results.txt" >> "${output_dir}/eval_results.txt"
echo "=========================================="
cat "${output_dir}/eval_results.txt"
echo "(written to ${output_dir}/eval_results.txt)"
