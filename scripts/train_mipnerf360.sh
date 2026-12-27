#!/bin/bash
# Object-centric segmentation, Mip-NeRF 360 (5 scenes): train. bonsai, counter, garden on the 1st GPU, kitchen, room on
# the 2nd. Evaluate afterwards: bash scripts/eval_mipnerf360.sh
#
#   GPUS=0,1 bash scripts/train_mipnerf360.sh
#
# Env: GPUS   comma-separated GPU ids (one GPU runs all scenes sequentially)
#      DATA   dataset root (default ./data/mipnerf360)
#      OUT    output root  (default ./output/mipnerf360)
#      MASK   folder of the 2D instance masks used for training (default object_mask_perview, per-view SAM masks;
#             object_mask for the DEVA-tracked masks of SemanticFoam)
#      WARMUP optional dir with <scene>/point_cloud.ply from the geometry warm-up; skips the first 30k iterations
set -euo pipefail

DATA=${DATA:-./data/mipnerf360}
output_dir=${OUT:-./output/mipnerf360}
MASK=${MASK:-object_mask_perview}
WARMUP=${WARMUP:-}
IFS=, read -r -a GPU <<< "${GPUS:-0,1}"
suffix="test"

trap 'kill 0' INT TERM

mkdir -p "${output_dir}"
cp "$0" "${output_dir}/"

run_scene() {
    local scene_name=$1
    local gpu=$2
    local model_dir="${output_dir}/${scene_name}_${suffix}"
    local scene_dir="${DATA}/${scene_name}"
    local mask_dir="${scene_dir}/${MASK}"
    local warmup=()
    [[ -n "${WARMUP}" ]] && warmup=(--ply_dir "${WARMUP}/${scene_name}/point_cloud.ply")
    # garden: cameras on CPU (GPU OOM otherwise).
    local extra=()
    [[ "${scene_name}" == "garden" ]] && extra=(--data_device cpu)

    echo "=========================================="
    echo "Training ${scene_name} [GPU=${gpu}]"
    echo "=========================================="
    if ! CUDA_VISIBLE_DEVICES=${gpu} python train.py \
        -s "${scene_dir}" \
        -m "${model_dir}" \
        --iterations 50000 \
        --densify_until_iter 10000 \
        --depth_of_contrib_ids 7 \
        --lambda_normal 0.05 \
        --normal_start_iter 7000 \
        --eval_iterations 10000 20000 30000 40000 \
        --seed 42 \
        --lambda_sem 0.0 \
        --semantic_start_iter -1 \
        --num_obj_slots 50 \
        --instance_path "${MASK}" \
        "${warmup[@]}" \
        "${extra[@]}" \
        --precomputed_instance_maps_dir "${mask_dir}" \
        --skip_semantic \
        --inst_min_gaussians 100 \
        --local_voting_epochs 1 \
        --inst_num_iters 7 \
        --inst_local_size_norm \
        --inst_local_size_norm_alpha 0.15 \
        --inst_global_size_norm_alpha 0.0 \
        --inst_final_sep_merge_max_sep_ratio 0.25 \
        --inst_final_sep_merge_containment 0.80 \
        --inst_mlp_fill_conf 0.0 \
        --inst_mlp_overwrite_conf 0.5 \
        --inst_mlp_teacher_min_votes 0.5 \
        --inst_mlp_teacher_margin 0.3 \
        --inst_mlp_teacher_entropy 0.5 \
        --inst_mlp_protect_min_votes 0.0 \
        --inst_mlp_protect_margin 0.70 \
        --inst_mlp_protect_entropy 1.0 \
        --eval; then
        echo "[ERROR] Training failed: ${scene_name}" >&2
        return 1
    fi
}

run_group() {
    local gpu=$1; shift
    for scene_name in "$@"; do
        run_scene "${scene_name}" "${gpu}" || return 1
    done
}

if [[ ${#GPU[@]} -ge 2 ]]; then
    run_group "${GPU[0]}" bonsai counter garden &
    pid_a=$!
    run_group "${GPU[1]}" kitchen room &
    pid_b=$!
    status=0
    wait "${pid_a}" || status=1
    wait "${pid_b}" || status=1
    exit "${status}"
fi
run_group "${GPU[0]}" bonsai counter garden kitchen room
