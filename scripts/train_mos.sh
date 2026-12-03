#!/bin/bash
# MOS (8 scenes): train -> render -> evaluate (mIoU / PQ). large_corridor_* on the 1st GPU, old_room_* on the 2nd.
#
#   GPUS=0,1 bash scripts/train_mos.sh
#
# Env: GPUS   comma-separated GPU ids (one GPU runs all scenes sequentially)
#      DATA   dataset root (default ./data/mos)
#      OUT    output root  (default ./output/mos)
#      WARMUP optional dir with <scene>/point_cloud.ply from the geometry warm-up; skips the first 30k iterations
set -euo pipefail

DATA=${DATA:-./data/mos}
output_dir=${OUT:-./output/mos}
WARMUP=${WARMUP:-}
IFS=, read -r -a GPU <<< "${GPUS:-0,1}"
suffix="test"
semantic_path="detic_semantic_obj"
instance_path="detic_instance_obj"

trap 'kill 0' INT TERM

mkdir -p "${output_dir}"
cp "$0" "${output_dir}/"
echo "Evaluation Results" > "${output_dir}/eval_results.txt"
echo "===================" >> "${output_dir}/eval_results.txt"

run_scene() {
    local scene_name=$1
    local gpu=$2
    local model_dir="${output_dir}/${scene_name}_${suffix}"
    local eval_out="${output_dir}/eval_results.txt"
    local warmup=()
    [[ -n "${WARMUP}" ]] && warmup=(--ply_dir "${WARMUP}/${scene_name}/point_cloud.ply")

    echo "=========================================="
    echo "Training ${scene_name} [GPU=${gpu}]"
    echo "=========================================="
    if ! CUDA_VISIBLE_DEVICES=${gpu} python train.py \
        -s ${DATA}/${scene_name} \
        -m ${model_dir} \
        --iterations 50000 \
        "${warmup[@]}" \
        --densify_until_iter 10000 \
        --train_split \
        --eval \
        --depth_of_contrib_ids 7 \
        --semantic_path "${semantic_path}" \
        --instance_path "${instance_path}" \
        --normal_start_iter 7000 \
        --eval_iterations 10000 20000 30000 40000 50000 \
        --seed 42 \
        --lambda_sem 1.0 \
        --semantic_start_iter 30000 \
        --num_obj_slots 50 \
        --inst_min_gaussians 100 \
        --local_voting_epochs 1 \
        --warp_conf_thr 0.8 \
        --warp_conf_k 5 \
        --sem_incorrect_ratio_thr_iter0 0.9 \
        --sem_contrast_purity_thr 0.85 \
        --sem_contrast_margin_thr 0.20 \
        --sem_contrast_neg_lambda 1.00 \
        --local_gate_min_weight \
        --local_voting_order greedy_nn \
        --inst_local_view_uniform \
        --inst_final_sep_merge_max_sep_ratio 0.50 \
        --inst_final_sep_merge_containment 0.60 \
        --sem_gaussian_inst_consensus \
        --sem_gaussian_inst_consensus_mode opacity \
        --inst_mlp_fill_conf 0.6 \
        --inst_mlp_max_train_points 1300000 \
        --inst_mlp_overwrite_conf 0.65 \
        --inst_mlp_teacher_min_votes 1.0 \
        --inst_mlp_teacher_margin 0.50 \
        --inst_mlp_teacher_entropy 0.45 \
        --inst_mlp_protect_min_votes 1.0 \
        --inst_mlp_protect_margin 0.70 \
        --inst_mlp_protect_entropy 0.25; then
        echo "[ERROR] Training failed: ${scene_name}" >&2
        return 1
    fi

    echo "=========================================="
    echo "Rendering ${scene_name} [GPU=${gpu}]"
    echo "=========================================="
    if ! CUDA_VISIBLE_DEVICES=${gpu} python render.py \
        -m ${model_dir} \
        --MOS \
        --quiet; then
        echo "[ERROR] Rendering failed: ${scene_name}; skipping eval" | tee -a "${eval_out}" >&2
        return 1
    fi

    echo "=========================================="
    echo "Evaluating ${scene_name}"
    echo "=========================================="
    result=$(python -m evaluation.evaluate \
        --root_path ${DATA}/${scene_name} \
        --exp_path  ${model_dir}/eval_render \
        --MOS 2>&1)
    echo "${result}"
    echo "[${scene_name}] ${result}" >> "${eval_out}"
}

run_group() {
    local gpu=$1; shift
    for scene_name in "$@"; do
        run_scene "${scene_name}" "${gpu}" || return 1
    done
}

if [[ ${#GPU[@]} -ge 2 ]]; then
    run_group "${GPU[0]}" large_corridor_25 large_corridor_50 large_corridor_100 large_corridor_500 &
    pid_a=$!
    run_group "${GPU[1]}" old_room_25 old_room_50 old_room_100 old_room_500 &
    pid_b=$!
    status=0
    wait "${pid_a}" || status=1
    wait "${pid_b}" || status=1
    exit "${status}"
fi
run_group "${GPU[0]}" large_corridor_25 large_corridor_50 large_corridor_100 large_corridor_500
run_group "${GPU[0]}" old_room_25 old_room_50 old_room_100 old_room_500
