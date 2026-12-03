#!/bin/bash
# ScanNet (12 scenes): train -> render -> evaluate (mIoU / PQ), 6 scenes per GPU.
#
#   GPUS=0,1 bash scripts/train_scannet.sh
#
# Env: GPUS   comma-separated GPU ids (one GPU runs all scenes sequentially)
#      DATA   dataset root (default ./data/scannet)
#      OUT    output root  (default ./output/scannet)
#      WARMUP optional dir with <scene>/point_cloud.ply from the geometry warm-up; skips the first 30k iterations
set -euo pipefail

DATA=${DATA:-./data/scannet}
output_dir=${OUT:-./output/scannet}
WARMUP=${WARMUP:-}
IFS=, read -r -a GPU <<< "${GPUS:-0,1}"
suffix="test"
semantic_path="m2f_semantics"
instance_path="m2f_instance"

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
        --densify_until_iter 10000 \
        --train_split \
        --eval \
        "${warmup[@]}" \
        --depth_of_contrib_ids 7 \
        --semantic_path "${semantic_path}" \
        --instance_path "${instance_path}" \
        --warmup_iters 30000 \
        --lambda_normal 0.01 \
        --lambda_multi_view_geo 0.00\
        --lambda_multi_view_ncc 0.00 \
        --normal_start_iter 7000 \
        --eval_iterations 10000 20000 30000 40000 50000 \
        --seed 42 \
        --lambda_sem 1.0 \
        --semantic_start_iter 30000 \
        --num_obj_slots 50 \
        --inst_min_gaussians 100 \
        --local_voting_epochs 1 \
        --inst_num_iters 7 \
        --warp_conf_k 5 \
        --warp_conf_thr 0.8 \
        --sem_incorrect_ratio_thr_iter0 0.9 \
        --sem_contrast_purity_thr 0.85 \
        --sem_contrast_margin_thr 0.20 \
        --sem_contrast_neg_lambda 1.00 \
        --local_gate_min_weight \
        --local_gate_min_weight_val 3.0 \
        --local_voting_order greedy_nn \
        --inst_local_view_uniform \
        --no_inst_final_sep_merge \
        --sem_gaussian_inst_consensus \
        --sem_gaussian_inst_consensus_mode opacity \
        --sem_gaussian_inst_consensus_top_frac 0.0 \
        --sem_gaussian_inst_consensus_min_gaussians 1 \
        --prune_min_opacity 0.05 \
        --sem_mlp_fill \
        --sem_mlp_fill_conf 0.00 \
        --sem_mlp_train_min_conf 0.55 \
        --sem_mlp_train_min_votes 1.0 \
        --sem_mlp_steps 1500 \
        --sem_mlp_batch_size 8192 \
        --sem_mlp_hidden 128 \
        --sem_mlp_layers 4 \
        --sem_mlp_dropout 0.10 \
        --inst_mlp_fill_conf 0.6 \
        --inst_mlp_steps 1500 \
        --inst_mlp_batch_size 8192 \
        --inst_mlp_hidden 128 \
        --inst_mlp_layers 4 \
        --inst_mlp_dropout 0.10 \
        --inst_mlp_posenc_freqs 4 \
        --inst_mlp_max_train_points 1300000; then
        echo "[ERROR] Training failed: ${scene_name}" >&2
        return 1
    fi

    echo "=========================================="
    echo "Rendering ${scene_name} [GPU=${gpu}]"
    echo "=========================================="
    if ! CUDA_VISIBLE_DEVICES=${gpu} python render.py \
        -m ${model_dir} \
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
        2>&1)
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
    run_group "${GPU[0]}" scene0050_02 scene0144_01 scene0221_01 scene0300_01 scene0354_00 scene0389_00 &
    pid_a=$!
    run_group "${GPU[1]}" scene0423_02 scene0427_00 scene0494_00 scene0616_00 scene0645_02 scene0693_00 &
    pid_b=$!
    status=0
    wait "${pid_a}" || status=1
    wait "${pid_b}" || status=1
    exit "${status}"
fi
run_group "${GPU[0]}" scene0050_02 scene0144_01 scene0221_01 scene0300_01 scene0354_00 scene0389_00
run_group "${GPU[0]}" scene0423_02 scene0427_00 scene0494_00 scene0616_00 scene0645_02 scene0693_00
