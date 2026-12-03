#!/bin/bash
# LERF-Mask (figurines, ramen, teatime) + Mip-NeRF 360 (bonsai, counter, garden, kitchen, room):
# train -> render -> evaluate (per-object IoU / Acc). LERF scenes on the 1st GPU, Mip-NeRF 360 on the 2nd.
#
#   GPUS=0,1 bash scripts/train_lerf_mipnerf360.sh
#
# Env: GPUS   comma-separated GPU ids (one GPU runs all scenes sequentially)
#      DATA   dataset root (default ./data_legacy)
#      OUT    output root  (default ./output/lerf_mipnerf360)
#      WARMUP optional dir with <scene>/point_cloud.ply from the geometry warm-up; skips the first 30k iterations
set -euo pipefail

DATA=${DATA:-./data_legacy}
output_dir=${OUT:-./output/lerf_mipnerf360}
WARMUP=${WARMUP:-}
IFS=, read -r -a GPU <<< "${GPUS:-0,1}"
suffix="test"

# Per-dataset size-norm alpha.
MIP_LOCAL=0.15;  MIP_GLOBAL=0.0
LERF_LOCAL=0.15; LERF_GLOBAL=0.75

trap 'kill 0' INT TERM

mkdir -p "${output_dir}"
cp "$0" "${output_dir}/"
echo "Evaluation Results" > "${output_dir}/eval_results.txt"
echo "===================" >> "${output_dir}/eval_results.txt"

run_scene() {
    local scene_name=$1
    local gpu=$2
    local dataset=$3
    local model_dir="${output_dir}/${scene_name}_${suffix}"
    local scene_dir="${DATA}/${dataset}/${scene_name}"
    local mask_dir="${scene_dir}/object_mask_original"
    local eval_out="${output_dir}/eval_results.txt"
    local warmup=()
    [[ -n "${WARMUP}" ]] && warmup=(--ply_dir "${WARMUP}/${scene_name}/point_cloud.ply")

    local alpha_local alpha_global
    # Per-scene setting: voting iterations and MLP-teacher filter (min_votes / margin / entropy).
    # garden: seed 8, cameras on CPU (GPU OOM otherwise).
    local num_iters=7 t_votes=0.0 t_margin=0.0 t_entropy=1.0 seed=42 extra=()
    case "${scene_name}" in
        bonsai|figurines|kitchen) num_iters=6; t_votes=0.5; t_margin=0.3; t_entropy=0.5 ;;
        garden) seed=8; extra=(--data_device cpu) ;;
    esac
    if [[ "${dataset}" == "lerf" ]]; then
        alpha_local=${LERF_LOCAL}; alpha_global=${LERF_GLOBAL}
    else
        alpha_local=${MIP_LOCAL}; alpha_global=${MIP_GLOBAL}
    fi

    echo "=========================================="
    echo "Training ${scene_name} [${dataset}, GPU=${gpu}]"
    echo "=========================================="
    if ! CUDA_VISIBLE_DEVICES=${gpu} python train.py \
        -s "${scene_dir}" \
        -m "${model_dir}" \
        --iterations 50000 \
        --densify_until_iter 10000 \
        --depth_of_contrib_ids 7 \
        --warmup_iters 30000 \
        --lambda_normal 0.05 \
        --lambda_multi_view_geo 0.00 \
        --lambda_multi_view_ncc 0.00 \
        --normal_start_iter 7000 \
        --eval_iterations 10000 20000 30000 40000 \
        --seed "${seed}" \
        --lambda_sem 0.0 \
        --semantic_start_iter -1 \
        --num_obj_slots 50 \
        --instance_path object_mask_original \
        "${warmup[@]}" \
        --precomputed_instance_maps_dir "${mask_dir}" \
        --skip_semantic \
        --inst_min_gaussians 100 \
        --local_voting_epochs 1 \
        --inst_num_iters "${num_iters}" \
        --inst_local_size_norm \
        --inst_local_size_norm_alpha "${alpha_local}" \
        --inst_global_size_norm_alpha "${alpha_global}" \
        --local_gate_min_weight \
        --local_gate_min_weight_val 1.0 \
        --local_voting_order greedy_nn \
        --inst_local_view_uniform \
        --inst_final_sep_merge_max_sep_ratio 0.25 \
        --inst_final_sep_merge_containment 0.80 \
        --inst_final_sep_merge_max_diff_cc_ratio 0.25 \
        --sem_gaussian_inst_consensus \
        --sem_gaussian_inst_consensus_mode opacity \
        --inst_mlp_fill_conf 0.0 \
        --inst_mlp_overwrite_conf 0.5 \
        --inst_mlp_teacher_min_votes "${t_votes}" \
        --inst_mlp_teacher_margin "${t_margin}" \
        --inst_mlp_teacher_entropy "${t_entropy}" \
        --inst_mlp_protect_min_votes 0.0 \
        --inst_mlp_protect_margin 0.70 \
        --eval \
        "${extra[@]}" \
        --inst_mlp_protect_entropy 1.0; then
        echo "[ERROR] Training failed: ${scene_name}" >&2
        return 1
    fi

    echo "=========================================="
    echo "Rendering ${scene_name} [GPU=${gpu}]"
    echo "=========================================="
    if ! CUDA_VISIBLE_DEVICES=${gpu} python render.py \
        -m "${model_dir}" \
        --quiet; then
        echo "[ERROR] Rendering failed: ${scene_name}; skipping eval" | tee -a "${eval_out}" >&2
        return 1
    fi

    echo "=========================================="
    echo "Evaluating ${scene_name} [GPU=${gpu}]"
    echo "=========================================="
    result=$(CUDA_VISIBLE_DEVICES=${gpu} python -m evaluation.evaluate_ovs \
        -m "${model_dir}" \
        -s "${scene_dir}" 2>&1)
    echo "${result}"
    echo "${result}" | grep -E "^\[${scene_name}\]" >> "${eval_out}" || \
        echo "[${scene_name}] eval produced no summary line" >> "${eval_out}"
}

run_group() {
    local gpu=$1 dataset=$2; shift 2
    for scene_name in "$@"; do
        run_scene "${scene_name}" "${gpu}" "${dataset}" || return 1
    done
}

if [[ ${#GPU[@]} -ge 2 ]]; then
    run_group "${GPU[0]}" lerf ramen figurines teatime &
    pid_a=$!
    run_group "${GPU[1]}" mipNerf360 bonsai counter kitchen room garden &
    pid_b=$!
    status=0
    wait "${pid_a}" || status=1
    wait "${pid_b}" || status=1
    exit "${status}"
fi
run_group "${GPU[0]}" lerf ramen figurines teatime
run_group "${GPU[0]}" mipNerf360 bonsai counter kitchen room garden
