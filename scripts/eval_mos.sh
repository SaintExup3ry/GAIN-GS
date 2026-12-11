#!/bin/bash
# Panoptic segmentation (MOS, 8 scenes): render the test views of every trained scene and evaluate semantic mIoU and
# PQ / SQ / RQ. large_corridor_* on the 1st GPU, old_room_* on the 2nd. Run scripts/train_mos.sh first.
#
#   GPUS=0,1 bash scripts/eval_mos.sh
#
# Env: GPUS   comma-separated GPU ids (one GPU renders all scenes sequentially)
#      DATA   dataset root (default ./data/mos)
#      OUT    output root of the trained models (default ./output/mos)
# Writes ${OUT}/eval_results.txt (one line per scene + the mean).
set -euo pipefail

DATA=${DATA:-./data/mos}
output_dir=${OUT:-./output/mos}
IFS=, read -r -a GPU <<< "${GPUS:-0,1}"
suffix="test"
CORRIDOR="large_corridor_25 large_corridor_50 large_corridor_100 large_corridor_500"
ROOM="old_room_25 old_room_50 old_room_100 old_room_500"

trap 'kill 0' INT TERM

eval_scene() {
    local scene_name=$1 gpu=$2
    local model_dir="${output_dir}/${scene_name}_${suffix}"

    echo "=========================================="
    echo "Rendering + evaluating ${scene_name} [GPU=${gpu}]"
    echo "=========================================="
    CUDA_VISIBLE_DEVICES=${gpu} python render.py -m "${model_dir}" --MOS --quiet
    CUDA_VISIBLE_DEVICES=${gpu} python -m evaluation.evaluate \
        --root_path "${DATA}/${scene_name}" \
        --exp_path "${model_dir}/eval_render" | tee "${model_dir}/eval_mos.log"
}

eval_group() {
    local gpu=$1; shift
    for scene_name in "$@"; do
        eval_scene "${scene_name}" "${gpu}" || return 1
    done
}

if [[ ${#GPU[@]} -ge 2 ]]; then
    eval_group "${GPU[0]}" ${CORRIDOR} &
    pid_a=$!
    eval_group "${GPU[1]}" ${ROOM} &
    pid_b=$!
    status=0
    wait "${pid_a}" || status=1
    wait "${pid_b}" || status=1
    [[ ${status} -eq 0 ]] || exit 1
else
    eval_group "${GPU[0]}" ${CORRIDOR}
    eval_group "${GPU[0]}" ${ROOM}
fi

# Summary: evaluate.py prints "[dataset] iou, pq, sq, rq: a, b, c, d" per scene; mean over the 8 scenes.
: > "${output_dir}/eval_results.txt"
for scene_name in ${CORRIDOR} ${ROOM}; do
    grep -E "^\[dataset\] iou, pq, sq, rq:" "${output_dir}/${scene_name}_${suffix}/eval_mos.log" \
        | sed -E "s/^\[dataset\] iou, pq, sq, rq: ([^,]+), ([^,]+), ([^,]+), (.+)$/[${scene_name}] mIoU=\1 PQ=\2 SQ=\3 RQ=\4/"
done | tee -a "${output_dir}/eval_results.txt" \
     | awk '{ for (i = 2; i <= 5; i++) { split($i, kv, "="); s[kv[1]] += kv[2] } n++ }
            END { printf "[MOS mean] mIoU=%.3f PQ=%.3f SQ=%.3f RQ=%.3f\n", s["mIoU"] / n, s["PQ"] / n, s["SQ"] / n, s["RQ"] / n }' \
     >> "${output_dir}/eval_results.txt"
echo "=========================================="
cat "${output_dir}/eval_results.txt"
echo "(written to ${output_dir}/eval_results.txt)"
