#!/bin/bash
# Run MaskDINO panoptic segmentation on all target Replica scenes.
# Requires preprocess_replica.py to have been run first (creates color/ dirs).
# Run from the repo root:
#   bash dataset/preprocessing/maskdino_replica.sh [GPU_ID]

GPU=${1:-2}

CONFIG=MaskDINO/configs/coco/panoptic-segmentation/swin/maskdino_R50_bs16_50ep_4s_dowsample1_2048.yaml
WEIGHTS=checkpoints/maskdino_swinl_50ep_300q_hid2048_3sd1_panoptic_58.3pq.pth

SCENES=(
    room_0
    room_1
    room_2
    office_0
    office_2
    office_3
    office_4
)

for SCENE in "${SCENES[@]}"; do
    INPUT=data/replica_preprocess/${SCENE}/color
    OUTPUT=data/replica_preprocess/${SCENE}/panoptic

    if [ ! -d "$INPUT" ]; then
        echo "[SKIP] $SCENE: $INPUT not found (run preprocess_replica.py first)"
        continue
    fi

    echo "========================================"
    echo "[RUN] $SCENE"
    echo "  GPU    : $GPU"
    echo "  CONFIG : $CONFIG"
    echo "  WEIGHTS: $WEIGHTS"
    echo "  INPUT  : $INPUT"
    echo "  OUTPUT : $OUTPUT"
    echo "========================================"

    CUDA_VISIBLE_DEVICES=${GPU} python dataset/preprocessing/run_maskdino.py \
        --config-file "${CONFIG}" \
        --input "${INPUT}" \
        --output "${OUTPUT}" \
        --opts MODEL.WEIGHTS "${WEIGHTS}"

    if [ $? -ne 0 ]; then
        echo "[ERROR] Failed on $SCENE"
        exit 1
    fi
done

echo "Done. All Replica scenes processed."