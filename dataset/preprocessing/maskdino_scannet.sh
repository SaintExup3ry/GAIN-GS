#!/bin/bash
# Run MaskDINO instance segmentation on all target ScanNet scenes.
# Run from the repo root: bash dataset/preprocessing/maskdino_scannet.sh

GPU=${1:-2}
CONFIG=MaskDINO/configs/coco/panoptic-segmentation/swin/maskdino_R50_bs16_50ep_4s_dowsample1_2048.yaml
WEIGHTS=checkpoints/maskdino_swinl_50ep_300q_hid2048_3sd1_panoptic_58.3pq.pth

SCENES=(
    scene0050_02
    scene0144_01
    scene0221_01
    scene0300_01
    scene0354_00
    scene0389_00
    scene0423_02
    scene0427_00
    scene0494_00
    scene0616_00
    scene0645_02
    scene0693_00
)

for SCENE in "${SCENES[@]}"; do
    INPUT=data/scannet/${SCENE}/color
    OUTPUT=data/scannet/${SCENE}/panoptic

    if [ ! -d "$INPUT" ]; then
        echo "[SKIP] $SCENE: $INPUT not found"
        continue
    fi

    echo "========================================"
    echo "[RUN] $SCENE"
    echo "========================================"

    CUDA_VISIBLE_DEVICES=${GPU} python dataset/preprocessing/run_maskdino.py \
        --config-file ${CONFIG} \
        --input ${INPUT} \
        --output ${OUTPUT} \
        --opts MODEL.WEIGHTS ${WEIGHTS}

    if [ $? -ne 0 ]; then
        echo "[ERROR] Failed on $SCENE"
        exit 1
    fi
done

echo "Done. All ScanNet scenes processed."
