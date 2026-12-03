#!/bin/bash
# Conda env with the versions we used (Python 3.8, PyTorch 2.3.1 + CUDA 12.1) and the CUDA extensions.
#   bash scripts/setup_env.sh [env_name]
set -euo pipefail

ENV=${1:-discrete_gs}
eval "$(conda shell.bash hook)"
conda create -y -n "${ENV}" python=3.8
conda activate "${ENV}"
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
GLM=submodules/diff-gaussian-rasterization_radeg/third_party/glm
[[ -d "${GLM}/glm" ]] || git clone --depth 1 https://github.com/g-truc/glm.git "${GLM}"
pip install --no-build-isolation submodules/diff-gaussian-rasterization_radeg submodules/simple-knn submodules/warp-patch-ncc
