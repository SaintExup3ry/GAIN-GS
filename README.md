# TODO: Paper Title

<div align="center">
  TODO: Authors <br>
  TODO: Affiliations <br>
</div>
<br/>

<p align="center">
  <a href="TODO"><img src="https://img.shields.io/badge/arXiv%20paper-TODO-b31b1b.svg"></a>
  <a href="TODO"><img src="https://img.shields.io/badge/Project-Page-6E56CF.svg"></a>
</p>

This repository is the official PyTorch code of the paper [TODO: Paper Title](TODO).

## News & Updates
  - [ ] TODO: warm-up PLYs and trained models will be released.
  - [ ] TODO: paper on arXiv.
  - [x] Our code is released!

## Overview

<p align="center">
  <img src="assets/overview.png" width="100%">  <!-- TODO -->
</p>

Every Gaussian carries a discrete instance id (and, on Replica / MOS / ScanNet, a semantic class), lifted from per-view
2D masks without any feature field:
  - **Geometry warm-up.** 30k iterations of RGB + normal training give the surface the labels are attached to.
  - **Multi-view instance voting.** Each view's 2D mask votes, through the Gaussians that contribute to its pixels, for
    the instance of every Gaussian. Views are visited in nearest-neighbour order, and a Gaussian keeps its id when the
    vote weight is too small. Instances that are nested in or barely separated from another are merged at the end.
  - **Semantic consensus.** All Gaussians of an instance take one semantic class, the opacity-weighted vote over them.
  - **Completion.** A per-scene MLP classifier, trained on the confidently voted Gaussians, labels the Gaussians that
    received no reliable vote.

## 1. Environment Setting and Dataset Preparation

### Environment

```bash
git clone TODO
cd TODO
bash scripts/setup_env.sh          # conda env "discrete_gs": Python 3.8, PyTorch 2.3.1 + CUDA 12.1, CUDA extensions
conda activate discrete_gs
```

The CUDA extensions are the RaDe-GS rasterizer (`submodules/diff-gaussian-rasterization_radeg`, which also returns the
per-pixel contributing Gaussians used by the voting), `simple-knn` and `warp-patch-ncc`.

### Datasets

Each scene is a COLMAP reconstruction (`images/`, `sparse/0/`) plus the 2D masks used for training and the labels used
for evaluation. TODO: download links of the preprocessed scenes.

**LERF-Mask** (figurines, ramen, teatime) and **Mip-NeRF 360** (bonsai, counter, garden, kitchen, room): instance masks
per object, no semantic classes.
```
data_legacy/
├── lerf/<scene>/
│   ├── images/  sparse/
│   ├── object_mask_original/       2D instance masks used for training
│   └── segmentation_labels/masks/  evaluation masks of the annotated objects
└── mipNerf360/<scene>/             same layout
```

**Replica** (office_0, office_2-4, room_0-2) and **ScanNet** (12 scenes): Mask2Former labels for training, reduced-set
ground truth for evaluation.
```
data/replica_preprocess/<scene>/    (data/scannet/<scene>/ is the same)
├── images/  sparse/  splits.json
├── m2f_semantics/  m2f_instance/   Mask2Former 2D labels used for training
└── rs_semantics/   rs_instance/    ground truth for evaluation
```
The 3D evaluation on Replica also reads the GT mesh (`data/replica/replica_v1/<scene>/habitat/`) and camera trajectories
(`data/replica/raw/from_dm_nerf/<scene>/traj_w_c.txt`); see [evaluation/EVAL3D.md](evaluation/EVAL3D.md).

**MOS** (large_corridor and old_room, each with 25 / 50 / 100 / 500 objects): Detic labels for training.
```
data/mos/<scene>/
├── images/  sparse/  splits.json
├── detic_semantic_obj/  detic_instance_obj/   Detic 2D labels used for training (tools/convert_npy_to_png.py)
└── semantic/  instance/                       ground truth for evaluation
```

## 2. Training

One script per dataset trains every scene, renders the test views and evaluates them, two scenes in parallel (one per
GPU; with a single GPU the scenes run one after another):
```bash
GPUS=0,1 bash scripts/train_lerf_mipnerf360.sh
GPUS=0,1 bash scripts/train_replica.sh
GPUS=0,1 bash scripts/train_mos.sh
GPUS=0,1 bash scripts/train_scannet.sh
```

Each script holds the setting of the paper for its dataset. Training runs 50k iterations: the geometry warm-up (30k)
followed by instance voting, semantic consensus and completion. To start from warm-up Gaussians instead, set `WARMUP` to a
directory with `<scene>/point_cloud.ply`. `DATA` and `OUT` override the dataset and output roots, e.g.
```bash
GPUS=0 WARMUP=./warmup/replica OUT=./output/replica bash scripts/train_replica.sh
```

The output directory (e.g. `output/replica/room_0_test/`) holds the Gaussians with their labels
(`point_cloud/iteration_*/point_cloud.ply`, `instance_id` and `semantic_id` per Gaussian), the test renders
(`eval_render/`) and the metrics; `eval_results.txt` in the output root collects the metrics of all scenes.

A single scene can be trained with `train.py` and the arguments of the scripts; `python train.py --help` lists all of
them.

## 3. Evaluation

The training scripts evaluate every scene. To evaluate a trained model again:
```bash
python render.py -m output/replica/room_0_test [--MOS]       # eval_render/pred_semantics, pred_surrogateid
python -m evaluation.evaluate --root_path data/replica_preprocess/room_0 --exp_path output/replica/room_0_test/eval_render [--MOS]
python -m evaluation.evaluate_ovs -m output/lerf_mipnerf360/ramen_test -s data_legacy/lerf/ramen   # LERF-Mask / Mip-NeRF 360
```
  - `evaluation/evaluate.py`: semantic mIoU and panoptic quality (PQ / SQ / RQ) on Replica, ScanNet and MOS.
  - `evaluation/evaluate_ovs.py`: per-object IoU and accuracy of the annotated objects on LERF-Mask and Mip-NeRF 360.
  - `evaluation/eval_instance_2d.py`: class-agnostic 2D instance mIoU (Hungarian matching over all test views).

3D evaluation of the Gaussians themselves against the Replica GT mesh (alignment, per-point accuracy, Chamfer distance,
3D mIoU / PQ):
```bash
bash scripts/eval3d_replica.sh output/replica
```

## 4. Applications

Since every Gaussian has one instance id, an object is extracted or removed by keeping or deleting its Gaussians:
```bash
python -m applications.object_extract_render -m output/lerf_mipnerf360/ramen_test --extract_ids 26
python -m applications.object_removal_render -m output/lerf_mipnerf360/ramen_test --remove_ids 26
```
The renders are written to `<model>/object_extract_render/` and `<model>/object_removal_render/`. The instance id of an
object can be read from `eval_render/pred_surrogateid/<frame>.png`.

## Code Structure

```
.
├── train.py                  training: warm-up -> instance voting -> semantic consensus -> completion
├── render.py                 test-view renders of the semantic and instance ids
├── arguments/                model / pipeline / optimisation arguments
├── scene/                    GaussianModel (per-Gaussian semantic and instance ids), cameras, dataset readers
├── gaussian_renderer/        rasterizer wrapper
├── utils/                    losses, graphics and image helpers, completion_backends.py (completion classifier)
├── util/                     camera math, panoptic quality, metrics
├── evaluation/               2D and 3D evaluation
├── applications/             object extraction and removal
├── tools/                    COLMAP conversion (convert.py), MOS Detic label conversion
├── dataset/                  dataset preprocessing (Replica, ScanNet, Hypersim)
├── resources/                label mappings
├── submodules/               CUDA extensions
└── scripts/                  environment, training and evaluation entry points
```

## Acknowledgement

The code builds on 3D Gaussian Splatting and RaDe-GS, and uses the label mappings and preprocessing of Panoptic Lifting.
We sincerely appreciate the following works:
  - [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
  - [RaDe-GS](https://github.com/BaowenZ/RaDe-GS)
  - [PGSR](https://github.com/zju3dv/PGSR)
  - [Panoptic Lifting](https://github.com/nihalsid/panoptic-lifting)
  - [Gaussian Grouping](https://github.com/lkeab/gaussian-grouping)
  - [Mask2Former](https://github.com/facebookresearch/Mask2Former) and [Detic](https://github.com/facebookresearch/Detic)

## License

This project builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and is released under
its [Gaussian-Splatting License](LICENSE.md), for non-commercial research and evaluation use only.

## Citation

```bibtex
TODO
```
