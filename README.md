<div align="center">

# The Geometry of Identity: Geometry-Anchored Instance Segmentation for Every Gaussian (AAAI 2027)

Jinwoo Lee<sup>\*</sup> &nbsp;·&nbsp; Suin Lee<sup>\*</sup> &nbsp;·&nbsp; Hyunjung Shim<sup>†</sup>

KAIST AI

<sup>\*</sup>Equal contribution &nbsp;·&nbsp; <sup>†</sup>Corresponding author

<a href="https://adios42.github.io/The_Geometry_of_Identity_AAAI27-/"><img src="https://img.shields.io/badge/Project-Page-6E56CF.svg"></a>
<a href="https://arxiv.org/abs/2612.33904"><img src="https://img.shields.io/badge/arXiv-2612.33904-b31b1b.svg"></a>
<a href="https://adios42.github.io/The_Geometry_of_Identity_AAAI27-/#video"><img src="https://img.shields.io/badge/Demo-Video-2EA44F.svg"></a>

</div>

https://github.com/user-attachments/assets/7aa7a1e0-ee10-4c9b-b545-19d0b84c0963

<p align="center"><em>Every Gaussian carries a discrete identity, including occluded and interior ones, so an object can be
selected, extracted or removed as one complete set of Gaussians.</em></p>

This repository is the official PyTorch code of the paper.

## News & Updates
  - [x] The paper is on [arXiv](https://arxiv.org/abs/2612.33904).
  - [x] Our code is released!
  - [x] The [project page](https://adios42.github.io/The_Geometry_of_Identity_AAAI27-/) is online, with the teaser and the demo video.
  - [x] The paper is accepted to AAAI 2027.

## Overview

<p align="center">
  <img src="assets/method_overview.jpg" width="100%" alt="Method overview: scene representation, geometry-aware 2D pixel to 3D Gaussian correspondence, evidence-guided lifting and in-scene identity completion">
</p>

Every Gaussian carries a discrete instance id, lifted from per-view 2D masks without any feature field. A geometry
warm-up (30k iterations of RGB + normal training) first gives the surface the labels are attached to. The method then
has four parts:

  1. **Discrete identity per Gaussian.** Each Gaussian stores an integer instance id, or 0 while it is unassigned. Masks
     are rendered by taking the argmax over per-identity weights, so identities never blend across objects and no
     clustering is needed.
  2. **Geometry-guided pixel–Gaussian correspondence.** The rendered median depth anchors each mask pixel to a thin shell
     of K = 7 Gaussians on the surface, so the 2D evidence lands on the object surface instead of on whichever Gaussians
     dominate the rendered color.
  3. **Evidence-guided lifting.** The current labels are rendered into each view, and the mask ids of the view, which are
     not consistent across views, are aligned to them by IoU matching. Evidence is accumulated per Gaussian over the
     views, visited in nearest-neighbor order. Only well-supported identities are committed, and a Gaussian keeps its id
     when the vote weight is too small. Instances nested in or barely separated from another are merged at the end.
  4. **In-scene identity completion.** An entropy gate keeps the decisively voted Gaussians as seeds. A per-scene MLP
     classifier trained on the seeds predicts, from 3D position and color, the identity of the remaining (query)
     Gaussians, including occluded and interior ones.

## Results

### What rendered masks cannot see

<p align="center">
  <img src="assets/motivation.jpg" width="100%" alt="Mip-NeRF 360 counter with and without identity completion: rendered 2D masks, per-Gaussian labels and a close-up of the unlabeled Gaussians">
</p>

Our model with and without identity completion on the Mip-NeRF 360 counter scene. Both share the same Gaussians and differ
only in their per-Gaussian labels. The rendered 2D masks look almost the same, yet without completion 33% of the Gaussians
have no identity (gray), like those in the close-up, which completion assigns to the pitcher and the bowl. Across the
eight LERF-Mask and Mip-NeRF 360 scenes, completion labels 31–66% of the Gaussians while rendered 2D mIoU changes by at
most 0.02 (Supplementary Table S4). This is why the Replica results score the Gaussians themselves, in 3D
(see [Evaluation](#3-evaluation)).

### Rendered segmentation vs. baselines

<p align="center">
  <img src="assets/qualitative.jpg" width="100%" alt="Rendered instance masks of Gaussian Grouping, SAGA, SemanticFoam and ours on ramen, teatime and bonsai">
</p>

Rendered instance masks on LERF-Mask (ramen, teatime) and Mip-NeRF 360 (bonsai). Ours keeps each object as one instance,
whereas Gaussian Grouping splits the glass, SAGA splits off the legs of the sheep, and Gaussian Grouping and SemanticFoam
split off the bonsai trunk. More scenes, with a slider against each baseline, are on the
[project page](https://adios42.github.io/The_Geometry_of_Identity_AAAI27-/#results).

## 1. Environment Setting and Dataset Preparation

### Environment

```bash
git clone https://github.com/SaintExup3ry/GAIN-GS.git
cd GAIN-GS
bash scripts/setup_env.sh          # conda env "discrete_gs": Python 3.8, PyTorch 2.3.1 + CUDA 12.1, CUDA extensions
conda activate discrete_gs
```

The CUDA extensions are the RaDe-GS rasterizer (`submodules/diff-gaussian-rasterization_radeg`, which also returns, per
pixel, the Gaussians that render the instance ids and the Gaussians around the median depth used by the voting),
`simple-knn` and `warp-patch-ncc`.

### Datasets

Each scene is a COLMAP reconstruction (`images/`, `sparse/0/`) plus the 2D masks used for training and the labels used
for evaluation. All four datasets are built from publicly released data; our own processing is only the COLMAP model
from the GT camera poses (Replica, Messy Rooms) and the label-format conversion. The COLMAP steps need
[COLMAP](https://colmap.github.io/) (3.8+; run its GPU mode on the host, not inside Docker).

**LERF-Mask** (figurines, ramen, teatime) and **Mip-NeRF 360** (bonsai, counter, garden, kitchen, room): instance masks
per object, no semantic classes.
  - Images and COLMAP models: the LERF-Mask scenes of [Gaussian Grouping](https://github.com/lkeab/gaussian-grouping)
    (e.g. [figurines.zip](https://huggingface.co/mqye/Gaussian-Grouping/resolve/main/data/lerf_mask/figurines.zip)) and
    the original [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) scenes (`images_4/` renamed to `images/`, `sparse/0/`).
  - Training masks: our per-view 2D masks (`object_mask_perview/`), generated with SAM for every view independently,
    following Gaussian Grouping. Download: [object_mask_perview.zip](https://drive.google.com/file/d/1qo-_ylR_eRv17GuOOnIuYU0z-RPM51-c/view?usp=sharing) and unzip it in `data/`.
  - Evaluation masks: the per-object masks of [SemanticFoam](https://github.com/AmrMSharafeldin/semanticfoam)
    ([Google Drive](https://drive.google.com/drive/folders/1iWyFPLfbhGgq-yfzaWqLflM68R-otFSp?usp=drive_link),
    `segmentation_labels/`).

The per-view masks are the masks before tracking: their ids are not consistent across views, and our method does not
need them to be, so no video tracker (e.g. DEVA) is required. The DEVA-tracked masks used by Gaussian Grouping and
SemanticFoam (`object_mask/` in the SemanticFoam Drive) can be used instead with `MASK=object_mask`.
```
data/
├── lerf/<scene>/
│   ├── images/  sparse/
│   ├── object_mask_perview/        per-view 2D instance masks used for training
│   └── segmentation_labels/masks/  evaluation masks of the annotated objects
└── mipnerf360/<scene>/             same layout
```

**Replica** (office_0, office_2-4, room_0-2): GT 2D instance masks for training (instance only, no semantic classes);
the Gaussians are evaluated in 3D against the GT mesh. Download
  - the Replica renders of [Semantic-NeRF](https://github.com/Harry-Zhi/semantic_nerf)
    ([Dropbox](https://www.dropbox.com/sh/9yu1elddll00sdl/AAC-rSJdLX0C6HhKXGKMOIija?dl=0), `<scene>.zip`) to
    `data/replica/raw/from_semantic_nerf/<scene>/Sequence_1/` (images, depth, poses),
  - the Replica data of [DM-NeRF](https://github.com/vLAR-group/DM-NeRF)
    ([replica.zip](https://www.dropbox.com/s/t1bref0zrmbq1gl/replica.zip?dl=0)) to `data/replica/raw/from_dm_nerf/<scene>/`
    (GT 2D instance masks, camera trajectories),
  - the [Replica dataset](https://github.com/facebookresearch/Replica-Dataset) (`./download.sh data/replica/replica_v1`)
    for the GT meshes,

and build the scenes (the preprocessing of [Panoptic Lifting](https://github.com/nihalsid/panoptic-lifting); every 4th
frame is a test frame):
```bash
python tools/preprocess_replica.py --raw_root data/replica/raw --replica_v1 data/replica/replica_v1 --out_root data/replica_preprocess
for s in office_0 office_2 office_3 office_4 room_0 room_1 room_2; do
  python tools/convert_meta.py -s data/replica_preprocess/$s --dataset replica_preprocess --use_gt_poses --triangulate \
      --metadata_path data/replica_preprocess/$s/pose --camera PINHOLE
done
```
```
data/replica_preprocess/<scene>/
├── images/  sparse/  splits.json
└── instance/                       2D instance masks used for training
```
The 3D evaluation on Replica also reads the GT mesh (`data/replica/replica_v1/<scene>/habitat/`) and camera trajectories
(`data/replica/raw/from_dm_nerf/<scene>/traj_w_c.txt`); see [evaluation/EVAL3D.md](evaluation/EVAL3D.md).

**Messy Rooms (MOS)** (large_corridor and old_room, each with 25 / 50 / 100 / 500 objects): Detic labels for training.
Download the Messy Rooms dataset of [Contrastive Lift](https://github.com/yashbhalgat/Contrastive-Lift)
([Figshare](https://figshare.com/s/b195ce8bd8eafe79762b)) to `data/mos/`; it already contains the Detic predictions
and the ground truth. Then convert the Detic labels to PNG, write the train/test split (the last 20% of the frames are
test frames, as in Contrastive Lift) and build the COLMAP models:
```bash
python tools/convert_npy_to_png.py --data_root data/mos --src_folder detic_semantic --dst_folder detic_semantic_obj
python tools/convert_npy_to_png.py --data_root data/mos --src_folder detic_instance --dst_folder detic_instance_obj
python tools/make_mos_splits.py --data_root data/mos
for s in data/mos/*/; do
  cp -r $s/color $s/images
  python tools/convert_meta.py -s $s --dataset mos --use_gt_poses --triangulate --metadata_path $s/metadata.json --camera PINHOLE
done
```
```
data/mos/<scene>/
├── images/  sparse/  splits.json
├── detic_semantic_obj/  detic_instance_obj/   Detic 2D labels used for training
└── semantic/  instance/                       ground truth for evaluation
```

## 2. Reproducing the Results

Every result of the paper is reproduced from scratch (geometry warm-up included) by one training and one evaluation
script per experiment:

| Result | Datasets | Train | Evaluate | Metrics |
|---|---|---|---|---|
| Object-centric segmentation | LERF-Mask | `scripts/train_lerf.sh` | `scripts/eval_lerf.sh` | mIoU, mAcc |
| Object-centric segmentation | Mip-NeRF 360 | `scripts/train_mipnerf360.sh` | `scripts/eval_mipnerf360.sh` | mIoU, mAcc |
| Panoptic segmentation | Messy Rooms | `scripts/train_mos.sh` | `scripts/eval_mos.sh` | mIoU, PQ<sup>scene</sup> (SQ, RQ) |
| 3D Gaussian-level results | Replica | `scripts/train_replica.sh` | `scripts/eval_replica.sh` | point accuracy, Chamfer distance, 3D mIoU / Acc / PQ |

All of them in sequence:
```bash
GPUS=0,1 bash scripts/reproduce_all.sh
```

### Training

```bash
GPUS=0,1 bash scripts/train_lerf.sh
GPUS=0,1 bash scripts/train_mipnerf360.sh
GPUS=0,1 bash scripts/train_mos.sh
GPUS=0,1 bash scripts/train_replica.sh
```
Each script trains every scene of its dataset with the setting of the paper, two scenes in parallel (one per GPU of
`GPUS`; with a single GPU the scenes run one after another). Training runs 50k iterations: the geometry warm-up (30k)
followed by evidence-guided lifting, semantic consensus (Messy Rooms) and identity completion. LERF-Mask, Mip-NeRF 360
and Replica are trained on 2D instance masks only; Messy Rooms also uses the Detic semantic labels.

`DATA` and `OUT` override the dataset and output roots (defaults: `./data/lerf`, `./data/mipnerf360`,
`./data/mos`, `./data/replica_preprocess`; `./output/{lerf,mipnerf360,mos,replica}`). To start from warm-up Gaussians instead of
training them, set `WARMUP` to a directory with `<scene>/point_cloud.ply`, e.g.
```bash
GPUS=0 WARMUP=./warmup/replica OUT=./output/replica bash scripts/train_replica.sh
```

A model directory (e.g. `output/replica/room_0_test/`) holds the Gaussians with their labels
(`point_cloud/iteration_*.ply`, `instance_id` and `semantic_id` per Gaussian). A single scene can be trained with
`train.py` and the arguments of the scripts; `python train.py --help` lists all of them.

## 3. Evaluation

```bash
GPUS=0,1 bash scripts/eval_lerf.sh         # object-centric segmentation, LERF-Mask
GPUS=0,1 bash scripts/eval_mipnerf360.sh   # object-centric segmentation, Mip-NeRF 360
GPUS=0,1 bash scripts/eval_mos.sh          # panoptic segmentation, Messy Rooms
bash scripts/eval_replica.sh               # 3D Gaussian-level results (CPU)
```
Each script reads the models from the same `OUT` as the training script.

  - **Object-centric segmentation** (`eval_lerf.sh`, `eval_mipnerf360.sh`): renders the test views (`render.py`) and
    computes the IoU and accuracy of the annotated objects (`evaluation/evaluate_ovs.py`). Per-scene results and the
    mean are written to `output/{lerf,mipnerf360}/eval_results.txt`.
  - **Panoptic segmentation** (`eval_mos.sh`): renders the semantic and instance ids of the test views
    (`render.py --MOS`) and computes semantic mIoU and PQ<sup>scene</sup> / SQ / RQ (`evaluation/evaluate.py`).
    Per-scene results and the mean over the 8 scenes are written to `output/mos/eval_results.txt`.
  - **3D Gaussian-level results** (`eval_replica.sh`): evaluates the Gaussians themselves against the Replica GT mesh,
    without rendering: alignment to the mesh frame, per-point accuracy and per-instance Chamfer distance, and
    Hungarian-matched 3D mIoU / Acc / PQ. See [evaluation/EVAL3D.md](evaluation/EVAL3D.md).

One model can also be evaluated directly:
```bash
python render.py -m output/lerf/ramen_test
python -m evaluation.evaluate_ovs -m output/lerf/ramen_test -s data/lerf/ramen
python render.py -m output/mos/large_corridor_25_test --MOS
python -m evaluation.evaluate --root_path data/mos/large_corridor_25 --exp_path output/mos/large_corridor_25_test/eval_render
```

## 4. Applications

Since every Gaussian has one instance id, an object is extracted or removed by keeping or deleting its Gaussians:
```bash
python -m applications.object_extract_render -m output/lerf/ramen_test --extract_ids 26
python -m applications.object_removal_render -m output/lerf/ramen_test --remove_ids 26
```
The renders are written to `<model>/object_extract_render/` and `<model>/object_removal_render/`.

The ids are the per-Gaussian `instance_id`s, which `render.py` also writes for every test view. To find the id of an
object, locate it in the colored map `<model>/eval_render/pred_surrogateid_vis/<frame>.png` and read the id at one of
its pixels `(x, y)` from the label map of the same frame:
```bash
python -c "import sys, numpy as np; from PIL import Image; x, y = map(int, sys.argv[2:]); print(np.array(Image.open(sys.argv[1]))[y, x])" \
    output/lerf/ramen_test/eval_render/pred_surrogateid/<frame>.png <x> <y>
```

## Code Structure

```
.
├── train.py                  training: warm-up -> evidence-guided lifting -> semantic consensus -> identity completion
├── render.py                 test-view renders of the semantic and instance ids
├── arguments/                model / pipeline / optimization arguments
├── scene/                    GaussianModel (per-Gaussian semantic and instance ids), cameras, dataset readers
├── gaussian_renderer/        rasterizer wrapper
├── utils/                    losses, graphics and image helpers
├── util/                     camera math, panoptic quality, metrics
├── evaluation/               2D and 3D evaluation
├── applications/             object extraction and removal
├── tools/                    dataset preprocessing: COLMAP from GT poses, Replica scenes, Messy Rooms labels and splits
├── submodules/               CUDA extensions
├── scripts/                  environment, training and evaluation entry points
└── assets/                   README figures
```

## Acknowledgement

The code builds on 3D Gaussian Splatting and RaDe-GS, and uses the label mappings and preprocessing of Panoptic Lifting.
We sincerely appreciate the following works:
  - [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
  - [RaDe-GS](https://github.com/BaowenZ/RaDe-GS)
  - [PGSR](https://github.com/zju3dv/PGSR)
  - [Panoptic Lifting](https://github.com/nihalsid/panoptic-lifting)
  - [Gaussian Grouping](https://github.com/lkeab/gaussian-grouping)
  - [Detic](https://github.com/facebookresearch/Detic)

and the datasets of [SemanticFoam](https://github.com/AmrMSharafeldin/semanticfoam),
[Contrastive Lift](https://github.com/yashbhalgat/Contrastive-Lift), [Semantic-NeRF](https://github.com/Harry-Zhi/semantic_nerf),
[DM-NeRF](https://github.com/vLAR-group/DM-NeRF), [Replica](https://github.com/facebookresearch/Replica-Dataset),
[LERF](https://www.lerf.io/) and [Mip-NeRF 360](https://jonbarron.info/mipnerf360/).

## License

This project builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and is released under
its [Gaussian-Splatting License](LICENSE.md), for non-commercial research and evaluation use only.

## Citation

```bibtex
@article{lee2026geometry,
  title={The Geometry of Identity: Geometry-Anchored Instance Segmentation for Every Gaussian},
  author={Lee, Jinwoo and Lee, Suin and Shim, Hyunjung},
  journal={arXiv preprint arXiv:2612.33904},
  year={2026}
}
```
