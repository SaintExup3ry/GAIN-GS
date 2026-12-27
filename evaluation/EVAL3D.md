# 3D Gaussian-level instance evaluation

## 0. What this evaluation measures
The PLY of a trained model stores a discrete instance id (`instance_id`) for every Gaussian.
This evaluation compares **the 3D points (Gaussians) themselves directly against the Replica GT mesh**. Instead of
rendering to 2D and comparing views (NVS-style), each Gaussian is attached to the nearest face of the GT mesh and that
face's `object_id` is used as its GT label. In other words, it is a point-level 3D instance segmentation evaluation.

There are three scripts, and they **must run in this order: alignment first, then the metrics**.

- `evaluation/eval3d_align.py`: alignment (required first). Computes the COLMAP → Replica habitat-mesh transform and
  **saves** `eval3d/align.json` in each model folder.
- `evaluation/eval3d_acc_chamfer.py`: per-point accuracy + per-instance Chamfer distance.
- `evaluation/eval_gaussian3d.py`: mIoU / Acc / PQ with Hungarian matching (single scene).
  `evaluation/run_eval3d_all.py` is the batch driver over all 7 scenes.

---

## 1. Inputs (fixed paths for the 7 Replica scenes)
The scripts build the GT paths below from the scene name; they must exist beforehand.

- Model: `<model_root>/<scene><suffix>/point_cloud/iteration_*/point_cloud.ply`
- GT mesh: `data/replica/replica_v1/<scene>/habitat/mesh_semantic.ply`
- GT label map: `data/replica/replica_v1/<scene>/habitat/info_semantic.json`
- Camera trajectory (for alignment): `data/replica/raw/from_dm_nerf/<scene>/traj_w_c.txt`
- COLMAP poses (for alignment): `data/replica_preprocess/<scene>/sparse/0/images.bin`

The scene list is fixed to 7: office_0, office_2, office_3, office_4, room_0, room_1, room_2.
Model folders are named `<scene><suffix>` (default `--model_root output/replica --suffix _test` → `output/replica/room_2_test`,
as written by `scripts/train_replica.sh`). The models are trained on GT instance masks, so every non-void GT object is
evaluated.

---

## 2. STEP 1 — Alignment (required, once per new model folder)
This step creates `align.json`. The NN_median table it prints is a sanity check of the alignment quality;
**what matters is the file it writes**. The two later scripts do not work without align.json.

```bash
# all 7 scenes
python -m evaluation.eval3d_align --model_root output/replica --suffix _test

# a single scene
python -m evaluation.eval3d_align --model_root output/replica --suffix _test --scene room_2
```

An NN_median above 5 cm is flagged `*** BAD ***`, but for scenes with many low-opacity floaters (e.g. room_0) the
alignment itself is fine and the opacity gate of the later steps filters them out. A cam_resid of 0.0000 means the
camera alignment is exact.

> If align.json already exists, skip this step and start from STEP 2.

---

## 3. STEP 2-A — Per-point accuracy + Chamfer (`evaluation/eval3d_acc_chamfer.py`)
Instead of a per-GT-object average (mIoU), this reports only **point-level accuracy** and the **per-instance Chamfer
distance**.
- Each predicted instance is mapped to the most frequent GT object among its points (dominant GT).
- `point_acc` = fraction of all valid Gaussians with `dominant_gt(pred) == actual gt`.
- `mean_CD(m)` = mean symmetric Chamfer distance (metres) between the points of a predicted instance and the mesh points
  of the GT object it is mapped to.

```bash
python -m evaluation.eval3d_acc_chamfer --model_root output/replica --suffix _test

# a single scene / opacity-weighted accuracy
python -m evaluation.eval3d_acc_chamfer --model_root output/replica --suffix _test --scene room_2
python -m evaluation.eval3d_acc_chamfer --model_root output/replica --suffix _test --weight opacity
```

Output: a per-scene `point_acc / n_inst / mean_CD(m) / n_valid` table + MEAN on screen.
Saved: `<model_dir>/eval3d/acc_chamfer.json` for each model (including the full per-instance Chamfer values).

---

## 4. STEP 2-B — mIoU / Acc / PQ (`evaluation/eval_gaussian3d.py`, batch: `evaluation/run_eval3d_all.py`)
Predicted clusters and GT objects are matched 1:1 with the Hungarian algorithm (IoU ≥ τ) to give object-level metrics.
mIoU is the mean IoU over GT objects, so it is sensitive to over-segmentation and merging.

### Batch over the 7 scenes (the usual way)
```bash
python -m evaluation.run_eval3d_all --model_root output/replica --suffix _test
```
Run after STEP 2-A (Acc / CD are read from `acc_chamfer.json`). Coverage GT set, τ=0.5, floater gate on.
Output: the Table 3 rows, Acc / mIoU / PQ / CD per scene and for Office / Room / Mean, on screen and in
`<model_root>/eval_results.txt`.
Saved: `<model_dir>/eval3d/metrics_all.json` for each model.

### A single scene directly (paths must be given explicitly)
```bash
python -m evaluation.eval_gaussian3d \
  --model_dir output/replica/room_2_test \
  --gt_mesh data/replica/replica_v1/room_2/habitat/mesh_semantic.ply \
  --info_json data/replica/replica_v1/room_2/habitat/info_semantic.json \
  --gt_set coverage --iou_thresh 0.5 --weight none
```
Main options: `--gt_set {coverage,nonvoid}`, `--iou_thresh 0.5|0.25`, `--weight {none,opacity}`.
Saved: `metrics_<tag>.json`.

---

## 5. Full run from scratch
```bash
OUT=output/replica bash scripts/eval_replica.sh
```
which runs
```bash
DIR=output/replica ; SUF=_test
python -m evaluation.eval3d_align        --model_root $DIR --suffix $SUF   # 1) create align.json
python -m evaluation.eval3d_acc_chamfer  --model_root $DIR --suffix $SUF   # 2) point_acc + Chamfer
python -m evaluation.run_eval3d_all      --model_root $DIR --suffix $SUF   # 3) mIoU / Acc / PQ
```

---

## 6. Common pitfalls
- **Error about a missing `align.json`** → STEP 1 (`evaluation/eval3d_align.py`) has not been run. Run it once.
- **`--suffix` mismatch** → the model folders must be `<scene><suffix>`; match `--suffix` to the actual folder names.
- **Shared parameters**: opacity_thr=0.5, max_dist=3×medianNN(opac>0.5), seed=42 (fixed).
