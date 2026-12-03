"""
Render pred_semantics/ and pred_surrogateid/ from a trained scene,
in the format expected by evaluate.py.

Usage (MOS):
    python render.py -m <model_path> --MOS [--iteration -1]

Usage (ScanNet):
    python render.py -m <model_path> [--iteration -1]

Output under <model_path>/eval_render/:
    pred_semantics/<frame_id>.png   -- semantic label (uint8 or uint16 PNG)
    pred_surrogateid/<frame_id>.png -- instance label (uint16 PNG)
"""

import os
import re
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from argparse import ArgumentParser

from scene import Scene
from gaussian_renderer import render, GaussianModel
from arguments import ModelParams, PipelineParams, get_combined_args
from utils.general_utils import safe_state

from train import get_semantic_pred, get_instance_pred, get_image_id_from_name, visualize_obj


def _save_label_png(arr: np.ndarray, path: str):
    """Save a 2-D integer label map as PNG (uint8 if values fit, else uint16)."""
    if arr.max() <= 255:
        Image.fromarray(arr.astype(np.uint8), mode="L").save(path)
    else:
        # PIL mode 'I;16' stores 16-bit grayscale
        img = Image.fromarray(arr.astype(np.int32), mode="I")
        img = img.convert("I;16")
        img.save(path)


def _load_gt_sem_vis(root_path, frame_id, is_mos):
    """GT semantic을 colorize해서 RGB numpy로 반환."""
    if is_mos:
        path = os.path.join(root_path, "semantic", f"{frame_id:05d}.npy")
        arr = np.load(path).astype(np.int64)
    else:
        path = os.path.join(root_path, "rs_semantics", f"{frame_id}.png")
        arr = np.array(Image.open(path)).astype(np.int64)
    return visualize_obj(arr)



def render_for_eval(model_path, iteration, views, gaussians, pipeline,
                    background, num_obj_slots, num_median_slots, is_mos,
                    root_path=None, grid_cols=4):
    sem_dir      = os.path.join(model_path, "eval_render", "pred_semantics")
    inst_dir     = os.path.join(model_path, "eval_render", "pred_surrogateid")
    sem_vis_dir  = os.path.join(model_path, "eval_render", "pred_semantics_vis")
    inst_vis_dir = os.path.join(model_path, "eval_render", "pred_surrogateid_vis")
    for d in [sem_dir, inst_dir, sem_vis_dir, inst_vis_dir]:
        os.makedirs(d, exist_ok=True)

    sem_pairs = []   # (pred_vis | gt_vis) per frame

    with torch.no_grad():
        for view in tqdm(views, desc="Rendering for eval"):
            pkg = render(view, gaussians, pipeline, background,
                         num_obj_slots=num_obj_slots,
                         num_median_slots=num_median_slots)
            slot_ids = pkg["gaussian_ids"]     # (K, H, W)
            slot_w   = pkg["gaussian_weights"] # (K, H, W)

            sem_pred  = get_semantic_pred(gaussians, slot_ids, slot_w)   # (H, W) long
            inst_pred = get_instance_pred(gaussians, slot_ids, slot_w)   # (H, W) long

            sem_np  = sem_pred.cpu().numpy().astype(np.int32)
            inst_np = inst_pred.cpu().numpy().astype(np.int32)

            if is_mos:
                disk = np.zeros_like(sem_np)
                disk[sem_np == 1] = 1
                disk[sem_np == 2] = 0
                sem_np = disk

            if is_mos:
                frame_id = get_image_id_from_name(view.image_name)
                fname = f"{frame_id:05d}.png"
            else:
                frame_id = view.image_name
                fname = f"{view.image_name}.png"
            _save_label_png(sem_np,  os.path.join(sem_dir,  fname))
            _save_label_png(inst_np, os.path.join(inst_dir, fname))

            sem_vis  = visualize_obj(sem_np.astype(np.int64))
            inst_vis = visualize_obj(inst_np.astype(np.int64))
            Image.fromarray(inst_vis, "RGB").save(os.path.join(inst_vis_dir, fname))

            # pred_vis (left) | GT_vis (right) per frame
            if root_path is not None:
                try:
                    gt_vis = _load_gt_sem_vis(root_path, frame_id, is_mos)
                    H, W = sem_vis.shape[:2]
                    if gt_vis.shape[:2] != (H, W):
                        gt_vis = np.array(Image.fromarray(gt_vis).resize((W, H), Image.NEAREST))
                    frame_vis = np.concatenate([sem_vis, gt_vis], axis=1)
                except FileNotFoundError:
                    frame_vis = sem_vis
            else:
                frame_vis = sem_vis
            Image.fromarray(frame_vis, "RGB").save(os.path.join(sem_vis_dir, fname))

    print(f"Saved to {os.path.join(model_path, 'eval_render')}")


def main(dataset, iteration, pipeline, is_mos):
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    n_obj = getattr(dataset, "num_obj_slots", 10)
    n_med = getattr(dataset, "num_median_slots", 10)

    test_cams = scene.getTestCameras()
    if len(test_cams) == 0:
        print("No test cameras found, using train cameras instead.")
        test_cams = scene.getTrainCameras()

    render_for_eval(dataset.model_path, scene.loaded_iter, test_cams,
                    gaussians, pipeline, background, n_obj, n_med, is_mos,
                    root_path=dataset.source_path)


if __name__ == "__main__":
    parser = ArgumentParser(description="Render pred_semantics and pred_surrogateid for evaluation")
    model    = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--MOS", action="store_true", help="MOS dataset mode (remap labels to disk labels)")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    print("Rendering for eval:", args.model_path)

    safe_state(args.quiet)
    main(model.extract(args), args.iteration, pipeline.extract(args), args.MOS)
