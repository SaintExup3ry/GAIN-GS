"""
Render test/train views after removing Gaussians with specified instance IDs.
Saves clean, label-free individual images: before/ (original) and after/ (removed).

Usage:
    python -m applications.object_removal_render -m <model_path> --remove_ids 5 9 [--iteration -1] [--split test]

Output:
    <model_path>/object_removal_render/ids_<N>_<N>/iteration_<N>/test/
        ├── before/<frame>.png   -- original scene
        └── after/<frame>.png    -- scene with instance(s) removed
    (+ before/seg, after/seg if --render_seg)
"""

import os
import copy
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from argparse import ArgumentParser

from scene import Scene
from gaussian_renderer import render, GaussianModel
from arguments import ModelParams, PipelineParams, get_combined_args
from utils.general_utils import safe_state
from train import get_instance_pred, visualize_obj


def render_to_numpy(view, gaussians, pipeline, background):
    with torch.no_grad():
        pkg = render(view, gaussians, pipeline, background)
        rgb = pkg["render"]
        return (rgb.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)


def render_seg_to_numpy(view, gaussians, pipeline, background, n_obj, n_med):
    """Colorized instance-id map (same colormap as eval_render/pred_surrogateid_vis)."""
    with torch.no_grad():
        pkg = render(view, gaussians, pipeline, background,
                     num_obj_slots=n_obj, num_median_slots=n_med)
        inst_pred = get_instance_pred(gaussians, pkg["gaussian_ids"], pkg["gaussian_weights"])
        inst_np = inst_pred.cpu().numpy().astype(np.int64)
        return visualize_obj(inst_np)  # (H, W, 3) uint8 RGB


def apply_instance_removal(gaussians, remove_ids):
    instance_ids = gaussians._instance_dc.squeeze(-1)
    remove_tensor = torch.tensor(remove_ids, dtype=instance_ids.dtype, device=instance_ids.device)
    keep_mask = ~torch.isin(instance_ids, remove_tensor)

    n_removed = (~keep_mask).sum().item()
    print(f"Removing {n_removed} / {keep_mask.shape[0]} Gaussians with instance_id in {remove_ids}")

    gaussians._xyz              = torch.nn.Parameter(gaussians._xyz[keep_mask])
    gaussians._features_dc      = torch.nn.Parameter(gaussians._features_dc[keep_mask])
    gaussians._features_rest    = torch.nn.Parameter(gaussians._features_rest[keep_mask])
    gaussians._opacity          = torch.nn.Parameter(gaussians._opacity[keep_mask])
    gaussians._scaling          = torch.nn.Parameter(gaussians._scaling[keep_mask])
    gaussians._rotation         = torch.nn.Parameter(gaussians._rotation[keep_mask])
    gaussians._semantic_dc      = gaussians._semantic_dc[keep_mask]
    gaussians._instance_dc      = gaussians._instance_dc[keep_mask]
    gaussians.object_confidence = gaussians.object_confidence[keep_mask]
    gaussians.filter_3D         = gaussians.filter_3D[keep_mask]

    print(f"Remaining Gaussians: {keep_mask.sum().item()}")


def render_views(views, gaussians_before, gaussians_after, pipeline, background, out_dir,
                 render_seg=False, n_obj=10, n_med=10):
    before_dir = os.path.join(out_dir, "before")
    after_dir  = os.path.join(out_dir, "after")
    os.makedirs(before_dir, exist_ok=True)
    os.makedirs(after_dir, exist_ok=True)
    if render_seg:
        os.makedirs(os.path.join(before_dir, "seg"), exist_ok=True)
        os.makedirs(os.path.join(after_dir, "seg"), exist_ok=True)
    for view in tqdm(views, desc=f"Rendering [{os.path.basename(out_dir)}]"):
        before_np = render_to_numpy(view, gaussians_before, pipeline, background)
        after_np  = render_to_numpy(view, gaussians_after,  pipeline, background)
        Image.fromarray(before_np).save(os.path.join(before_dir, f"{view.image_name}.png"))
        Image.fromarray(after_np).save(os.path.join(after_dir, f"{view.image_name}.png"))
        if render_seg:
            seg_before = render_seg_to_numpy(view, gaussians_before, pipeline, background, n_obj, n_med)
            seg_after  = render_seg_to_numpy(view, gaussians_after,  pipeline, background, n_obj, n_med)
            Image.fromarray(seg_before).save(os.path.join(before_dir, "seg", f"{view.image_name}.png"))
            Image.fromarray(seg_after).save(os.path.join(after_dir, "seg", f"{view.image_name}.png"))
    print(f"Saved {len(views)} before/after images to {out_dir}"
          + (" (+ seg maps in before/seg, after/seg)" if render_seg else ""))


def filter_frames(cams, frames):
    """Keep only cameras whose image_name is in `frames` (no filtering if frames is None)."""
    if not frames:
        return cams
    frame_set = set(frames)
    return [c for c in cams if c.image_name in frame_set]


def main(dataset, iteration, pipeline, split, remove_ids, render_seg, frames):
    # Load original scene (before removal)
    gaussians_before = GaussianModel(dataset.sh_degree)
    dataset.eval = True
    scene = Scene(dataset, gaussians_before, load_iteration=iteration, shuffle=False)
    loaded_iter = scene.loaded_iter
    print(f"Loaded iteration: {loaded_iter}")

    # Deep-copy and apply removal
    gaussians_after = copy.deepcopy(gaussians_before)
    apply_instance_removal(gaussians_after, remove_ids)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    n_obj = getattr(dataset, "num_obj_slots", 10)
    n_med = getattr(dataset, "num_median_slots", 10)

    ids_tag = "_".join(str(i) for i in sorted(remove_ids))
    base_out = os.path.join(dataset.model_path, "object_removal_render", f"ids_{ids_tag}", f"iteration_{loaded_iter}")

    if split in ("test", "all"):
        test_cams = filter_frames(scene.getTestCameras(), frames)
        if test_cams:
            render_views(test_cams, gaussians_before, gaussians_after, pipeline, background,
                         os.path.join(base_out, "test"), render_seg, n_obj, n_med)
        else:
            print("No test cameras found (after frame filter).")

    if split in ("train", "all"):
        train_cams = filter_frames(scene.getTrainCameras(), frames)
        if train_cams:
            render_views(train_cams, gaussians_before, gaussians_after, pipeline, background,
                         os.path.join(base_out, "train"), render_seg, n_obj, n_med)
        else:
            print("No train cameras found (after frame filter).")


if __name__ == "__main__":
    parser = ArgumentParser(description="Render with selected instances removed (clean before/after images)")
    model    = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int,
                        help="Checkpoint iteration to load (-1 = latest)")
    parser.add_argument("--split", default="test", choices=["test", "train", "all"])
    parser.add_argument("--remove_ids", nargs="+", type=int, required=True,
                        help="Instance IDs to remove, e.g. --remove_ids 5 9")
    parser.add_argument("--render_seg", action="store_true",
                        help="Also render colorized instance segmentation maps (before|after) "
                             "into a seg/ subfolder, same colormap as pred_surrogateid_vis.")
    parser.add_argument("--frames", nargs="+", default=None,
                        help="Only render these frames by image_name, e.g. --frames frame_00081. Default: all.")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)

    print(f"Model: {args.model_path}  |  iteration: {args.iteration}  |  remove_ids: {args.remove_ids}")
    safe_state(args.quiet)
    main(model.extract(args), args.iteration, pipeline.extract(args), args.split,
         args.remove_ids, args.render_seg, args.frames)
