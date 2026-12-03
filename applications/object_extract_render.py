"""
Render test/train views with ONLY the specified instance IDs kept (object extraction).
Everything else is removed and the scene is composited over a WHITE background, so the
selected object(s) appear isolated on white.

Usage:
    python -m applications.object_extract_render -m <model_path> --extract_ids 51 [--iteration -1] [--split test] [--render_seg]

Output:
    <model_path>/object_extract_render/ids_<N>_<N>/iteration_<N>/test/  -- single extracted-object PNGs
    (+ seg/ if --render_seg)
"""

import os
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


def apply_instance_extract(gaussians, keep_ids):
    """Keep ONLY Gaussians whose instance_id is in keep_ids; drop everything else."""
    instance_ids = gaussians._instance_dc.squeeze(-1)
    keep_tensor = torch.tensor(keep_ids, dtype=instance_ids.dtype, device=instance_ids.device)
    keep_mask = torch.isin(instance_ids, keep_tensor)

    print(f"Extracting {keep_mask.sum().item()} / {keep_mask.shape[0]} Gaussians "
          f"with instance_id in {keep_ids}")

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

    if keep_mask.sum().item() == 0:
        print("WARNING: no Gaussians matched the requested ids — output will be blank white.")


def render_views(views, gaussians, pipeline, background, out_dir, render_seg=False,
                 n_obj=10, n_med=10):
    os.makedirs(out_dir, exist_ok=True)
    seg_dir = os.path.join(out_dir, "seg")
    if render_seg:
        os.makedirs(seg_dir, exist_ok=True)
    for view in tqdm(views, desc=f"Extracting [{os.path.basename(out_dir)}]"):
        rgb_np = render_to_numpy(view, gaussians, pipeline, background)
        Image.fromarray(rgb_np).save(os.path.join(out_dir, f"{view.image_name}.png"))
        if render_seg:
            seg_np = render_seg_to_numpy(view, gaussians, pipeline, background, n_obj, n_med)
            Image.fromarray(seg_np).save(os.path.join(seg_dir, f"{view.image_name}.png"))
    print(f"Saved {len(views)} extracted images to {out_dir}"
          + (f" (+ seg maps in {seg_dir})" if render_seg else ""))


def filter_frames(cams, frames):
    """Keep only cameras whose image_name is in `frames` (no filtering if frames is None)."""
    if not frames:
        return cams
    frame_set = set(frames)
    return [c for c in cams if c.image_name in frame_set]


def main(dataset, iteration, pipeline, split, extract_ids, render_seg, bg, frames):
    gaussians = GaussianModel(dataset.sh_degree)
    dataset.eval = True
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
    loaded_iter = scene.loaded_iter
    print(f"Loaded iteration: {loaded_iter}")

    apply_instance_extract(gaussians, extract_ids)

    # Background so the extracted object is isolated (white by default, black optional).
    bg_val = 0.0 if bg == "black" else 1.0
    background = torch.tensor([bg_val, bg_val, bg_val], dtype=torch.float32, device="cuda")
    print(f"Background: {bg}")

    n_obj = getattr(dataset, "num_obj_slots", 10)
    n_med = getattr(dataset, "num_median_slots", 10)

    ids_tag = "_".join(str(i) for i in sorted(extract_ids))
    base_out = os.path.join(dataset.model_path, "object_extract_render",
                            f"ids_{ids_tag}", f"iteration_{loaded_iter}")

    if split in ("test", "all"):
        test_cams = filter_frames(scene.getTestCameras(), frames)
        if test_cams:
            render_views(test_cams, gaussians, pipeline, background,
                         os.path.join(base_out, "test"), render_seg, n_obj, n_med)
        else:
            print("No test cameras found (after frame filter).")

    if split in ("train", "all"):
        train_cams = filter_frames(scene.getTrainCameras(), frames)
        if train_cams:
            render_views(train_cams, gaussians, pipeline, background,
                         os.path.join(base_out, "train"), render_seg, n_obj, n_med)
        else:
            print("No train cameras found (after frame filter).")


if __name__ == "__main__":
    parser = ArgumentParser(description="Render with ONLY selected instances kept (object extraction, white bg)")
    model    = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int,
                        help="Checkpoint iteration to load (-1 = latest)")
    parser.add_argument("--split", default="test", choices=["test", "train", "all"])
    parser.add_argument("--extract_ids", nargs="+", type=int, required=True,
                        help="Instance IDs to KEEP (everything else removed), e.g. --extract_ids 51")
    parser.add_argument("--render_seg", action="store_true",
                        help="Also render colorized instance segmentation maps into a seg/ subfolder.")
    parser.add_argument("--bg", default="white", choices=["white", "black"],
                        help="Background color for the isolated object (default white).")
    parser.add_argument("--frames", nargs="+", default=None,
                        help="Only render these frames by image_name, e.g. --frames frame_00081. Default: all.")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)

    print(f"Model: {args.model_path}  |  iteration: {args.iteration}  |  extract_ids: {args.extract_ids}  |  bg: {args.bg}")
    safe_state(args.quiet)
    main(model.extract(args), args.iteration, pipeline.extract(args), args.split,
         args.extract_ids, args.render_seg, args.bg, args.frames)
