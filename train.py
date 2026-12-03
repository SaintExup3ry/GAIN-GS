# -*- coding: utf-8 -*-
# Merged 3DGS training: File A contrastive semantic voting + File B staged instance cleanup

import os
import sys
import math
import json
import uuid
import colorsys
import re
import random
import pickle
import csv
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from tqdm import tqdm
from argparse import ArgumentParser, Namespace
from scipy import ndimage

import lpips

from utils.general_utils import safe_state, build_scaling_rotation, build_rotation
from utils.loss_utils import l1_loss, ssim, compute_multi_view_geo_loss, compute_multi_view_ncc_loss
from utils.image_utils import psnr
from utils.graphics_utils import depth_double_to_normal, point_double_to_normal
from gaussian_renderer import render, network_gui
from arguments import ModelParams, PipelineParams, OptimizationParams
from scene import Scene, GaussianModel


# ------------------------- Shared utilities -------------------------

def prepare_output_and_logger(args):
    if not args.model_path:
        unique_str = os.getenv("OAR_JOB_ID", str(uuid.uuid4()))
        args.model_path = os.path.join("./output/", unique_str[:10])

    print("Output folder:", args.model_path)
    os.makedirs(args.model_path, exist_ok=True)

    with open(os.path.join(args.model_path, "cfg_args"), "w") as f:
        f.write(str(Namespace(**vars(args))))


def id2rgb(idx):
    if idx < 0:
        return np.zeros((3,), dtype=np.uint8)

    golden_ratio = 1.6180339887
    h = (idx * golden_ratio) % 1.0
    s = 0.5 + (idx % 2) * 0.5
    l = 0.5

    rgb = np.zeros((3,), dtype=np.uint8)
    if idx == 0:
        return rgb

    r, g, b = colorsys.hls_to_rgb(h, l, s)
    rgb[0], rgb[1], rgb[2] = int(r * 255), int(g * 255), int(b * 255)
    return rgb


def visualize_obj(objects):
    rgb_mask = np.zeros((*objects.shape[-2:], 3), dtype=np.uint8)
    for idx in np.unique(objects):
        rgb_mask[objects == idx] = id2rgb(int(idx))
    return rgb_mask


def load_real_gt_instance(source_path, image_name, pred_shape, is_mos):
    """Load real GT instance map: NPY for MOS, PNG for ScanNet/Replica."""
    if is_mos:
        path = os.path.join(source_path, "instance", image_name + ".npy")
        if os.path.exists(path):
            return np.load(path).astype(np.int64)
    else:
        from PIL import Image as _PIL
        path = os.path.join(source_path, "rs_instance", image_name + ".png")
        if os.path.exists(path):
            return np.array(_PIL.open(path)).astype(np.int64)
    return np.zeros(pred_shape, dtype=np.int64)


SCANNET_CLASS_NAMES = [
    'void','wall','floor','cabinet','bed','chair','sofa','table',
    'door','window','counter','shelves','curtain','ceiling',
    'fridge','television','person','toilet','sink','lamp','bag','otherprop'
]

# Replica uses ScanNet-reduced labels (mapped via replica_to_scannet_reduced.csv),
# so class names are the same as SCANNET_CLASS_NAMES.
REPLICA_CLASS_NAMES = SCANNET_CLASS_NAMES

# MOS (Many-Object Scenes): internally remapped to 3 classes so that
# class 0 stays void/unassigned (consistent with ScanNet/Replica).
#   disk label 0 (background) → internal class 2
#   disk label 1 (foreground) → internal class 1
MOS_CLASS_NAMES = ['void', 'foreground', 'background']


def create_segmentation_data(seg_data_pkl, source_path=""):
    """Build a structured segmentation-data dict from *segmentation_data.pkl*,
    exactly mirroring Contrastive-Lift's conventions:

      - PanopLi/ScanNet/Replica: pkl contains fg_classes, bg_classes,
        num_semantic_classes.  (panopli.py:327, base.py:20)
      - MOS: no pkl — hardcoded fg=[1], bg=[0], num=2.
        (many_object_scenes.py:135-139)

    Returns a dict with:
        fg_classes, bg_classes, num_semantic_classes, class_names
    """
    # --- MOS: no pkl, hardcoded (same as many_object_scenes.py:135-139) ---
    p = source_path.lower()
    is_mos = '/mos/' in p or '/many_object' in p

    if seg_data_pkl is None:
        if is_mos:
            # Remap: disk bg(0)→2, disk fg(1)→1, 0=void (unassigned)
            return {
                'fg_classes': [1],
                'bg_classes': [2],
                'num_semantic_classes': 3,
                'class_names': MOS_CLASS_NAMES,
                'is_mos': True,
            }
        # Default: ScanNet-reduced
        return {
            'fg_classes': [],
            'bg_classes': list(range(len(SCANNET_CLASS_NAMES))),
            'num_semantic_classes': len(SCANNET_CLASS_NAMES),
            'class_names': SCANNET_CLASS_NAMES,
        }

    # --- From pkl: same as create_segmentation_data_base() / _panopli() ---
    fg = seg_data_pkl.get('fg_classes', [])
    bg = seg_data_pkl.get('bg_classes', [])
    num = seg_data_pkl.get('num_semantic_classes', None)

    # If fg/bg not stored, derive from num_semantic_classes
    # (same logic as create_segmentation_data_base)
    if not fg and not bg and num is not None:
        bg = [0]
        fg = list(range(1, num))

    total_classes = len(fg) + len(bg) if (fg or bg) else (num or len(SCANNET_CLASS_NAMES))

    # --- class names: same as get_classnames() in preprocess_scannet.py ---
    if 'class_names' in seg_data_pkl:
        class_names = list(seg_data_pkl['class_names'])
    elif total_classes <= 2:
        class_names = MOS_CLASS_NAMES
    else:
        # ScanNet & Replica both use ScanNet-reduced (22 classes)
        class_names = SCANNET_CLASS_NAMES

    return {
        'fg_classes': sorted(fg),
        'bg_classes': sorted(bg),
        'num_semantic_classes': total_classes,
        'class_names': class_names,
    }


def remap_mos_labels(sem_map):
    """Remap MOS disk labels so that class 0 stays void/unassigned.
       disk 0 (background) → 2,  disk 1 (foreground) → 1,  else → 0.
    """
    out = torch.zeros_like(sem_map)
    out[sem_map == 1] = 1  # foreground stays 1
    out[sem_map == 0] = 2  # background → 2
    return out


def make_legend_bar(unique_ids, width, bar_height=70, class_names=None):
    """Create a horizontal legend bar showing color + class name for each unique ID.

    Args:
        unique_ids: array of class IDs present in the image.
        width: pixel width of the bar.
        bar_height: pixel height of the bar.
        class_names: list mapping class-ID → name.  Falls back to
                     SCANNET_CLASS_NAMES when *None*.

    Returns: (bar_height, width, 3) uint8 numpy array
    """
    if class_names is None:
        class_names = SCANNET_CLASS_NAMES

    from PIL import Image, ImageDraw, ImageFont
    bar = Image.new('RGB', (width, bar_height), (0, 0, 0))
    draw = ImageDraw.Draw(bar)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 30)
    except Exception:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 30)
        except Exception:
            font = ImageFont.load_default()

    ids = sorted([int(i) for i in unique_ids if int(i) != 0])
    if not ids:
        return np.array(bar, dtype=np.uint8)

    x = 10
    for cid in ids:
        r, g, b = id2rgb(cid)
        name = class_names[cid] if cid < len(class_names) else str(cid)
        # color swatch
        draw.rectangle([x, 10, x + 40, 50], fill=(r, g, b))
        # text
        draw.text((x + 48, 14), name, fill=(255, 255, 255), font=font)
        text_w = font.getlength(name) if hasattr(font, 'getlength') else len(name) * 18
        x += 48 + int(text_w) + 25
        if x > width - 60:
            break

    return np.array(bar, dtype=np.uint8)


def get_image_id_from_name(image_name):
    match = re.search(r"\d+", image_name)
    if match:
        return int(match.group())
    raise ValueError(f"Could not extract image ID from name: {image_name}")


def get_pred_from_logits(logits: torch.Tensor, threshold: float = 0.1) -> torch.Tensor:
    """
    logits: (C, H, W)
    returns: (H, W) long
    """
    top2_vals, top2_idxs = torch.topk(logits, k=2, dim=0)
    top1_idx = top2_idxs[0]
    top2_idx = top2_idxs[1]
    top2_val = top2_vals[1]

    pred_obj = top1_idx.clone()

    use_second = (top1_idx == 0)
    pred_obj[use_second] = top2_idx[use_second]

    keep_zero = (top1_idx == 0) & (top2_val < threshold)
    pred_obj[keep_zero] = 0
    return pred_obj


def get_pred_from_slots(slot_ids, slot_weights):
    """
    Get predicted ID per pixel from N-slot tracking.
    Takes the ID of the slot with the highest weight per pixel.

    slot_ids:     (N, H, W) int/long — IDs per slot (-1 = empty)
    slot_weights: (N, H, W) float — corresponding weights
    returns:      (H, W) long — predicted ID per pixel
    """
    valid = (slot_ids >= 0)
    weights_masked = slot_weights.clone()
    weights_masked[~valid] = -1.0

    best_slot = weights_masked.argmax(dim=0)  # (H, W)
    best_id = torch.gather(slot_ids, 0, best_slot.unsqueeze(0)).squeeze(0)  # (H, W)
    best_id = best_id.clamp(min=0).long()
    return best_id


def get_instance_pred(gaussians, slot_gaussian_idx, slot_weights):
    """
    Get predicted instance ID per pixel via class-wise weight aggregation.

    Mirrors get_semantic_pred: slot weights are summed per instance ID and the
    ID with the largest aggregated weight wins per pixel.

    gaussians:          GaussianModel
    slot_gaussian_idx:  (K, H, W) int — Gaussian indices per slot from rasterizer
    slot_weights:       (K, H, W) float — corresponding weights
    returns:            (H, W) long — predicted instance ID per pixel
    """
    K, H, W = slot_gaussian_idx.shape
    device = slot_weights.device

    valid_gids = slot_gaussian_idx.clamp(min=0).long()
    slot_inst = gaussians.get_instance[valid_gids, 0].long()  # (K, H, W)

    invalid = (slot_gaussian_idx < 0)
    slot_w = slot_weights.masked_fill(invalid, 0.0)
    slot_i = slot_inst.masked_fill(invalid, 0)

    # Compact remap: use only unique IDs present in this view to avoid OOM
    # when global ID remapping produces sparse large IDs
    unique_ids = slot_i.unique()
    unique_ids = unique_ids[unique_ids > 0]

    if unique_ids.numel() == 0:
        return torch.zeros(H, W, dtype=torch.long, device=device)

    max_orig = int(unique_ids.max().item()) + 1
    id_to_compact = torch.zeros(max_orig, dtype=torch.long, device=device)
    for ci, uid in enumerate(unique_ids.tolist(), start=1):
        id_to_compact[uid] = ci
    C_compact = len(unique_ids) + 1

    slot_i_compact = torch.where(
        (slot_i > 0) & (slot_i < max_orig),
        id_to_compact[slot_i.clamp(0, max_orig - 1)],
        torch.zeros_like(slot_i)
    )

    inst_weights = torch.zeros(C_compact, H, W, device=device, dtype=slot_weights.dtype)
    inst_weights.scatter_add_(0, slot_i_compact, slot_w)

    compact_pred = inst_weights.argmax(dim=0).long()  # compact indices
    # map back to original IDs
    compact_to_id = torch.zeros(C_compact, dtype=torch.long, device=device)
    for ci, uid in enumerate(unique_ids.tolist(), start=1):
        compact_to_id[ci] = uid
    return compact_to_id[compact_pred]


def get_semantic_pred(gaussians, slot_gaussian_idx, slot_weights):
    """
    Get predicted semantic ID per pixel via class-wise weight aggregation.

    For each pixel, slot weights are summed per semantic class, and the
    class with the largest aggregated weight wins. This matches alpha
    compositing: if multiple slots share the same class, their contributions
    combine (a class with three medium slots can beat a single heavy slot).

    gaussians:          GaussianModel
    slot_gaussian_idx:  (K, H, W) int — Gaussian indices per slot from rasterizer
    slot_weights:       (K, H, W) float — corresponding weights
    returns:            (H, W) long — predicted semantic ID per pixel
    """
    K, H, W = slot_gaussian_idx.shape
    device = slot_weights.device

    valid_gids = slot_gaussian_idx.clamp(min=0).long()
    slot_class = gaussians.get_semantic[valid_gids, 0].long()               # (K, H, W)

    invalid = (slot_gaussian_idx < 0)
    slot_w = slot_weights.masked_fill(invalid, 0.0)
    slot_c = slot_class.masked_fill(invalid, 0)

    C = int(gaussians.get_semantic.max().item()) + 1
    class_weights = torch.zeros(C, H, W, device=device, dtype=slot_weights.dtype)
    class_weights.scatter_add_(0, slot_c, slot_w)

    return class_weights.argmax(dim=0).long()


def compute_diff_slot_weights(gaussians, viewpoint_cam, slot_gaussian_idx,
                              detach_xyz=False):
    """
    Differentiably recompute per-slot alpha-composited weights from the
    top-K contributor indices produced by the CUDA rasterizer.

    The CUDA rasterizer returns `gaussian_ids` (indices) and `gaussian_weights`
    but the latter is NOT differentiable (its grad is discarded in the
    rasterizer's Python backward, see diff_gaussian_rasterization/__init__.py).
    This helper reuses the indices and recomputes the weights in pure PyTorch
    using autograd-tracked xyz / opacity / scales / rotations, so gradient can
    flow to those leaf params.

    Args:
        gaussians: GaussianModel
        viewpoint_cam: Camera with world_view_transform, full_proj_transform,
                       FoVx, FoVy, image_width, image_height.
        slot_gaussian_idx: (K, H, W) int tensor — front-to-back top-K Gaussian
                           ids per pixel (from pkg["gaussian_ids"]). Use -1 for
                           empty slots.

    Returns:
        slot_weights: (K, H, W) float — autograd-aware alpha-composited weights.
    """
    K, H, W = slot_gaussian_idx.shape
    device = slot_gaussian_idx.device
    dtype = gaussians.get_xyz.dtype

    # --- Per-Gaussian 3D cov in world space (computed once for all N) ---
    scales = gaussians.get_scaling          # (N, 3), exp-activated
    rot_raw = gaussians._rotation           # (N, 4); build_rotation normalizes
    L_all = build_scaling_rotation(scales, rot_raw)   # (N, 3, 3)
    cov3d_all = L_all @ L_all.transpose(-1, -2)       # (N, 3, 3)

    # --- Camera matrices ---
    view = viewpoint_cam.world_view_transform        # (4, 4) row-major transposed
    full_proj = viewpoint_cam.full_proj_transform    # (4, 4)
    # Standard column-vector rotation is the transpose of the row-major block.
    R_wv = view[:3, :3].transpose(-1, -2).contiguous()  # (3, 3)

    # Project cov3d → cov_view once for all Gaussians.
    cov_view_all = R_wv @ cov3d_all @ R_wv.transpose(-1, -2)  # (N, 3, 3)

    xyz_all = gaussians.get_xyz                       # (N, 3)
    if detach_xyz:
        xyz_all = xyz_all.detach()
    opacity_all = gaussians.get_opacity.squeeze(-1)   # (N,)

    # --- Focal lengths (pixel units) ---
    tanfovx = math.tan(viewpoint_cam.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_cam.FoVy * 0.5)
    focal_x = W / (2.0 * tanfovx)
    focal_y = H / (2.0 * tanfovy)

    # --- Pixel grid (shared across slots) ---
    py = torch.arange(H, device=device, dtype=dtype)
    px = torch.arange(W, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(py, px, indexing='ij')    # each (H, W)
    pixel_pos = torch.stack([xx, yy], dim=-1)          # (H, W, 2)

    # --- Slot loop (memory efficient; K is small, ~10) ---
    T_cum = torch.ones((H, W), device=device, dtype=dtype)
    slot_weights_list = []

    for k in range(K):
        idx_raw = slot_gaussian_idx[k]                  # (H, W) int
        valid = idx_raw >= 0                            # (H, W) bool
        idx_k = idx_raw.clamp(min=0).long()             # (H, W)

        # Gather per-pixel Gaussian params
        xyz_k = xyz_all[idx_k]                          # (H, W, 3)
        opacity_k = opacity_all[idx_k]                  # (H, W)
        cov_view_k = cov_view_all[idx_k]                # (H, W, 3, 3)

        # Project center: world -> clip -> NDC -> pixel
        ones = torch.ones_like(xyz_k[..., :1])
        xyz_h = torch.cat([xyz_k, ones], dim=-1)        # (H, W, 4)
        clip = xyz_h @ full_proj                        # (H, W, 4)
        w_clip = clip[..., 3:4].clamp(min=1e-6)
        ndc = clip[..., :3] / w_clip                    # (H, W, 3)
        mu_px = (ndc[..., 0] * 0.5 + 0.5) * W - 0.5
        mu_py = (ndc[..., 1] * 0.5 + 0.5) * H - 0.5
        mu_2d = torch.stack([mu_px, mu_py], dim=-1)     # (H, W, 2)

        # Camera-space xyz for projection Jacobian (EWA splatting)
        xyz_cam_h = xyz_h @ view                        # (H, W, 4)
        xc = xyz_cam_h[..., 0]
        yc = xyz_cam_h[..., 1]
        zc_raw = xyz_cam_h[..., 2]
        # Clamp to a reasonably-large minimum so J doesn't explode for
        # near-plane / behind-camera Gaussians (prevents overflow -> NaN).
        zc = zc_raw.clamp(min=0.01)

        # Jacobian J: (H, W, 2, 3)
        zero = torch.zeros_like(zc)
        inv_z = 1.0 / zc
        inv_z2 = inv_z * inv_z
        Jrow0 = torch.stack([focal_x * inv_z, zero, -focal_x * xc * inv_z2], dim=-1)
        Jrow1 = torch.stack([zero, focal_y * inv_z, -focal_y * yc * inv_z2], dim=-1)
        J = torch.stack([Jrow0, Jrow1], dim=-2)         # (H, W, 2, 3)

        # Project view-space cov3d to 2D screen-space cov
        cov_2d = J @ cov_view_k @ J.transpose(-1, -2)   # (H, W, 2, 2)
        # Guard against NaN/Inf from extreme projections (e.g. very large
        # scales combined with near-plane positions).
        cov_2d = torch.nan_to_num(cov_2d, nan=0.0, posinf=1e6, neginf=-1e6)

        # Low-pass regularization (matches rasterizer's kernel_size filter)
        a = cov_2d[..., 0, 0] + 0.3
        b = cov_2d[..., 0, 1]
        c = cov_2d[..., 1, 1] + 0.3

        det = a * c - b * b
        det = torch.nan_to_num(det, nan=1e-6, posinf=1e20, neginf=1e-6).clamp(min=1e-6)
        inv_a = c / det
        inv_b = -b / det
        inv_c = a / det

        # Evaluate 2D Gaussian value at the pixel
        d = pixel_pos - mu_2d                           # (H, W, 2)
        dx = d[..., 0]
        dy = d[..., 1]
        power = -0.5 * (inv_a * dx * dx + 2.0 * inv_b * dx * dy + inv_c * dy * dy)
        power = torch.nan_to_num(power, nan=-1e6, posinf=-1e6, neginf=-1e6).clamp(max=0.0, min=-50.0)
        G = torch.exp(power)                            # (H, W)

        # Mask: invalid slot OR behind-camera
        in_front = zc_raw > 0.01
        alpha_mask = valid & in_front

        alpha_k = opacity_k * G
        # Use torch.where (NOT multiplication) so that NaN values in alpha_k
        # produced by invalid / behind-camera slots (via huge J, det overflow,
        # etc.) are REPLACED by 0, not propagated as NaN*0=NaN.
        zero_alpha = torch.zeros_like(alpha_k)
        alpha_k = torch.where(alpha_mask, alpha_k, zero_alpha)
        # Final safety: replace any remaining NaN/Inf with 0
        alpha_k = torch.nan_to_num(alpha_k, nan=0.0, posinf=0.0, neginf=0.0)
        alpha_k = alpha_k.clamp(min=0.0, max=0.99)

        weight_k = alpha_k * T_cum                      # (H, W)
        slot_weights_list.append(weight_k)

        T_cum = T_cum * (1.0 - alpha_k)
        # Keep T_cum sane: it should live in [0, 1]. NaN protection again.
        T_cum = torch.nan_to_num(T_cum, nan=1.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

    out = torch.stack(slot_weights_list, dim=0)         # (K, H, W)
    # Final NaN/Inf sanitization — if anything slipped through, zero it out.
    out = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out


# [File A] Semantic loss kept as written, using renderer-provided slot weights.
def compute_aggregated_semantic_loss(slot_weights, slot_gaussian_idx, labels_all, gt_labels):
    """
    Aggregated rendering-aligned semantic loss (wrong-only penalty).

    Per pixel, slot weights are summed per semantic class (same aggregation
    as get_semantic_pred). The predicted class is the argmax of these
    aggregated weights. If the prediction is wrong (and both pred and GT
    are foreground), the aggregated weight of the wrong class is pushed
    toward 0 — which propagates through scatter_add to every slot that
    contributed to that class.

    Gradient flows through slot_weights → rasterizer → Gaussian params.

    Args:
        slot_weights:       (K, H, W) differentiable alpha-composited weights
        slot_gaussian_idx:  (K, H, W) int — Gaussian ids per slot
        labels_all:         (N, 1) int — gaussians._semantic_dc
        gt_labels:          (H, W) long — GT semantic map

    Returns:
        scalar loss
    """
    K, H, W = slot_weights.shape
    device = slot_weights.device
    dtype = slot_weights.dtype

    valid_gid = slot_gaussian_idx.clamp(min=0).long()
    slot_class = labels_all[valid_gid, 0].long()                        # (K, H, W)

    invalid = (slot_gaussian_idx < 0)
    slot_w = slot_weights.masked_fill(invalid, 0.0)
    slot_c = slot_class.masked_fill(invalid, 0)

    C = int(labels_all.max().item()) + 1
    class_weights = torch.zeros(C, H, W, device=device, dtype=dtype)
    class_weights.scatter_add_(0, slot_c, slot_w)                       # (C, H, W) differentiable

    pred = class_weights.detach().argmax(dim=0)                         # (H, W)
    gt = gt_labels.long()
    wrong = (pred != gt) & (gt > 0) & (pred > 0)

    if not wrong.any():
        return torch.zeros((), device=device, dtype=dtype)

    wrong_class_weight = torch.gather(
        class_weights, 0, pred.unsqueeze(0)
    ).squeeze(0)                                                        # (H, W)

    return wrong_class_weight[wrong].pow(2).mean()


def relabel_gt_by_majority(pred, gt_obj, original_gt_obj):
    """
    pred: [H, W]
    gt_obj: [H, W] or [1, H, W]
    original_gt_obj: [H, W] or [1, H, W]
    returns: [1, H, W]
    """
    with torch.no_grad():
        if gt_obj.dim() == 3:
            gt_obj = gt_obj.squeeze(0)
        if original_gt_obj.dim() == 3:
            original_gt_obj = original_gt_obj.squeeze(0)
        gt = gt_obj.clone()
        new_gt = gt.clone()

        unique_objs = gt.unique()
        unique_objs = unique_objs[unique_objs != 0]

        for obj_id in unique_objs:
            obj_mask = (gt == obj_id)
            if obj_mask.sum() == 0:
                continue

            obj_size = obj_mask.sum().float()
            pred_in_obj = pred[obj_mask]

            bg_count = (pred_in_obj == 0).sum().float()
            non_bg_count = obj_size - bg_count

            if bg_count > non_bg_count:
                # Pred is mostly unassigned (class 0) in this region.
                # Instead of wiping new_gt to 0, preserve the original GT
                # class — pred being 0 means "no opinion", not "is background".
                continue

            pred_classes_in_obj = pred_in_obj.unique()
            pred_classes_in_obj = pred_classes_in_obj[pred_classes_in_obj != 0]

            best_iou = -1.0
            best_class = None

            for pred_class in pred_classes_in_obj:
                pred_class_mask = (pred == pred_class)
                intersection = (obj_mask & pred_class_mask).sum().float()
                union = (obj_mask | pred_class_mask).sum().float()

                if union > 0:
                    iou = intersection / union
                    if iou > best_iou:
                        best_iou = iou
                        best_class = pred_class

            if best_class is not None:
                new_gt[obj_mask] = best_class

        return new_gt.unsqueeze(0)


# [File A] Connected-component semantic relabeling for multi-epoch semantic voting.
def relabel_gt_by_majority_cc(pred, gt_obj, original_gt_obj, min_cc_size=50):
    """Like relabel_gt_by_majority, but splits each GT class into connected components
    so spatially separated regions of the same class can be relabeled independently.

    pred: [H, W]
    gt_obj: [H, W] or [1, H, W]
    original_gt_obj: [H, W] or [1, H, W]
    min_cc_size: ignore connected components smaller than this many pixels
    returns: [1, H, W]
    """
    with torch.no_grad():
        if gt_obj.dim() == 3:
            gt_obj = gt_obj.squeeze(0)
        if original_gt_obj.dim() == 3:
            original_gt_obj = original_gt_obj.squeeze(0)
        gt = gt_obj.clone()
        new_gt = gt.clone()

        gt_np = gt.cpu().numpy()
        pred_np = pred.cpu().numpy()

        unique_objs = np.unique(gt_np)
        unique_objs = unique_objs[unique_objs != 0]

        for obj_id in unique_objs:
            class_mask_np = (gt_np == int(obj_id))
            # Split this class region into connected components
            cc_labels, n_cc = ndimage.label(class_mask_np)

            for cc_id in range(1, n_cc + 1):
                cc_mask_np = (cc_labels == cc_id)
                cc_size = int(cc_mask_np.sum())
                if cc_size < min_cc_size:
                    continue

                cc_mask = torch.from_numpy(cc_mask_np).to(gt.device)
                pred_in_cc = pred[cc_mask]

                bg_count = (pred_in_cc == 0).sum().item()
                non_bg_count = cc_size - bg_count

                if bg_count > non_bg_count:
                    # Pred is mostly unassigned — preserve original GT class.
                    continue

                # Majority vote within this connected component
                pred_in_cc_nz = pred_in_cc[pred_in_cc != 0]
                if pred_in_cc_nz.numel() == 0:
                    continue
                vals, counts = torch.unique(pred_in_cc_nz, return_counts=True)
                best_class = vals[counts.argmax()]

                new_gt[cc_mask] = best_class

        return new_gt.unsqueeze(0)




def relabel_gt_instance_by_pred(
    gt_inst: torch.Tensor,
    pred_inst: torch.Tensor,
) -> torch.Tensor:
    """Relabel per-view GT instance IDs to align with the rendered prediction.

    GT instance IDs have no cross-view consistency, so we remap each GT ID
    to the predicted instance ID with the highest IoU overlap.  Regions
    where the prediction is mostly unassigned (ID 0) are left unchanged so
    they can still contribute votes in subsequent steps.

    Args:
        gt_inst:   (H, W) long  — GT instance map for this view (0 = void)
        pred_inst: (H, W) long  — rendered instance IDs from Gaussians (0 = unassigned)

    Returns:
        (H, W) long — relabeled GT instance map
    """
    with torch.no_grad():
        gt_inst   = gt_inst.squeeze()    # → (H, W)
        pred_inst = pred_inst.squeeze()  # → (H, W)
        new_gt    = gt_inst.clone()

        unique_gt_ids = gt_inst.unique()
        unique_gt_ids = unique_gt_ids[unique_gt_ids != 0]

        for g_id in unique_gt_ids:
            gt_mask  = (gt_inst == g_id)          # (H, W) bool
            obj_size = gt_mask.sum().float()

            pred_in_region = pred_inst[gt_mask]
            bg_count = (pred_in_region == 0).sum().float()

            # Skip if pred is mostly unassigned in this GT region.
            if bg_count > obj_size * 0.5:
                continue

            pred_ids = pred_in_region.unique()
            pred_ids = pred_ids[pred_ids != 0]
            if pred_ids.numel() == 0:
                continue

            best_iou     = -1.0
            best_pred_id = None
            for p_id in pred_ids:
                pred_mask    = (pred_inst == p_id)
                intersection = (gt_mask & pred_mask).sum().float()
                union        = (gt_mask | pred_mask).sum().float()
                iou          = (intersection / union).item() if union > 0 else 0.0
                if iou > best_iou:
                    best_iou     = iou
                    best_pred_id = p_id

            if best_pred_id is not None:
                new_gt[gt_mask] = best_pred_id

        return new_gt  # (H, W) long


# [File B] Greedy one-to-one local GT relabeling used by staged local voting.
def relabel_gt_instance_by_pred_local(
    gt_inst: torch.Tensor,
    pred_inst: torch.Tensor,
) -> torch.Tensor:
    """Relabel per-view GT instance IDs to align with the rendered prediction.

    GT instance IDs have no cross-view consistency, so we remap each GT ID
    to the predicted instance ID with the highest IoU overlap.  Regions
    where the prediction is mostly unassigned (ID 0) are left unchanged so
    they can still contribute votes in subsequent steps.

    Args:
        gt_inst:   (H, W) long  — GT instance map for this view (0 = void)
        pred_inst: (H, W) long  — rendered instance IDs from Gaussians (0 = unassigned)

    Returns:
        (H, W) long — relabeled GT instance map
    """
    with torch.no_grad():
        gt_inst   = gt_inst.squeeze()    # → (H, W)
        pred_inst = pred_inst.squeeze()  # → (H, W)
        new_gt    = gt_inst.clone()

        unique_gt_ids = gt_inst.unique()
        unique_gt_ids = unique_gt_ids[unique_gt_ids != 0]

        candidates = []
        for g_id in unique_gt_ids:
            gt_mask  = (gt_inst == g_id)          # (H, W) bool
            obj_size = gt_mask.sum().float()

            pred_in_region = pred_inst[gt_mask]
            bg_count = (pred_in_region == 0).sum().float()

            # Skip if pred is mostly unassigned in this GT region.
            if bg_count > obj_size * 0.5:
                continue

            pred_ids = pred_in_region.unique()
            pred_ids = pred_ids[pred_ids != 0]
            if pred_ids.numel() == 0:
                continue

            best_iou     = -1.0
            best_pred_id = None
            for p_id in pred_ids:
                pred_mask    = (pred_inst == p_id)
                intersection = (gt_mask & pred_mask).sum().float()
                union        = (gt_mask | pred_mask).sum().float()
                iou          = (intersection / union).item() if union > 0 else 0.0
                if iou > best_iou:
                    best_iou     = iou
                    best_pred_id = p_id

            if best_pred_id is not None:
                candidates.append((best_iou, gt_mask, int(best_pred_id.item())))  # type: ignore[possibly-undefined]

        # --- Pass 2: greedy one-to-one assignment (highest IoU first) ---
        candidates.sort(key=lambda x: x[0], reverse=True)
        claimed_pred_ids = set()

        for iou, gt_mask, best_pred_id in candidates:
            if best_pred_id in claimed_pred_ids:
                continue
            claimed_pred_ids.add(best_pred_id)
            new_gt[gt_mask] = best_pred_id

        return new_gt

def erode_mask_boundaries(mask_tensor, erosion_pixels=2, remove=False):
    """
    mask_tensor: (H, W), integer instance map
    """
    if erosion_pixels <= 0:
        return mask_tensor

    device = mask_tensor.device
    dtype = mask_tensor.dtype
    unique_ids = torch.unique(mask_tensor)
    unique_ids = unique_ids[unique_ids != 0]

    eroded_mask = torch.zeros_like(mask_tensor)
    kernel_size = 2 * erosion_pixels + 1
    kernel = torch.ones(1, 1, kernel_size, kernel_size, device=device)

    H, W = mask_tensor.shape
    total_pixels = H * W

    for obj_id in unique_ids:
        binary_mask = (mask_tensor == obj_id).float().unsqueeze(0).unsqueeze(0)
        eroded = F.conv2d(binary_mask, kernel, padding=erosion_pixels)
        eroded = (eroded == (kernel_size * kernel_size)).squeeze(0).squeeze(0)

        if remove and eroded.sum() < total_pixels * 0.0003:
            continue

        eroded_mask[eroded] = obj_id

    return eroded_mask.to(dtype)


def get_camera_instance_maps(viewpoint_cam):
    gt_obj = getattr(viewpoint_cam, "instances", None)

    if gt_obj is None:
        gt_obj = viewpoint_cam.objects

    # 항상 [H, W]로 반환
    gt_obj = gt_obj.long()
    if gt_obj.dim() > 2:
        gt_obj = gt_obj.view(-1, gt_obj.shape[-2], gt_obj.shape[-1])[0]

    return gt_obj


def get_camera_semantic_maps(viewpoint_cam):
    gt_sem = getattr(viewpoint_cam, "semantics", None)
    if gt_sem is None:
        return None, None

    gt_sem = gt_sem.long()
    if gt_sem.dim() > 2:
        gt_sem = gt_sem.view(-1, gt_sem.shape[-2], gt_sem.shape[-1])[0]

    # semantic은 original이 따로 없으므로 같은 걸 두 번 반환
    return gt_sem, gt_sem.clone()


def get_gaussian_instance_labels(gaussians):
    if hasattr(gaussians, "get_instances"):
        return gaussians.get_instances
    return gaussians.get_objects


def compute_rgb_loss(image, gt_image, lambda_dssim):
    Ll1 = l1_loss(image, gt_image)
    loss_rgb = (1.0 - lambda_dssim) * Ll1 + lambda_dssim * (1.0 - ssim(image, gt_image))
    return loss_rgb, Ll1


# [File B] Optional instance-mask normal consistency.
def compute_normal_consistency_loss(viewpoint_cam, pkg, use_coord=True, instance_mask=None):
    """
    Normal consistency loss from Rade-GS.
    Compares rendered normal with depth-derived normal.

    instance_mask: (H, W) bool tensor. If provided, only compute loss on masked (instance) regions.
    """
    rendered_normal = pkg["normal"]  # (3, H, W)

    if use_coord:
        coord = pkg["coord"]    # (3, H, W)
        mcoord = pkg["mcoord"]  # (3, H, W)
        depth_derived_normal = point_double_to_normal(viewpoint_cam, coord, mcoord)
    else:
        depth = pkg["depth"]    # (1, H, W)
        mdepth = pkg["mdepth"]  # (1, H, W)
        depth_derived_normal = depth_double_to_normal(viewpoint_cam, depth, mdepth)

    depth_ratio = 0.6
    normal_error_map = (1 - (rendered_normal.unsqueeze(0) * depth_derived_normal).sum(dim=1))

    if instance_mask is not None and instance_mask.any():
        normal_error_map = normal_error_map[:, instance_mask]

    normal_loss = (1 - depth_ratio) * normal_error_map[0].mean() + depth_ratio * normal_error_map[1].mean()
    return normal_loss


@torch.no_grad()
def evaluate_reconstruction(gaussians, scene, pipe, background, iteration, save_dir=None):
    """
    Evaluate PSNR, SSIM, LPIPS on test set (or train set if no test set).
    """
    lpips_fn = lpips.LPIPS(net='vgg').cuda()

    test_cams = scene.getTestCameras()
    if len(test_cams) == 0:
        print("[EVAL] No test cameras found, using train cameras.")
        test_cams = scene.getTrainCameras()

    psnr_list, ssim_list, lpips_list = [], [], []

    for idx, cam in enumerate(tqdm(test_cams, desc="Evaluating")):
        pkg = render(cam, gaussians, pipe, background)
        image = torch.clamp(pkg["render"], 0.0, 1.0)
        gt_image = cam.original_image.cuda()

        # PSNR
        psnr_val = psnr(image.unsqueeze(0), gt_image.unsqueeze(0)).item()
        psnr_list.append(psnr_val)

        # SSIM
        ssim_val = ssim(image, gt_image).item()
        ssim_list.append(ssim_val)

        # LPIPS
        lpips_val = lpips_fn(image.unsqueeze(0) * 2 - 1, gt_image.unsqueeze(0) * 2 - 1).item()
        lpips_list.append(lpips_val)

    avg_psnr = np.mean(psnr_list)
    avg_ssim = np.mean(ssim_list)
    avg_lpips = np.mean(lpips_list)

    print(f"\n{'='*50}")
    print(f"[EVAL @ iter {iteration}] {len(test_cams)} views")
    print(f"  PSNR:  {avg_psnr:.4f}")
    print(f"  SSIM:  {avg_ssim:.4f}")
    print(f"  LPIPS: {avg_lpips:.4f}")
    print(f"{'='*50}\n")

    # Save results to file
    if save_dir is None:
        save_dir = scene.model_path
    os.makedirs(save_dir, exist_ok=True)
    results = {
        "iteration": iteration,
        "num_views": len(test_cams),
        "psnr": avg_psnr,
        "ssim": avg_ssim,
        "lpips": avg_lpips,
        "per_view_psnr": psnr_list,
        "per_view_ssim": ssim_list,
        "per_view_lpips": lpips_list,
    }
    result_path = os.path.join(save_dir, f"eval_iter_{iteration}.json")
    with open(result_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[EVAL] Results saved to {result_path}")

    return avg_psnr, avg_ssim, avg_lpips


@torch.no_grad()
def probe_confidence_prune(gaussians, scene, pipe, background,
                           vote_total=None, vote_margin=None, vote_entropy=None,
                           out_dir=None, fracs=(0.05, 0.10, 0.20)):
    """RGB probe: does pruning low-instance-confidence FOREGROUND Gaussians help PSNR/SSIM?

    Tests the hypothesis "instance-ambiguous Gaussians (spanning multiple objects)
    are RGB-junk". Pruning = temporarily zero the opacity of selected Gaussians
    (size-preserving, identical effect on rendering), measure test PSNR/SSIM, restore.
    Only FOREGROUND (instance_id>0) Gaussians are candidates — background carries no
    votes and is RGB-essential, so it must never be pruned.
    Three confidence rankings (worst first): high vote-entropy, low vote-margin,
    low vote-total.
    """
    cams = scene.getTestCameras()
    if len(cams) == 0:
        cams = scene.getTrainCameras()
    N = gaussians.get_xyz.shape[0]
    inst = gaussians._instance_dc[:N, 0].long()
    fg_idx = (inst > 0).nonzero(as_tuple=True)[0]
    n_fg = int(fg_idx.numel())
    if n_fg == 0 or vote_total is None:
        print("[RGB-PROBE] skipped: no foreground or no vote stats")
        return

    def _prep(x, default):
        if x is None:
            return torch.full((N,), float(default), device="cuda")
        x = x[:N].detach().to("cuda").float()
        if x.numel() < N:
            x = torch.cat([x, torch.full((N - x.numel(),), float(default), device="cuda")])
        return x
    ent = _prep(vote_entropy, 1.0)
    mar = _prep(vote_margin, 0.0)
    tot = _prep(vote_total, 0.0)

    orig_op = gaussians._opacity.detach().clone()

    def eval_ps(prune_mask):
        if prune_mask is not None:
            gaussians._opacity.data[prune_mask] = -1e4   # sigmoid → ~0 → invisible
        ps, ss = [], []
        for cam in cams:
            img = torch.clamp(render(cam, gaussians, pipe, background)["render"], 0.0, 1.0)
            gt = cam.original_image.cuda()
            ps.append(psnr(img.unsqueeze(0), gt.unsqueeze(0)).item())
            ss.append(ssim(img, gt).item())
        gaussians._opacity.data.copy_(orig_op)
        return sum(ps) / len(ps), sum(ss) / len(ss)

    base_p, base_s = eval_ps(None)
    rows = [("baseline", 0, base_p, base_s, 0.0, 0.0)]
    rankings = [("high_entropy", ent, True), ("low_margin", mar, False), ("low_total", tot, False)]
    for name, score, desc in rankings:
        order = torch.argsort(score[fg_idx], descending=desc)   # worst-confidence first
        for f in fracs:
            k = int(n_fg * f)
            if k == 0:
                continue
            pm = torch.zeros(N, dtype=torch.bool, device="cuda")
            pm[fg_idx[order[:k]]] = True
            p, s = eval_ps(pm)
            rows.append((f"{name}_{int(f*100)}pct", k, p, s, p - base_p, s - base_s))

    print(f"\n{'='*72}\n[RGB-PROBE] N={N} fg={n_fg} test_views={len(cams)}  "
          f"(prune fg by instance-confidence, measure PSNR/SSIM delta)")
    print(f"{'condition':22s}{'n_pruned':>9}{'PSNR':>9}{'SSIM':>9}{'dPSNR':>9}{'dSSIM':>9}")
    for name, k, p, s, dp, ds in rows:
        flag = "  <== UP" if dp > 0.02 else ("  (down)" if dp < -0.02 else "")
        print(f"{name:22s}{k:9d}{p:9.3f}{s:9.4f}{dp:+9.3f}{ds:+9.4f}{flag}")
    print(f"{'='*72}\n")

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "rgb_prune_probe.json"), "w") as f:
            json.dump({"N": N, "n_fg": n_fg, "n_views": len(cams),
                       "rows": [{"cond": r[0], "n_pruned": r[1], "psnr": r[2], "ssim": r[3],
                                 "dpsnr": r[4], "dssim": r[5]} for r in rows]}, f, indent=2)


def _spearman(a, b):
    """Spearman rho = Pearson on ranks (no scipy dependency)."""
    def rank(x):
        order = torch.argsort(x)
        r = torch.empty_like(x); r[order] = torch.arange(x.numel(), device=x.device, dtype=x.dtype)
        return r
    ra, rb = rank(a.float()), rank(b.float())
    ra = ra - ra.mean(); rb = rb - rb.mean()
    denom = (ra.norm() * rb.norm()).clamp_min(1e-12)
    return float((ra @ rb / denom).item())


@torch.no_grad()
def analyze_straddling_correlation(gaussians, scene, pipe, background, dataset,
                                   vote_total=None, vote_margin=None, vote_entropy=None,
                                   out_dir=None):
    """Cheap validation for the instance-aware-pruning hypothesis (advisor's step 1).

    For each FOREGROUND Gaussian, measure:
      - vote_entropy  : instance ambiguity / straddling signal (already computed by voting)
      - max scale     : 'large-scale' indicator
      - rgb_error     : opacity-weighted mean photometric L1 error of the pixels it renders
    Then report Spearman correlations and a per-entropy-decile RGB-error table (+ figures).
    Decisive question: do high-entropy (straddling) Gaussians overlap high-RGB-error regions?
    No correlation → hypothesis is wrong, the prune+refit mechanism is not worth building.
    """
    cams = scene.getTrainCameras()
    N = gaussians.get_xyz.shape[0]
    inst = gaussians._instance_dc[:N, 0].long()
    fg = (inst > 0)
    if int(fg.sum()) == 0 or vote_entropy is None:
        print("[STRADDLE] skipped: no foreground or no vote stats")
        return

    # Per-Gaussian RGB error: attribute each pixel's |render-GT| to its contributing Gaussians.
    err_acc = torch.zeros(N, device="cuda"); w_acc = torch.zeros(N, device="cuda")
    for cam in tqdm(cams, desc="[STRADDLE] per-Gaussian RGB error"):
        pkg = render(cam, gaussians, pipe, background,
                     num_obj_slots=dataset.num_obj_slots, num_median_slots=dataset.num_median_slots)
        img = torch.clamp(pkg["render"], 0.0, 1.0)
        gt = cam.original_image.cuda()
        err = (img - gt).abs().mean(0)                       # (H, W) per-pixel L1
        ids = pkg["gaussian_ids"]; wts = pkg["gaussian_weights"]   # (K, H, W) contribution
        K = ids.shape[0]
        gid = ids.reshape(-1).long(); w = wts.reshape(-1).float()
        e = err.unsqueeze(0).expand(K, -1, -1).reshape(-1)
        v = (gid >= 0) & (gid < N) & (w > 0)
        err_acc.index_add_(0, gid[v], e[v] * w[v])
        w_acc.index_add_(0, gid[v], w[v])
        del pkg
    rgb_err = err_acc / w_acc.clamp_min(1e-6)

    ent = vote_entropy[:N].to("cuda").float()
    scale_max = gaussians.get_scaling[:N].detach().float().max(dim=1).values
    op = gaussians.get_opacity[:N].detach().float().reshape(-1)

    idx = fg & (w_acc > 0)                                    # fg Gaussians actually rendered
    e_f, r_f, s_f, o_f = ent[idx], rgb_err[idx], scale_max[idx], op[idx]
    n = int(idx.sum())

    rho_er = _spearman(e_f, r_f)   # entropy vs RGB error  (decisive)
    rho_es = _spearman(e_f, s_f)   # entropy vs scale
    rho_sr = _spearman(s_f, r_f)   # scale vs RGB error
    rho_or = _spearman(o_f, r_f)   # opacity vs RGB error (control)

    # Entropy deciles → mean RGB error / scale.
    order = torch.argsort(e_f); decile_sz = max(1, n // 10)
    print(f"\n{'='*72}\n[STRADDLE] fg-rendered N={n}  Spearman ρ:")
    print(f"  entropy ~ RGB_error : {rho_er:+.3f}   <-- decisive (want >0)")
    print(f"  entropy ~ max_scale : {rho_es:+.3f}")
    print(f"  max_scale ~ RGB_err : {rho_sr:+.3f}")
    print(f"  opacity ~ RGB_err   : {rho_or:+.3f}   (control)")
    print(f"  {'entropy decile':16s}{'mean_entropy':>13}{'mean_RGBerr':>12}{'mean_scale':>11}")
    deciles=[]
    for d in range(10):
        sel = order[d*decile_sz:(d+1)*decile_sz] if d < 9 else order[d*decile_sz:]
        me, mr, ms = e_f[sel].mean().item(), r_f[sel].mean().item(), s_f[sel].mean().item()
        deciles.append((d, me, mr, ms))
        print(f"  D{d:<14d}{me:13.3f}{mr:12.5f}{ms:11.4f}")
    print(f"{'='*72}\n")

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "straddle_analysis.json"), "w") as f:
            json.dump({"n_fg_rendered": n,
                       "spearman": {"entropy_rgberr": rho_er, "entropy_scale": rho_es,
                                    "scale_rgberr": rho_sr, "opacity_rgberr": rho_or},
                       "deciles": [{"d": d, "entropy": me, "rgb_err": mr, "scale": ms}
                                   for d, me, mr, ms in deciles]}, f, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            ds = [d[0] for d in deciles]; rr = [d[2] for d in deciles]
            fig, ax = plt.subplots(1, 2, figsize=(11, 4))
            ax[0].bar(ds, rr, color="#c0392b")
            ax[0].set_xlabel("instance-entropy decile (low→high)"); ax[0].set_ylabel("mean per-Gaussian RGB L1 error")
            ax[0].set_title(f"RGB error vs straddling  (rho={rho_er:+.2f})")
            sub = torch.randperm(n, device=e_f.device)[:min(n, 20000)]
            ax[1].hexbin(e_f[sub].cpu().numpy(), r_f[sub].cpu().numpy(), gridsize=40, cmap="viridis", mincnt=1)
            ax[1].set_xlabel("vote entropy"); ax[1].set_ylabel("per-Gaussian RGB L1 error")
            ax[1].set_title("entropy vs RGB error (fg Gaussians)")
            fig.tight_layout(); fig.savefig(os.path.join(out_dir, "straddle_analysis.png"), dpi=130)
            plt.close(fig)
            print(f"[STRADDLE] figure → {os.path.join(out_dir, 'straddle_analysis.png')}")
        except Exception as ex:
            print(f"[STRADDLE] figure skipped ({type(ex).__name__}: {ex})")


def get_semantic_map_for_warp(viewpoint_cam, is_mos=False):
    sem = getattr(viewpoint_cam, "semantics", None)
    if sem is None:
        sem = getattr(viewpoint_cam, "original_semantics", None)
        if sem is None:
            return None
        sem = sem.long() if isinstance(sem, torch.Tensor) else torch.as_tensor(sem).long()
        if is_mos:
            sem = remap_mos_labels(sem)
    else:
        sem = sem.long() if isinstance(sem, torch.Tensor) else torch.as_tensor(sem).long()
    if sem.dim() > 2:
        sem = sem.reshape(-1, sem.shape[-2], sem.shape[-1])[0]
    return sem


@torch.no_grad()
def warp_semantic_from_src_to_cur_by_coord(cur_pkg, cur_cam, src_cam, src_sem):
    """Warp src-view semantic map into the current view using rendered 3D coords."""
    coord = cur_pkg.get("coord", None)
    if coord is None:
        return None, None
    device = coord.device
    _, H, W = coord.shape
    src_sem = src_sem.to(device=device, dtype=torch.long)
    if src_sem.dim() > 2:
        src_sem = src_sem.reshape(-1, src_sem.shape[-2], src_sem.shape[-1])[0]

    xyz = coord.permute(1, 2, 0).reshape(-1, 3)
    ones = torch.ones((xyz.shape[0], 1), device=device, dtype=xyz.dtype)
    xyz_cam_h = torch.cat([xyz, ones], dim=1)
    cur_view_inv = cur_cam.world_view_transform.inverse().to(device=device, dtype=xyz.dtype)
    xyz_world = (xyz_cam_h @ cur_view_inv)[:, :3]

    xyz_world_h = torch.cat([xyz_world, ones], dim=1)
    clip = xyz_world_h @ src_cam.full_proj_transform.to(device=device, dtype=xyz.dtype)
    w = clip[:, 3:4]
    valid_w = w.squeeze(-1).abs() > 1e-6
    ndc = clip[:, :3] / w.clamp(min=1e-6)
    x, y, z = ndc[:, 0], ndc[:, 1], ndc[:, 2]
    grid = torch.stack([x, y], dim=-1).reshape(1, H, W, 2)
    valid = (
        valid_w & torch.isfinite(x) & torch.isfinite(y) & torch.isfinite(z)
        & (x >= -1.0) & (x <= 1.0) & (y >= -1.0) & (y <= 1.0)
    ).reshape(H, W)

    warped = F.grid_sample(
        src_sem.float().unsqueeze(0).unsqueeze(0), grid,
        mode="nearest", padding_mode="zeros", align_corners=False,
    )
    warped_sem = warped.squeeze(0).squeeze(0).long()
    warped_sem[~valid] = 0
    return warped_sem, valid


@torch.no_grad()
# [File A] Multi-view semantic warp confidence.
def compute_warp_confidence_map(viewpoint_cam, cur_pkg, train_cams, source_path, is_mos=False, k=5):
    """Per-pixel multi-view semantic agreement confidence in [0,1].

    conf[p] = (# views agreeing with plurality label) / (# valid non-void views)
    Returns (H, W) float32 CPU tensor, or None if coord unavailable.
    """
    from PIL import Image as PILImage
    coord = cur_pkg.get("coord")
    if coord is None:
        return None
    device = coord.device
    _, H, W = coord.shape
    sources = []

    cur_sem = get_semantic_map_for_warp(viewpoint_cam, is_mos=is_mos)
    if cur_sem is not None:
        sources.append(cur_sem.to(device=device, dtype=torch.long))

    rs_path = os.path.join(source_path, "rs_semantics", viewpoint_cam.image_name + ".png")
    if os.path.exists(rs_path):
        sources.append(torch.from_numpy(np.array(PILImage.open(rs_path))).to(device=device, dtype=torch.long))

    nearest_ids = list(getattr(viewpoint_cam, "nearest_id", []) or [])
    for nid in nearest_ids[:k]:
        src_cam = train_cams[nid]
        src_sem = get_semantic_map_for_warp(src_cam, is_mos=is_mos)
        if src_sem is None:
            continue
        warped, valid = warp_semantic_from_src_to_cur_by_coord(cur_pkg, viewpoint_cam, src_cam, src_sem)
        if warped is None:
            continue
        warped[~valid] = -1
        sources.append(warped)

    if not sources:
        return None

    stacked = torch.stack(sources, dim=0)               # (S, H, W) on GPU
    valid_nonvoid = (stacked > 0)
    N_nonvoid = valid_nonvoid.sum(dim=0).float()
    max_cls = int(stacked.max().item()) + 1
    if max_cls <= 1:
        return torch.zeros(H, W, dtype=torch.float32)

    stacked_clamped = stacked.clamp(min=0)
    oh = F.one_hot(stacked_clamped, num_classes=max_cls).float()  # (S, H, W, C) on GPU
    oh = oh * valid_nonvoid.unsqueeze(-1).float()
    vote_counts = oh.sum(dim=0)                                    # (H, W, C)
    plurality_votes = vote_counts[:, :, 1:].max(dim=-1).values    # (H, W)
    conf = torch.where(
        N_nonvoid > 0,
        plurality_votes / N_nonvoid.clamp(min=1e-6),
        torch.zeros_like(N_nonvoid),
    )
    return conf.float().cpu()


@torch.no_grad()
# [File B] Gated nearest-neighbor foreground recovery.
def compute_instance_adaptive_radius(
    assigned: torch.Tensor,
    xyz: torch.Tensor,
    is_fg: torch.Tensor,
    q: float = 0.90,
    dist_mult: float = 3.0,
    min_src_gaussians: int = 10,
    sample_size: int = 512,
):
    device = xyz.device
    max_id = int(assigned.max().item())
    if max_id <= 0:
        return (
            torch.zeros(1, device=device, dtype=xyz.dtype),
            torch.zeros(1, device=device, dtype=torch.bool),
        )
    radius = torch.zeros(max_id + 1, device=device, dtype=xyz.dtype)
    valid_id = torch.zeros(max_id + 1, device=device, dtype=torch.bool)
    unique_ids = assigned[assigned > 0].unique()
    for inst_id_t in unique_ids:
        inst_id = int(inst_id_t.item())
        idx = ((assigned == inst_id) & is_fg).nonzero(as_tuple=True)[0]
        K = int(idx.numel())
        if K < max(2, min_src_gaussians):
            continue
        pts = xyz[idx]
        s = min(sample_size, K)
        sample_pts = pts[:s]
        d = torch.cdist(sample_pts, pts)
        row = torch.arange(s, device=device)
        d[row, row] = float("inf")
        nn = d.min(dim=1).values
        nn = nn[torch.isfinite(nn)]
        if nn.numel() == 0:
            continue
        r = torch.quantile(nn.float(), q).to(xyz.dtype) * dist_mult
        if torch.isfinite(r) and r > 0:
            radius[inst_id] = r
            valid_id[inst_id] = True
    return radius, valid_id


def gated_nearest_instance_fill(
    assigned: torch.Tensor,
    xyz: torch.Tensor,
    dst_mask: torch.Tensor,
    is_fg: torch.Tensor,
    sem_dc: torch.Tensor = None,
    q: float = 0.90,
    dist_mult: float = 3.0,
    min_src_gaussians: int = 10,
    chunk: int = 4096,
):
    out = assigned.clone()
    dst_idx = dst_mask.nonzero(as_tuple=True)[0]
    if dst_idx.numel() == 0:
        return out, 0, 0
    radius, valid_id = compute_instance_adaptive_radius(
        assigned=assigned, xyz=xyz, is_fg=is_fg,
        q=q, dist_mult=dist_mult, min_src_gaussians=min_src_gaussians,
    )
    max_id = radius.shape[0] - 1
    assigned_safe = assigned.clamp(min=0, max=max_id)
    src_mask = (
        is_fg
        & (assigned > 0)
        & (assigned <= max_id)
        & valid_id[assigned_safe]
    )
    if not src_mask.any():
        return out, 0, int(dst_idx.numel())
    src_idx = src_mask.nonzero(as_tuple=True)[0]
    src_xyz = xyz[src_idx]
    src_ids = assigned[src_idx].long()
    src_sem = sem_dc[src_idx].long() if sem_dc is not None else None
    # Both dst and src are chunked to avoid OOM: memory stays at
    # dst_chunk × src_chunk × 4 bytes instead of dst_chunk × len(src_xyz) × 4.
    n_filled = 0
    for start in range(0, dst_idx.numel(), chunk):
        didx = dst_idx[start:start + chunk]
        dst_xyz_c = xyz[didx]
        n_dst = dst_xyz_c.shape[0]
        min_d = torch.full((n_dst,), float('inf'), device=dst_xyz_c.device)
        nn = torch.zeros(n_dst, dtype=torch.long, device=dst_xyz_c.device)
        for s_start in range(0, src_xyz.shape[0], chunk):
            s_end = min(s_start + chunk, src_xyz.shape[0])
            d_blk = torch.cdist(dst_xyz_c, src_xyz[s_start:s_end])
            blk_min_d, blk_nn = d_blk.min(dim=1)
            update = blk_min_d < min_d
            min_d[update] = blk_min_d[update]
            nn[update] = blk_nn[update] + s_start
        cand_ids = src_ids[nn]
        cand_radius = radius[cand_ids.clamp(min=0, max=max_id)]
        keep = min_d <= cand_radius
        if sem_dc is not None:
            dst_sem = sem_dc[didx].long()
            keep = keep & (dst_sem == src_sem[nn])
        if keep.any():
            out[didx[keep]] = cand_ids[keep]
            n_filled += int(keep.sum().item())
    n_skipped = int(dst_idx.numel()) - n_filled
    return out, n_filled, n_skipped


# =====================================================================
# Gaussian feature MLP — instance ID completion
# (ported from train_voting_gs_MLP.py)
# =====================================================================

class HashGridEncoding(nn.Module):
    """Multiresolution hash-grid positional encoding (Instant-NGP style).

    Maps a normalised 3D coordinate in [0, 1]^3 to a concatenated feature
    vector via trilinear interpolation of learnable per-level feature tables.
    Trains jointly with the downstream MLP, so the feature tables must be
    registered as parameters (and ideally optimised with weight_decay=0).
    """
    def __init__(self, n_levels=16, n_features_per_level=2, log2_hashmap_size=15,
                 base_resolution=16, finest_resolution=512):
        super().__init__()
        self.n_levels = int(n_levels)
        self.n_features_per_level = int(n_features_per_level)
        self.hashmap_size = 2 ** int(log2_hashmap_size)
        self.out_dim = self.n_levels * self.n_features_per_level
        b = math.exp(
            (math.log(float(finest_resolution)) - math.log(float(base_resolution)))
            / max(self.n_levels - 1, 1)
        )
        resolutions = [int(math.floor(float(base_resolution) * (b ** l))) for l in range(self.n_levels)]
        self.register_buffer("resolutions", torch.tensor(resolutions, dtype=torch.long), persistent=False)
        self.embeddings = nn.ParameterList([
            nn.Parameter(torch.empty(self.hashmap_size, self.n_features_per_level).uniform_(-1e-4, 1e-4))
            for _ in range(self.n_levels)
        ])
        # Spatial-hash primes (Instant-NGP); first prime is 1 so x-dim is identity.
        self.register_buffer(
            "primes", torch.tensor([1, 2654435761, 805459861], dtype=torch.long), persistent=False
        )
        offsets = torch.tensor(
            [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
             [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]], dtype=torch.long
        )
        self.register_buffer("corner_offsets", offsets, persistent=False)

    def _hash(self, coords):
        # coords: (N, 3) long voxel indices → (N,) table index in [0, hashmap_size)
        h = (coords[:, 0] * self.primes[0]) ^ (coords[:, 1] * self.primes[1]) ^ (coords[:, 2] * self.primes[2])
        return (h % self.hashmap_size).long()

    def forward(self, xyz01):
        xyz01 = xyz01.clamp(0.0, 1.0)
        N = xyz01.shape[0]
        outs = []
        for l in range(self.n_levels):
            res = int(self.resolutions[l].item())
            scaled = xyz01 * (res - 1)
            base = torch.floor(scaled).long()        # (N, 3)
            frac = scaled - base.float()             # (N, 3) in [0, 1]
            emb = self.embeddings[l]
            acc = torch.zeros(N, self.n_features_per_level, device=xyz01.device, dtype=emb.dtype)
            for c in range(8):
                off = self.corner_offsets[c]         # (3,)
                corner = base + off                  # (N, 3)
                w = torch.ones(N, device=xyz01.device)
                for d in range(3):
                    w = w * (frac[:, d] if int(off[d].item()) == 1 else (1.0 - frac[:, d]))
                acc = acc + w.unsqueeze(1) * emb[self._hash(corner)]
            outs.append(acc)
        return torch.cat(outs, dim=1)


class GaussianSemanticFeatureMLP(nn.Module):
    """Small scene-specific MLP: Gaussian attributes → semantic/instance class.

    pe_type='fourier' (default): input `x` is the full pre-built feature vector.
    pe_type='hashgrid': input `x` has its first 3 columns = raw normalised XYZ in
    [0, 1] (encoded on the fly by a learnable hash grid), remaining columns =
    standardised extra features (e.g. DC colour) concatenated after the encoding.
    """
    def __init__(self, in_dim, out_dim, hidden_dim=128, num_layers=4, dropout=0.10,
                 pe_type="fourier", hashgrid_cfg=None, use_residual=False):
        super().__init__()
        self.pe_type = str(pe_type)
        self.use_residual = bool(use_residual)
        if self.pe_type == "hashgrid":
            self.encoder = HashGridEncoding(**(hashgrid_cfg or {}))
            self.n_extra = int(in_dim) - 3   # first 3 input cols are raw XYZ coords
            dim = self.encoder.out_dim + max(self.n_extra, 0)
        else:
            self.encoder = None
            self.n_extra = 0
            dim = int(in_dim)

        hidden_dim = int(hidden_dim)
        num_layers = int(num_layers)
        if self.use_residual and num_layers >= 2:
            # Input projection (no residual) + (num_layers-1) pre-norm residual blocks.
            self.input_proj = nn.Sequential(
                nn.Linear(dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
                *( [nn.Dropout(float(dropout))] if dropout and dropout > 0 else [] ),
            )
            self.blocks = nn.ModuleList()
            for _ in range(num_layers - 1):
                self.blocks.append(nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
                    *( [nn.Dropout(float(dropout))] if dropout and dropout > 0 else [] ),
                ))
            self.head = nn.Linear(hidden_dim, int(out_dim))
            self.net = None
        else:
            layers = []
            for _ in range(num_layers):
                layers.append(nn.Linear(dim, hidden_dim))
                layers.append(nn.LayerNorm(hidden_dim))
                layers.append(nn.GELU())
                if dropout and dropout > 0:
                    layers.append(nn.Dropout(float(dropout)))
                dim = hidden_dim
            layers.append(nn.Linear(dim, int(out_dim)))
            self.net = nn.Sequential(*layers)
            self.blocks = None

    def forward(self, x):
        if self.encoder is not None:
            enc = self.encoder(x[:, :3])
            x = torch.cat([enc, x[:, 3:]], dim=1) if self.n_extra > 0 else enc
        if self.net is not None:
            return self.net(x)
        h = self.input_proj(x)
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h)


def _inst_mlp_positional_encoding(x, num_freqs=4):
    """Fourier-style positional encoding for normalised XYZ."""
    if num_freqs is None or int(num_freqs) <= 0:
        return x
    enc = [x]
    freqs = (2.0 ** torch.arange(int(num_freqs), device=x.device, dtype=x.dtype)) * math.pi
    for f in freqs:
        enc.append(torch.sin(f * x))
        enc.append(torch.cos(f * x))
    return torch.cat(enc, dim=-1)

@torch.no_grad()
def _inst_mlp_gaussian_normal(gaussians, n_g):
    """Per-Gaussian surface normal = shortest-scaling-axis direction, rotated to world.

    Standard flat-Gaussian normal (2DGS / RaDe-GS): the eigenvector of the
    covariance with the smallest scale is the disk normal.  Sign is arbitrary,
    so we orient deterministically (force non-negative z) to avoid a random
    sign flip confusing the MLP.
    """
    scaling = gaussians.get_scaling[:n_g].detach().float()          # (N, 3)
    rot = gaussians._rotation[:n_g].detach().float()                # (N, 4)
    R = build_rotation(rot)                                         # (N, 3, 3)
    min_axis = torch.argmin(scaling, dim=1)                         # (N,)
    normal = R[torch.arange(n_g, device=R.device), :, min_axis]    # (N, 3) = R[:, :, k]
    normal = torch.nn.functional.normalize(normal, dim=1, eps=1e-8)
    flip = (normal[:, 2] < 0).unsqueeze(1)
    normal = torch.where(flip, -normal, normal)
    return torch.nan_to_num(normal, nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def _build_inst_mlp_features(gaussians, n_g, posenc_freqs=4, include_dc=True, pe_type="fourier",
                             include_scale=False, include_opacity=False, include_normal=False):
    """Per-Gaussian feature vector: normalised-XYZ PE + DC colour (3 dim).

    DC only (degree-0 SH) avoids view-dependent colour noise from higher-order
    SH bands: the same Gaussian would have different effective colour for
    different view directions, which hurts instance assignment.
    Set include_dc=False to ablate the DC colour input (XYZ-only).

    Tier-1 feature expansion (all standardised, appended after DC):
      include_scale   → log-scale (3 dim)
      include_opacity → opacity (1 dim)
      include_normal  → world-space normal (3 dim)

    pe_type='fourier' (default): returns [Fourier-PE(XYZ), extras], fully standardised.
    pe_type='hashgrid': returns [raw-XYZ-in-[0,1] (3 cols), standardised extras]; the
    XYZ columns are left raw because the learnable hash grid (inside the model)
    consumes them directly — do NOT standardise them here.
    """
    xyz = gaussians.get_xyz[:n_g].detach().float()
    device = xyz.device
    # Scene-local normalisation → roughly [-1, 1].
    xyz_min = xyz.min(dim=0, keepdim=True).values
    xyz_max = xyz.max(dim=0, keepdim=True).values
    xyz_center = 0.5 * (xyz_min + xyz_max)
    xyz_scale = (xyz_max - xyz_min).max().clamp_min(1e-6) * 0.5
    xyz_unit = ((xyz - xyz_center) / xyz_scale).clamp(-4.0, 4.0)
    xyz_unit = torch.nan_to_num(xyz_unit, nan=0.0, posinf=0.0, neginf=0.0)

    # --- Assemble extra (non-positional) per-Gaussian features (raw) ---
    extras = []
    if include_dc:
        dc = gaussians._features_dc[:n_g].detach().reshape(n_g, -1).float()  # (N, 3)
        extras.append(torch.nan_to_num(dc, nan=0.0, posinf=0.0, neginf=0.0))
    if include_scale:
        scale = gaussians.get_scaling[:n_g].detach().float().clamp_min(1e-8).log()  # (N, 3)
        extras.append(torch.nan_to_num(scale, nan=0.0, posinf=0.0, neginf=0.0))
    if include_opacity:
        op = gaussians.get_opacity[:n_g].detach().reshape(n_g, -1).float()  # (N, 1)
        extras.append(torch.nan_to_num(op, nan=0.0, posinf=0.0, neginf=0.0))
    if include_normal:
        extras.append(_inst_mlp_gaussian_normal(gaussians, n_g))  # (N, 3)

    def _standardise(t):
        mean = t.mean(dim=0, keepdim=True)
        std = t.std(dim=0, keepdim=True).clamp_min(1e-6)
        return torch.nan_to_num((t - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)

    if pe_type == "hashgrid":
        # Map XYZ to [0, 1]^3 for the hash grid (exact per-axis min-max).
        xyz01 = (xyz - xyz_min) / (xyz_max - xyz_min).clamp_min(1e-6)
        xyz01 = torch.nan_to_num(xyz01, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        parts = [xyz01]  # first 3 columns: raw coords consumed by the encoder
        if extras:
            parts.append(_standardise(torch.cat(extras, dim=1)))
        feat = torch.cat(parts, dim=1)
        return torch.nan_to_num(feat.float(), nan=0.0, posinf=0.0, neginf=0.0).contiguous()

    feats = [_inst_mlp_positional_encoding(xyz_unit, posenc_freqs)]
    feats.extend(extras)

    feat = torch.cat([f for f in feats if f.numel() > 0], dim=1)
    feat = torch.nan_to_num(feat.float(), nan=0.0, posinf=0.0, neginf=0.0)
    mean = feat.mean(dim=0, keepdim=True)
    std  = feat.std(dim=0, keepdim=True).clamp_min(1e-6)
    feat = torch.nan_to_num((feat - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)
    return feat.contiguous()


def _inst_mlp_balanced_subsample(indices, labels, max_points, n_classes):
    """Class-balanced subsample cap."""
    if max_points is None or int(max_points) <= 0 or indices.numel() <= int(max_points):
        return indices
    max_points = int(max_points)
    selected = []
    present = torch.unique(labels[indices])
    per_class = max(1, max_points // max(1, int(present.numel())))
    for c in present.tolist():
        cls_idx = indices[labels[indices] == int(c)]
        if cls_idx.numel() > per_class:
            perm = torch.randperm(cls_idx.numel(), device=indices.device)[:per_class]
            cls_idx = cls_idx[perm]
        selected.append(cls_idx)
    out = torch.cat(selected, dim=0) if selected else indices[:0]
    if out.numel() < max_points:
        remaining = max_points - out.numel()
        perm = torch.randperm(indices.numel(), device=indices.device)[:remaining]
        out = torch.unique(torch.cat([out, indices[perm]], dim=0))
    if out.numel() > max_points:
        out = out[torch.randperm(out.numel(), device=out.device)[:max_points]]
    return out


def compute_instance_vote_refine_stats(inst_weight: torch.Tensor, chunk_size: int = 65536):
    """Compute Gaussian-level voting confidence statistics from the final instance-vote buffer.

    Returns:
        vote_total:   (N,) total accumulated vote weight.
        vote_margin:  (N,) top1 probability - top2 probability.
        vote_entropy: (N,) normalized entropy in [0, 1].
        vote_top1:    (N,) top1 vote probability.
    """
    with torch.no_grad():
        weight = inst_weight.detach().float()
        N, C = weight.shape
        vote_total = weight.sum(dim=1).clamp_min(1e-6)

        if C >= 2:
            top2_w = weight.topk(2, dim=1).values  # N × 2
            vote_top1 = top2_w[:, 0] / vote_total
            vote_margin = (top2_w[:, 0] - top2_w[:, 1]) / vote_total
        else:
            vote_top1 = weight[:, 0] / vote_total
            vote_margin = vote_top1

        # Chunked entropy: peak memory = 2 × chunk × C instead of 3 × N × C
        vote_entropy = torch.empty(N, dtype=torch.float32, device=weight.device)
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            p = weight[start:end] / vote_total[start:end].unsqueeze(1)
            log_p = p.clamp_min(1e-8).log_()
            log_p.mul_(p)
            vote_entropy[start:end] = -log_p.sum(dim=1)

        vote_entropy.div_(math.log(max(C, 2)))
        vote_entropy = torch.nan_to_num(vote_entropy, nan=1.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        return vote_total, vote_margin, vote_entropy, vote_top1


def apply_instance_feature_mlp_fill(
    gaussians,
    fg_classes=None,
    bg_classes=None,
    is_mos=False,
    n_g=None,
    output_dir=None,
    fill_conf=0.0,
    hidden_dim=128,
    num_layers=4,
    dropout=0.10,
    steps=1500,
    batch_size=8192,
    lr=1e-3,
    weight_decay=1e-4,
    max_train_points=300000,
    val_frac=0.10,
    label_smoothing=0.0,
    max_class_weight=10.0,
    posenc_freqs=4,
    infer_chunk=32768,
    refine_existing=True,
    vote_total=None,
    vote_margin=None,
    # ── completion backend ──────────────────────────────────────────────────
    completion_backend="mlp",
    inst_weight_raw=None,   # (N_g, C_slots) required for forced_evidence backend
    knn_k=10,
    knn_weighting="rbf",
    knn_bandwidth_mult=1.0,
    graph_k=16,
    graph_alpha=0.9,
    graph_bandwidth_mult=1.0,
    graph_max_iters=100,
    graph_tol=1e-4,
    vote_entropy=None,
    noisy_id_mask=None,
    teacher_min_votes=1.0,
    teacher_min_margin=0.30,
    teacher_max_entropy=0.60,
    protect_min_votes=1.0,
    protect_min_margin=0.50,
    protect_max_entropy=0.40,
    overwrite_conf=0.70,
    xyz_only=False,
    pe_type="fourier",
    hashgrid_cfg=None,
    use_residual=False,
    include_scale=False,
    include_opacity=False,
    include_normal=False,
):
    """Train a scene-specific MLP to refine final voting results.

    The MLP is trained only from confident voting labels, then applied to:
      1) foreground Gaussians with instance_id == 0,
      2) uncertain foreground Gaussians with positive instance IDs,
      3) foreground Gaussians newly zeroed by small/noisy-ID removal.

    Overwrite rejection rule:
      - do not overwrite if voting was confident,
      - do not overwrite if MLP confidence is below overwrite_conf.

    No local 3D neighbor support check is used.
    """
    if not hasattr(gaussians, "_instance_dc") or not hasattr(gaussians, "_semantic_dc"):
        print("[INST-MLP] skipped: gaussians missing _instance_dc/_semantic_dc")
        return {"skipped": "missing_fields"}

    inst_all = gaussians._instance_dc[:, 0].detach().long()
    sem_all  = gaussians._semantic_dc[:, 0].detach().long()
    if n_g is None:
        n_g = int(inst_all.shape[0])
    n_g = int(min(n_g, int(inst_all.shape[0]), int(sem_all.shape[0])))

    inst = inst_all[:n_g].clone()
    sem  = sem_all[:n_g].clone()
    device = inst.device

    def _prep_float_stat(x, default):
        if x is None:
            return torch.full((n_g,), float(default), dtype=torch.float32, device=device)
        x = x[:n_g].detach().to(device=device, dtype=torch.float32).reshape(-1)
        if x.numel() < n_g:
            pad = torch.full((n_g - x.numel(),), float(default), dtype=torch.float32, device=device)
            x = torch.cat([x, pad], dim=0)
        return torch.nan_to_num(x[:n_g], nan=float(default), posinf=float(default), neginf=float(default))

    has_vote_stats = (vote_total is not None) and (vote_margin is not None) and (vote_entropy is not None)
    vote_total_t   = _prep_float_stat(vote_total, 0.0)
    vote_margin_t  = _prep_float_stat(vote_margin, 0.0)
    vote_entropy_t = _prep_float_stat(vote_entropy, 1.0)

    if noisy_id_mask is None:
        noisy_id_mask_t = torch.zeros(n_g, dtype=torch.bool, device=device)
    else:
        noisy_id_mask_t = noisy_id_mask[:n_g].detach().to(device=device).bool().reshape(-1)
        if noisy_id_mask_t.numel() < n_g:
            noisy_id_mask_t = torch.cat([
                noisy_id_mask_t,
                torch.zeros(n_g - noisy_id_mask_t.numel(), dtype=torch.bool, device=device)
            ], dim=0)
        noisy_id_mask_t = noisy_id_mask_t[:n_g]

    # Determine foreground / background masks.
    if is_mos:
        is_fg = (sem == 1)
        is_bg = (sem == 2)
    elif fg_classes is not None and len(fg_classes) > 0:
        fg_t  = torch.as_tensor(list(fg_classes), device=device, dtype=sem.dtype)
        is_fg = torch.isin(sem, fg_t)
        bg_t  = torch.as_tensor(list(bg_classes or []), device=device, dtype=sem.dtype)
        is_bg = torch.isin(sem, bg_t) & ~is_fg
    else:
        is_fg = (sem != 0)
        is_bg = (sem == 0)

    # --skip_semantic: _semantic_dc is all 0 → treat every Gaussian as foreground.
    if sem.max().item() == 0:
        is_fg = torch.ones(n_g, dtype=torch.bool, device=device)
        is_bg = torch.zeros(n_g, dtype=torch.bool, device=device)

    before_inst = inst.clone()
    inst[is_bg] = 0   # force semantic background/stuff to ID 0

    # Voting confidence masks.
    confident_teacher = (inst > 0) & is_fg
    if has_vote_stats:
        confident_teacher = confident_teacher & (
            (vote_total_t >= float(teacher_min_votes))
            & (vote_margin_t >= float(teacher_min_margin))
            & (vote_entropy_t <= float(teacher_max_entropy))
        )

    voting_confident = torch.zeros(n_g, dtype=torch.bool, device=device)
    if has_vote_stats:
        voting_confident = (
            (before_inst > 0)
            & is_fg
            & (vote_total_t >= float(protect_min_votes))
            & (vote_margin_t >= float(protect_min_margin))
            & (vote_entropy_t <= float(protect_max_entropy))
        )

    teacher = torch.full_like(inst, -1)
    teacher[confident_teacher] = inst[confident_teacher]
    teacher[is_bg] = 0

    train_idx_all = (teacher >= 0).nonzero(as_tuple=True)[0]
    id0_target_all = ((before_inst == 0) & is_fg).nonzero(as_tuple=True)[0]
    uncertain_existing_all = ((before_inst > 0) & is_fg & ~voting_confident).nonzero(as_tuple=True)[0] if has_vote_stats else inst.new_empty((0,), dtype=torch.long)
    noisy_target_all = ((before_inst == 0) & is_fg & noisy_id_mask_t).nonzero(as_tuple=True)[0]

    n_train_all = int(train_idx_all.numel())
    n_id0_targets = int(id0_target_all.numel())
    n_uncertain_existing = int(uncertain_existing_all.numel())
    n_noisy_targets = int(noisy_target_all.numel())

    if n_train_all < 32:
        print(f"[INST-MLP] skipped: too few confident teacher Gaussians ({n_train_all})")
        gaussians._instance_dc[:n_g, 0] = inst.to(dtype=gaussians._instance_dc.dtype)
        return {"skipped": "too_few_confident_train", "n_train": n_train_all}

    unique_ids = torch.sort(
        teacher[train_idx_all][teacher[train_idx_all] >= 0].unique()
    ).values
    if int(unique_ids.numel()) < 2:
        print("[INST-MLP] skipped: only one confident teacher class")
        gaussians._instance_dc[:n_g, 0] = inst.to(dtype=gaussians._instance_dc.dtype)
        return {"skipped": "less_than_two_classes"}

    max_label = int(unique_ids.max().item())
    id_to_compact = torch.full((max_label + 1,), -1, device=device, dtype=torch.long)
    id_to_compact[unique_ids] = torch.arange(unique_ids.numel(), device=device)
    labels_compact_all = id_to_compact[teacher.clamp(0, max_label)].clamp(min=0)
    C_out = int(unique_ids.numel())
    compact_to_id = unique_ids.to(device=device, dtype=torch.long)  # shared by all backends

    train_idx = _inst_mlp_balanced_subsample(
        train_idx_all, labels_compact_all, int(max_train_points), C_out
    )
    n_train = int(train_idx.numel())

    print(
        f"[INST-MLP-REFINE] XYZ-PE+DC features: N={n_g}, "
        f"conf_teacher={n_train}/{n_train_all}, id0_targets={n_id0_targets}, "
        f"uncertain_existing={n_uncertain_existing}, noisy_zeroed_targets={n_noisy_targets}, "
        f"classes={C_out}, fill_conf={float(fill_conf):.3f}, overwrite_conf={float(overwrite_conf):.3f}, "
        f"has_vote_stats={has_vote_stats}"
    )

    feat = _build_inst_mlp_features(
        gaussians, n_g, posenc_freqs=posenc_freqs, include_dc=not xyz_only, pe_type=pe_type,
        include_scale=include_scale, include_opacity=include_opacity, include_normal=include_normal,
    )

    # Class weights (needed by both the MLP path and the linear/alt backends).
    counts = torch.bincount(labels_compact_all[train_idx], minlength=C_out).float()
    cls_weight = torch.ones(C_out, device=device, dtype=torch.float32)
    present = counts > 0
    if present.any():
        mean_c = counts[present].mean().clamp_min(1.0)
        cls_weight[present] = torch.sqrt(mean_c / counts[present].clamp_min(1.0))
        cls_weight = cls_weight.clamp(max=float(max_class_weight))

    # ── Completion-backend dispatch ─────────────────────────────────────────
    # For any backend other than "mlp", call the swappable implementation and
    # jump directly to the fill/overwrite application step.  The existing MLP
    # training block below runs only when completion_backend == "mlp".
    _use_alt_backend = (str(completion_backend) != "mlp")
    if _use_alt_backend:
        from utils.completion_backends import dispatch_completion_backend
        # Normalised XYZ for geometric backends (same formula as _build_inst_mlp_features).
        _xyz_raw   = gaussians.get_xyz[:n_g].detach().float()
        _xyz_min   = _xyz_raw.min(dim=0, keepdim=True).values
        _xyz_max   = _xyz_raw.max(dim=0, keepdim=True).values
        _xyz_ctr   = 0.5 * (_xyz_min + _xyz_max)
        _xyz_scl   = (_xyz_max - _xyz_min).max().clamp_min(1e-6) * 0.5
        _xyz_unit  = ((_xyz_raw - _xyz_ctr) / _xyz_scl).clamp(-4.0, 4.0)
        _xyz_unit  = torch.nan_to_num(_xyz_unit, nan=0.0, posinf=0.0, neginf=0.0)
        _seed_labels = labels_compact_all[train_idx]   # compact labels for seeds only
        _t0 = __import__("time").perf_counter()
        pred_ids, conf = dispatch_completion_backend(
            completion_backend,
            n_g=n_g,
            device=device,
            feat=feat,
            xyz_unit=_xyz_unit,
            seed_idx=train_idx,
            seed_labels=_seed_labels,
            labels_all=labels_compact_all,
            compact_to_id=compact_to_id,
            C_out=C_out,
            cls_weight=cls_weight,
            query_idx=id0_target_all,
            inst_weight_raw=inst_weight_raw,
            knn_k=int(knn_k),
            knn_weighting=str(knn_weighting),
            knn_bandwidth_mult=float(knn_bandwidth_mult),
            graph_k=int(graph_k),
            graph_alpha=float(graph_alpha),
            graph_bandwidth_mult=float(graph_bandwidth_mult),
            graph_max_iters=int(graph_max_iters),
            graph_tol=float(graph_tol),
            steps=int(steps),
            batch_size=int(batch_size),
            lr=float(lr),
            weight_decay=float(weight_decay),
            infer_chunk=int(infer_chunk),
        )
        _alt_elapsed = __import__("time").perf_counter() - _t0

    if not _use_alt_backend:
        # Validation subset (logging only, not held out from training).
        fit_idx = train_idx
        val_idx = train_idx[:0]
        if train_idx.numel() > 0 and float(val_frac) > 0:
            n_val = int(min(train_idx.numel(), max(0, round(train_idx.numel() * float(val_frac)))))
            if n_val > 0:
                val_perm = torch.randperm(train_idx.numel(), device=device)[:n_val]
                val_idx = train_idx[val_perm]

    if not _use_alt_backend:
        model = GaussianSemanticFeatureMLP(
            in_dim=int(feat.shape[1]),
            out_dim=C_out,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pe_type=pe_type,
            hashgrid_cfg=hashgrid_cfg,
            use_residual=use_residual,
        ).to(device)
        # Hash-grid feature tables train fast and want no weight decay + higher LR
        # (Instant-NGP convention); the rest of the MLP keeps the base LR/decay.
        if pe_type == "hashgrid" and model.encoder is not None:
            grid_params = list(model.encoder.parameters())
            grid_ids = {id(p) for p in grid_params}
            mlp_params = [p for p in model.parameters() if id(p) not in grid_ids]
            optimizer = torch.optim.AdamW([
                {"params": grid_params, "lr": 1e-2, "weight_decay": 0.0},
                {"params": mlp_params, "lr": float(lr), "weight_decay": float(weight_decay)},
            ])
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))

        steps = int(steps)
        batch_size = int(batch_size)
        last_loss = 0.0
        best_val_acc = None
        with torch.enable_grad():
            model.train()
            for step in range(1, steps + 1):
                if fit_idx.numel() <= batch_size:
                    batch_idx = fit_idx
                else:
                    bsel = torch.randint(0, fit_idx.numel(), (batch_size,), device=device)
                    batch_idx = fit_idx[bsel]
                logits = model(feat[batch_idx])
                loss = F.cross_entropy(
                    logits,
                    labels_compact_all[batch_idx],
                    weight=cls_weight,
                    label_smoothing=float(label_smoothing),
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                last_loss = float(loss.detach().item())

                if step == 1 or step == steps or step % max(100, steps // 5) == 0:
                    model.eval()
                    with torch.no_grad():
                        if val_idx.numel() > 0:
                            vsel = val_idx
                            if vsel.numel() > 65536:
                                vsel = vsel[torch.randperm(vsel.numel(), device=device)[:65536]]
                            v_pred = model(feat[vsel]).argmax(dim=1)
                            val_acc = float((v_pred == labels_compact_all[vsel]).float().mean())
                            best_val_acc = val_acc if best_val_acc is None else max(best_val_acc, val_acc)
                            print(f"[INST-MLP-REFINE] step {step:04d}/{steps} loss={last_loss:.4f} val_acc={val_acc:.3f}")
                        else:
                            print(f"[INST-MLP-REFINE] step {step:04d}/{steps} loss={last_loss:.4f}")
                    model.train()

        pred_ids = torch.zeros(n_g, dtype=torch.long, device=device)
        conf = torch.zeros(n_g, dtype=torch.float32, device=device)
        model.eval()
        infer_chunk = max(1, int(infer_chunk))
        with torch.no_grad():
            for start in range(0, n_g, infer_chunk):
                end = min(start + infer_chunk, n_g)
                logits = model(feat[start:end])
                probs = F.softmax(logits, dim=1)
                c, y = probs.max(dim=1)
                pred_ids[start:end] = compact_to_id[y.long()]
                conf[start:end] = c.float()

    inst_new = inst.clone()
    inst_new[is_bg] = 0

    # 1) Fill foreground ID-0 Gaussians, including IDs just zeroed by noise removal.
    fill_mask = (before_inst == 0) & is_fg & (pred_ids > 0) & (conf >= float(fill_conf))

    # 2) Refine only uncertain positive-ID Gaussians.
    # Reject overwrite if voting was confident or MLP confidence is low.
    if refine_existing and has_vote_stats:
        overwrite_mask = (
            (before_inst > 0)
            & is_fg
            & (~voting_confident)
            & (pred_ids > 0)
            & (pred_ids != before_inst)
            & (conf >= float(overwrite_conf))
        )
    else:
        overwrite_mask = torch.zeros(n_g, dtype=torch.bool, device=device)

    inst_new[fill_mask] = pred_ids[fill_mask]
    inst_new[overwrite_mask] = pred_ids[overwrite_mask]

    gaussians._instance_dc[:n_g, 0] = inst_new.to(dtype=gaussians._instance_dc.dtype)

    n_before = int((before_inst > 0).sum().item())
    n_after = int((inst_new > 0).sum().item())
    n_filled = int(fill_mask.sum().item())
    n_filled_noisy = int((fill_mask & noisy_id_mask_t).sum().item())
    n_overwritten = int(overwrite_mask.sum().item())
    n_protected = int(voting_confident.sum().item())
    n_fg_left = int(((inst_new == 0) & is_fg).sum().item())
    print(
        f"[INST-MLP-REFINE] filled_id0={n_filled} (from_noisy={n_filled_noisy}), "
        f"overwritten_uncertain={n_overwritten}, protected_confident={n_protected}, "
        f"assigned {n_before}/{n_g} → {n_after}/{n_g}, fg_id0_left={n_fg_left}"
    )

    if output_dir is not None:
        import json as _json
        os.makedirs(output_dir, exist_ok=True)
        summary = {
            "completion_backend": str(completion_backend),
            "num_gaussians": n_g,
            "num_teacher_all": n_train_all,
            "num_teacher_used": n_train,
            "num_id0_targets": n_id0_targets,
            "num_uncertain_existing_targets": n_uncertain_existing,
            "num_noisy_zeroed_targets": n_noisy_targets,
            "num_classes": C_out,
            "feature_dim": int(feat.shape[1]),
            "steps": int(steps) if not _use_alt_backend else 0,
            "last_loss": locals().get("last_loss", None),
            "best_val_acc": locals().get("best_val_acc", None),
            "fill_conf": float(fill_conf),
            "overwrite_conf": float(overwrite_conf),
            "refine_existing": bool(refine_existing),
            "has_vote_stats": bool(has_vote_stats),
            "teacher_min_votes": float(teacher_min_votes),
            "teacher_min_margin": float(teacher_min_margin),
            "teacher_max_entropy": float(teacher_max_entropy),
            "protect_min_votes": float(protect_min_votes),
            "protect_min_margin": float(protect_min_margin),
            "protect_max_entropy": float(protect_max_entropy),
            "num_filled_id0": n_filled,
            "num_filled_from_noisy_zeroed": n_filled_noisy,
            "num_overwritten_uncertain": n_overwritten,
            "num_protected_confident": n_protected,
            "num_assigned_before": n_before,
            "num_assigned_after": n_after,
            "fg_id0_left": n_fg_left,
        }
        with open(os.path.join(output_dir, "instance_mlp_refine_summary.json"), "w") as _f:
            _json.dump(summary, _f, indent=2)
        print(f"[INST-MLP-REFINE] diagnostics → {output_dir}")

    del feat
    if not _use_alt_backend:
        del model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"num_filled": n_filled, "num_overwritten": n_overwritten, "num_assigned_after": n_after}

def apply_semantic_feature_mlp_fill(
    gaussians,
    num_semantic_classes,
    sem_votes=None,
    sem_weight_by_class=None,
    output_dir=None,
    fill_conf=0.55,
    train_min_conf=0.0,
    train_min_votes=1.0,
    hidden_dim=128,
    num_layers=4,
    dropout=0.10,
    steps=1500,
    batch_size=8192,
    lr=1e-3,
    weight_decay=1e-4,
    max_train_points=200000,
    val_frac=0.10,
    label_smoothing=0.02,
    max_class_weight=10.0,
    posenc_freqs=4,
    overwrite=False,
    max_fill_points=0,
    infer_chunk=262144,
):
    """Train a per-scene MLP on voted Gaussian semantic labels and fill unlabeled Gaussians.

    The model predicts classes 1..C-1 only.  Class 0 remains the reserved void/unassigned class,
    so the default behavior is conservative: fill only semantic==0 Gaussians whose MLP confidence
    exceeds fill_conf.

    Reuses the shared instance-MLP feature family (`_build_inst_mlp_features`:
    normalised-XYZ PE + DC colour, standardised) and `_inst_mlp_balanced_subsample`
    so semantic and instance MLPs use the same Gaussian-level input.
    """
    if not hasattr(gaussians, "_semantic_dc"):
        print("[SEM-MLP] skipped: gaussians has no _semantic_dc")
        return {"skipped": "no_semantic_dc"}

    C = int(num_semantic_classes)
    if C <= 1:
        print(f"[SEM-MLP] skipped: num_semantic_classes={C}")
        return {"skipped": "num_semantic_classes<=1"}

    sem = gaussians._semantic_dc[:, 0].detach().long()
    n_g = int(sem.shape[0])
    device = sem.device
    valid_label = (sem > 0) & (sem < C)

    vote_conf = torch.ones(n_g, device=device, dtype=torch.float32)
    vote_total = torch.ones(n_g, device=device, dtype=torch.float32)
    if sem_votes is not None:
        v = sem_votes[:n_g].detach().float()
        vote_total = v.sum(dim=1)
        vote_top = v.max(dim=1).values if v.numel() else torch.zeros_like(vote_total)
        vote_conf = vote_top / vote_total.clamp_min(1e-6)
        valid_label = valid_label & (vote_total >= float(train_min_votes)) & (vote_conf >= float(train_min_conf))

    train_idx_all = valid_label.nonzero(as_tuple=True)[0]
    n_train_all = int(train_idx_all.numel())
    if n_train_all < 32:
        print(f"[SEM-MLP] skipped: too few training Gaussians ({n_train_all})")
        return {"skipped": "too_few_train", "n_train": n_train_all}

    labels_shifted_all = (sem - 1).clamp(min=0, max=C - 2)
    train_idx = _inst_mlp_balanced_subsample(
        train_idx_all, labels_shifted_all, int(max_train_points), C - 1
    )
    n_train = int(train_idx.numel())

    print(
        f"[SEM-MLP] building features: N={n_g}, train={n_train}/{n_train_all}, "
        f"C={C}, fill_conf={fill_conf}, overwrite={overwrite}"
    )
    # Reuse the shared instance-MLP feature builder (normalised-XYZ PE + DC colour,
    # standardised) so semantic and instance MLPs share the same input family.
    feat = _build_inst_mlp_features(gaussians, n_g, posenc_freqs=posenc_freqs)
    labels_shifted = labels_shifted_all

    # Train/val split.  Keep it scene-local and class-balanced; this is a transductive filler.
    perm = torch.randperm(n_train, device=device)
    train_idx = train_idx[perm]
    n_val = int(max(0, min(n_train - 1, round(n_train * float(val_frac))))) if n_train > 1 else 0
    val_idx = train_idx[:n_val] if n_val > 0 else train_idx[:0]
    fit_idx = train_idx[n_val:] if n_val > 0 else train_idx
    if fit_idx.numel() == 0:
        fit_idx = train_idx
        val_idx = train_idx[:0]

    present_out = torch.zeros(C - 1, dtype=torch.bool, device=device)
    present_out[labels_shifted[fit_idx].unique()] = True
    if not present_out.any():
        print("[SEM-MLP] skipped: no present classes after split")
        return {"skipped": "no_present_classes"}
    if int(present_out.sum().item()) < 2 and C > 2:
        print("[SEM-MLP] skipped: fewer than two non-void classes in the training labels; "
              "MLP completion would collapse unlabeled Gaussians to one class")
        return {"skipped": "less_than_two_present_classes", "n_train": n_train}

    counts = torch.bincount(labels_shifted[fit_idx], minlength=C - 1).float()
    cls_weight = torch.ones(C - 1, device=device, dtype=torch.float32)
    present_counts = counts[present_out]
    if present_counts.numel() > 0:
        mean_count = present_counts.mean().clamp_min(1.0)
        cls_weight[present_out] = torch.sqrt(mean_count / counts[present_out].clamp_min(1.0))
        cls_weight = cls_weight.clamp(max=float(max_class_weight))

    model = GaussianSemanticFeatureMLP(
        in_dim=feat.shape[1],
        out_dim=C - 1,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    steps = int(steps)
    batch_size = int(batch_size)
    best_val_acc = None
    last_loss = 0.0
    with torch.enable_grad():
        model.train()
        for step in range(1, steps + 1):
            if fit_idx.numel() <= batch_size:
                batch_idx = fit_idx
            else:
                bsel = torch.randint(0, fit_idx.numel(), (batch_size,), device=device)
                batch_idx = fit_idx[bsel]
            logits = model(feat[batch_idx])
            loss = F.cross_entropy(
                logits,
                labels_shifted[batch_idx],
                weight=cls_weight,
                label_smoothing=float(label_smoothing),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            last_loss = float(loss.detach().item())

            if step == 1 or step == steps or step % max(100, steps // 5) == 0:
                model.eval()
                with torch.no_grad():
                    if val_idx.numel() > 0:
                        vsel = val_idx
                        if vsel.numel() > 65536:
                            vsel = vsel[torch.randperm(vsel.numel(), device=device)[:65536]]
                        v_logits = model(feat[vsel])
                        v_logits[:, ~present_out] = -1e9
                        v_pred = v_logits.argmax(dim=1)
                        val_acc = float((v_pred == labels_shifted[vsel]).float().mean().item())
                        best_val_acc = val_acc if best_val_acc is None else max(best_val_acc, val_acc)
                        print(f"[SEM-MLP] step {step:04d}/{steps} loss={last_loss:.4f} val_acc={val_acc:.3f}")
                    else:
                        print(f"[SEM-MLP] step {step:04d}/{steps} loss={last_loss:.4f}")
                model.train()

    # Inference over all Gaussians in chunks.
    model.eval()
    pred = torch.zeros(n_g, dtype=torch.long, device=device)
    conf = torch.zeros(n_g, dtype=torch.float32, device=device)
    with torch.no_grad():
        for start in range(0, n_g, int(infer_chunk)):
            end = min(start + int(infer_chunk), n_g)
            logits = model(feat[start:end])
            logits[:, ~present_out] = -1e9
            probs = F.softmax(logits, dim=1)
            c, y = probs.max(dim=1)
            pred[start:end] = y.long() + 1
            conf[start:end] = c.float()

    before_sem = sem.clone()
    if overwrite:
        fill_mask = (pred > 0) & (pred < C) & (conf >= float(fill_conf))
    else:
        fill_mask = (before_sem == 0) & (pred > 0) & (pred < C) & (conf >= float(fill_conf))

    if int(max_fill_points) > 0 and int(fill_mask.sum().item()) > int(max_fill_points):
        fill_idx_all = fill_mask.nonzero(as_tuple=True)[0]
        keep_order = torch.argsort(conf[fill_idx_all], descending=True)[:int(max_fill_points)]
        keep_idx = fill_idx_all[keep_order]
        new_mask = torch.zeros_like(fill_mask)
        new_mask[keep_idx] = True
        fill_mask = new_mask

    sem_new = before_sem.clone()
    sem_new[fill_mask] = pred[fill_mask]
    gaussians._semantic_dc[:n_g, 0] = sem_new.to(dtype=gaussians._semantic_dc.dtype)

    n_before = int((before_sem > 0).sum().item())
    n_after = int((sem_new > 0).sum().item())
    n_filled = int(fill_mask.sum().item())
    n_changed = int((before_sem != sem_new).sum().item())
    print(
        f"[SEM-MLP] filled={n_filled}, changed={n_changed}, "
        f"assigned {n_before}/{n_g} -> {n_after}/{n_g} "
        f"({n_before / max(n_g,1):.1%} -> {n_after / max(n_g,1):.1%})"
    )

    # Lightweight diagnostics.
    before_counts = torch.bincount(before_sem.clamp(0, C - 1), minlength=C).detach().cpu().tolist()
    after_counts = torch.bincount(sem_new.clamp(0, C - 1), minlength=C).detach().cpu().tolist()
    fill_counts = torch.bincount(pred[fill_mask].clamp(0, C - 1), minlength=C).detach().cpu().tolist() if n_filled > 0 else [0] * C
    summary = {
        "num_gaussians": n_g,
        "num_semantic_classes": C,
        "num_train_all": n_train_all,
        "num_train_used": n_train,
        "num_val": int(val_idx.numel()),
        "feature_dim": int(feat.shape[1]),
        "steps": steps,
        "batch_size": batch_size,
        "last_loss": last_loss,
        "best_val_acc": best_val_acc,
        "fill_conf": float(fill_conf),
        "train_min_conf": float(train_min_conf),
        "train_min_votes": float(train_min_votes),
        "overwrite": bool(overwrite),
        "num_assigned_before": n_before,
        "num_assigned_after": n_after,
        "num_filled": n_filled,
        "num_changed": n_changed,
        "class_counts_before": before_counts,
        "class_counts_after": after_counts,
        "class_counts_filled": fill_counts,
        "present_train_classes": [int(x) + 1 for x in torch.nonzero(present_out, as_tuple=True)[0].detach().cpu().tolist()],
    }

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "semantic_mlp_fill_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        rows = []
        for cid in range(C):
            rows.append({
                "class_id": cid,
                "before": int(before_counts[cid]),
                "after": int(after_counts[cid]),
                "filled_as_class": int(fill_counts[cid]),
            })
        _sv_write_csv(os.path.join(output_dir, "semantic_mlp_fill_class_counts.csv"), rows)
        print(f"[SEM-MLP] wrote diagnostics to {output_dir}")

    del feat, model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def compute_object_and_entropy_loss(logits, gt_obj, original_gt_obj):
    """
    logits: (C, H, W)
    gt_obj/original_gt_obj: (H, W)
    """
    pred = get_pred_from_logits(logits)
    logits_bchw = logits.unsqueeze(0)
    new_gt = relabel_gt_by_majority(pred, gt_obj, original_gt_obj)
    mask = (new_gt != 0)

    if mask.any():
        logits_flat = logits_bchw.permute(0, 2, 3, 1).reshape(-1, logits_bchw.shape[1])
        new_gt_flat = new_gt.reshape(-1)
        mask_flat = mask.reshape(-1)

        logits_masked = logits_flat[mask_flat]
        gt_masked = new_gt_flat[mask_flat]
        object_loss = F.cross_entropy(logits_masked, gt_masked)
    else:
        object_loss = torch.tensor(0.0, device=logits.device)

    eps = 1e-8
    logits_nz = logits_bchw[:, 1:, :, :]
    p_nz = F.softmax(logits_nz, dim=1)
    entropy_map = -(p_nz * p_nz.clamp_min(eps).log()).sum(dim=1)

    if mask.any():
        entropy_loss = entropy_map[mask].mean()
    else:
        entropy_loss = torch.tensor(0.0, device=logits.device)

    return pred, new_gt, object_loss, entropy_loss


# ------------------------- File B final separation-veto merge -------------------------

def _sv_safe_div(a, b, eps=1e-9):
    return float(a) / float(b + eps)


def _sv_write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        with open(path, "w", newline="") as f:
            f.write("")
        return
    keys = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in keys})


def _sv_pair_key(a, b):
    a, b = int(a), int(b)
    return (a, b) if a < b else (b, a)


def _sv_get_id_semantics_and_counts(gaussians, n_g=None):
    assigned = gaussians._instance_dc[:, 0].detach().long()
    if n_g is not None:
        assigned = assigned[:n_g]
    if hasattr(gaussians, "_semantic_dc"):
        sem = gaussians._semantic_dc[:, 0].detach().long()
        if n_g is not None:
            sem = sem[:n_g]
    else:
        sem = torch.zeros_like(assigned)

    id_sem, id_count = {}, {}
    ids = assigned[assigned > 0].unique().tolist()
    for iid in ids:
        iid = int(iid)
        m = assigned == iid
        id_count[iid] = int(m.sum().item())
        vals, cnts = torch.unique(sem[m], return_counts=True)
        id_sem[iid] = int(vals[cnts.argmax()].item()) if cnts.numel() > 0 else -1
    return id_sem, id_count


def _sv_dominant_gt_info(pred_inst, gt_inst, min_visible_pixels=30):
    """For each visible predicted ID, find its dominant pseudo-GT instance."""
    out = {}
    ids = pred_inst[pred_inst > 0].unique().tolist()
    for pid in ids:
        pid = int(pid)
        pm = pred_inst == pid
        n_pix = int(pm.sum().item())
        if n_pix < min_visible_pixels:
            continue
        g = gt_inst[pm]
        g = g[g > 0]
        if g.numel() == 0:
            continue
        vals, cnts = torch.unique(g, return_counts=True)
        top_i = int(cnts.argmax().item())
        top_gt = int(vals[top_i].item())
        top_frac = float(cnts[top_i].item()) / max(n_pix, 1)
        out[pid] = {"top_gt": top_gt, "top_gt_frac": top_frac, "n_pix": n_pix}
    return out


def _sv_connected_components_by_gt(gt_inst):
    gt_np = gt_inst.detach().cpu().numpy().astype(np.int64)
    cc_by_gt = {}
    for gid in np.unique(gt_np):
        gid = int(gid)
        if gid <= 0:
            continue
        labels, _ = ndimage.label(gt_np == gid)
        cc_by_gt[gid] = labels.astype(np.int32)
    return gt_np, cc_by_gt


def _sv_get_original_pseudo_instance(cam, device):
    """Use original pseudo-GT objects, not relabeled cam.instances.

    During instance voting the code writes relabeled labels into
    cam.instances.  Separation-veto evidence must instead be measured against
    the original pseudo-GT mask in cam.objects; otherwise the veto becomes
    circular and can miss close-object false merges.
    """
    gt = getattr(cam, "objects", None)
    if gt is None:
        gt = get_camera_instance_maps(cam)
    gt = gt.long()
    if gt.dim() > 2:
        gt = gt.view(-1, gt.shape[-2], gt.shape[-1])[0]
    return gt.to(device)


def _sv_dominant_cc_for_pair(pred_np, cc_labels, pid, gt_mask_np):
    mask = (pred_np == int(pid)) & gt_mask_np
    if not np.any(mask):
        return 0
    cc_vals = cc_labels[mask]
    cc_vals = cc_vals[cc_vals > 0]
    if cc_vals.size == 0:
        return 0
    vals, cnts = np.unique(cc_vals, return_counts=True)
    return int(vals[int(np.argmax(cnts))])


def _sv_edge_score(r):
    # [SIMPLIFIED] Rank candidate merges by shape containment and view support,
    # penalized by multi-view separation evidence. The iou_union / iou_gain /
    # soft_min_frac / min_gt_frac / hub_degree terms were dropped together with
    # their thresholds, which a leave-one-out PQ ablation on Replica+ScanNet
    # showed to be non-binding.
    return (
        2.0 * float(r.get("max_min_containment", 0.0))
        + 0.05 * min(float(r.get("unique_views", 0)), 10.0)
        - 1.20 * float(r.get("sep_diff_gt_ratio", 0.0))
        - 0.80 * float(r.get("pos_diff_cc_ratio", 0.0))
    )


def collect_final_sep_veto_merge_rows(
    gaussians,
    scene,
    pipe,
    background,
    dataset,
    n_g_cur,
    min_region_pixels=50,
    active_hard_min_frac=0.02,
    active_soft_min_frac=0.02,
    max_active_ids_per_gt=8,
    min_visible_pixels=30,
    sep_dom_frac=0.30,
):
    """Collect positive split evidence and negative multi-view separation evidence.

    This is intentionally class-agnostic: close chairs, close tables, or any other
    class are treated the same. A pair is rejected if many co-visible views place
    its two IDs in different pseudo-GT instances.
    """
    id_sem, id_count = _sv_get_id_semantics_and_counts(gaussians, n_g_cur)
    max_inst_id = int(max([0] + list(id_count.keys())))

    pair_aggs = {}
    sep_views = defaultdict(set)
    covis_views = defaultdict(set)
    pos_same_cc_views = defaultdict(set)
    pos_diff_cc_views = defaultdict(set)

    cams = scene.getTrainCameras()
    for cam in tqdm(cams, desc="[FINAL SEP MERGE] collect view evidence"):
        pkg = render(
            cam,
            gaussians,
            pipe,
            background,
            num_obj_slots=dataset.num_obj_slots,
            num_median_slots=dataset.num_median_slots,
        )
        pred_inst = get_instance_pred(
            gaussians,
            pkg["gaussian_ids"].detach(),
            pkg["gaussian_weights"].detach(),
        )
        gt_inst = _sv_get_original_pseudo_instance(cam, pred_inst.device).long()
        if gt_inst.shape != pred_inst.shape:
            gt_inst = F.interpolate(gt_inst[None, None].float(), size=pred_inst.shape, mode="nearest")[0, 0].long()

        view_name = str(cam.image_name)

        # Negative evidence: co-visible but assigned to different pseudo-GT instances.
        id_info = _sv_dominant_gt_info(pred_inst, gt_inst, min_visible_pixels=min_visible_pixels)
        visible = sorted(id_info.keys())
        for i in range(len(visible)):
            a = visible[i]
            ia = id_info[a]
            for j in range(i + 1, len(visible)):
                b = visible[j]
                ib = id_info[b]
                pair = _sv_pair_key(a, b)
                covis_views[pair].add(view_name)
                if (
                    ia["top_gt"] != ib["top_gt"]
                    and ia["top_gt_frac"] >= sep_dom_frac
                    and ib["top_gt_frac"] >= sep_dom_frac
                ):
                    sep_views[pair].add(view_name)

        # Positive evidence: two IDs jointly explain one pseudo-GT instance.
        slot_ids = gaussians.get_instance[pkg["gaussian_ids"].clamp(min=0).long(), 0].long()
        invalid = pkg["gaussian_ids"] < 0
        slot_ids = slot_ids.masked_fill(invalid, 0)
        slot_w = pkg["gaussian_weights"].detach().masked_fill(invalid, 0.0)

        valid_pred = pred_inst[pred_inst > 0]
        if valid_pred.numel() == 0:
            del pkg, pred_inst, gt_inst, slot_ids, slot_w
            torch.cuda.empty_cache()
            continue
        pv, pc = torch.unique(valid_pred, return_counts=True)
        pred_sizes = {int(k): int(v) for k, v in zip(pv.detach().cpu().tolist(), pc.detach().cpu().tolist())}

        gt_np, cc_by_gt = _sv_connected_components_by_gt(gt_inst)
        pred_np = pred_inst.detach().cpu().numpy().astype(np.int64)

        gt_ids = gt_inst.unique()
        gt_ids = gt_ids[gt_ids > 0]
        for gt_id_t in gt_ids.tolist():
            gt_id = int(gt_id_t)
            gt_mask = gt_inst == gt_id
            gt_size = int(gt_mask.sum().item())
            if gt_size < min_region_pixels:
                continue

            pred_in_gt = pred_inst[gt_mask]
            pred_in_gt = pred_in_gt[pred_in_gt > 0]
            if pred_in_gt.numel() == 0:
                continue
            hard_ids_t, hard_cnts_t = torch.unique(pred_in_gt, return_counts=True)
            hard_counts = {int(k): int(v) for k, v in zip(hard_ids_t.detach().cpu().tolist(), hard_cnts_t.detach().cpu().tolist())}

            ids_flat = slot_ids[:, gt_mask].reshape(-1)
            w_flat = slot_w[:, gt_mask].reshape(-1).float()
            valid_soft = (ids_flat > 0) & (w_flat > 1e-4)
            soft_fracs = {}
            if valid_soft.any():
                max_scatter = max(max_inst_id + 1, int(ids_flat[valid_soft].max().item()) + 1)
                mass = torch.zeros(max_scatter, dtype=torch.float32, device=ids_flat.device)
                mass.scatter_add_(0, ids_flat[valid_soft].clamp(0, max_scatter - 1), w_flat[valid_soft])
                total_mass = float(mass.sum().clamp_min(1e-6).item())
                for iid in torch.nonzero(mass > 0, as_tuple=True)[0].tolist():
                    iid = int(iid)
                    if iid > 0:
                        soft_fracs[iid] = float((mass[iid] / total_mass).item())

            active = set()
            for pid, cnt in hard_counts.items():
                if cnt / max(gt_size, 1) >= active_hard_min_frac:
                    active.add(pid)
            for pid, frac in soft_fracs.items():
                if frac >= active_soft_min_frac:
                    active.add(pid)
            active = [int(x) for x in active if int(x) > 0]
            if len(active) < 2:
                continue
            active.sort(key=lambda pid: hard_counts.get(pid, 0) / max(gt_size, 1) + soft_fracs.get(pid, 0.0), reverse=True)
            active = active[:max_active_ids_per_gt]

            gt_mask_np = (gt_np == gt_id)
            cc_labels = cc_by_gt.get(gt_id, None)

            for ii in range(len(active)):
                for jj in range(ii + 1, len(active)):
                    a, b = _sv_pair_key(active[ii], active[jj])
                    cnt_a = int(hard_counts.get(a, 0))
                    cnt_b = int(hard_counts.get(b, 0))
                    if cnt_a <= 0 and cnt_b <= 0:
                        continue
                    pred_size_a = max(1, int(pred_sizes.get(a, 0)))
                    pred_size_b = max(1, int(pred_sizes.get(b, 0)))
                    # [SIMPLIFIED] Only shape containment is kept as a positive
                    # gate; iou_union / iou_gain / min_gt_frac / soft_min_frac
                    # were dropped with their (non-binding) thresholds.
                    min_containment = min(_sv_safe_div(cnt_a, pred_size_a), _sv_safe_div(cnt_b, pred_size_b))

                    pair = (a, b)
                    # Same-pseudo-GT support is also a co-visible observation.
                    # Without this, sep_diff_gt_ratio can be overestimated and
                    # positive ratios can exceed 1 when the dominant-GT pass misses
                    # a same-GT view.
                    covis_views[pair].add(view_name)
                    if pair not in pair_aggs:
                        pair_aggs[pair] = {
                            "a": a, "b": b, "records": 0,
                            "unique_views_set": set(), "unique_gt_keys_set": set(),
                            "max_min_containment": 0.0,
                            "sum_min_containment": 0.0,
                            "examples": [],
                        }
                    ag = pair_aggs[pair]
                    ag["records"] += 1
                    ag["unique_views_set"].add(view_name)
                    ag["unique_gt_keys_set"].add(f"{view_name}:{gt_id}")
                    ag["max_min_containment"] = max(float(ag["max_min_containment"]), float(min_containment))
                    ag["sum_min_containment"] += float(min_containment)
                    if len(ag["examples"]) < 5:
                        ag["examples"].append({
                            "view": view_name, "gt_id": gt_id,
                            "min_containment": float(min_containment),
                            "cnt_a": cnt_a, "cnt_b": cnt_b, "gt_size": gt_size,
                        })

                    if cc_labels is not None:
                        cc_a = _sv_dominant_cc_for_pair(pred_np, cc_labels, a, gt_mask_np)
                        cc_b = _sv_dominant_cc_for_pair(pred_np, cc_labels, b, gt_mask_np)
                        if cc_a > 0 and cc_b > 0 and cc_a == cc_b:
                            pos_same_cc_views[pair].add(view_name)
                        elif cc_a > 0 and cc_b > 0 and cc_a != cc_b:
                            pos_diff_cc_views[pair].add(view_name)

        del pkg, pred_inst, gt_inst, slot_ids, slot_w
        torch.cuda.empty_cache()

    rows = []
    for pair in sorted(pair_aggs.keys()):
        ag = pair_aggs[pair]
        rec = max(1, int(ag["records"]))
        cov = max(1, len(covis_views.get(pair, set())))
        pos_same_gt_views = len(ag["unique_views_set"])
        pos_diff_cc = len(pos_diff_cc_views.get(pair, set()))
        pos_same_cc = len(pos_same_cc_views.get(pair, set()))
        sem_a, sem_b = id_sem.get(pair[0], -1), id_sem.get(pair[1], -1)
        row = {
            "pair": f"{pair[0]},{pair[1]}",
            "a": pair[0], "b": pair[1],
            "records": int(ag["records"]),
            "unique_views": len(ag["unique_views_set"]),
            "unique_gt_keys": len(ag["unique_gt_keys_set"]),
            "max_min_containment": float(ag["max_min_containment"]),
            "mean_min_containment": float(ag["sum_min_containment"]) / rec,
            "same_semantic": int(sem_a >= 0 and sem_a == sem_b),
            "sem_a": sem_a, "sem_b": sem_b,
            "gauss_count_a": int(id_count.get(pair[0], 0)),
            "gauss_count_b": int(id_count.get(pair[1], 0)),
            "co_visible_views": len(covis_views.get(pair, set())),
            "pos_same_gt_views": pos_same_gt_views,
            "pos_same_cc_views": pos_same_cc,
            "pos_diff_cc_views": pos_diff_cc,
            "sep_diff_gt_views": len(sep_views.get(pair, set())),
            "pos_same_gt_ratio": _sv_safe_div(pos_same_gt_views, cov),
            "pos_same_cc_ratio": _sv_safe_div(pos_same_cc, cov),
            "pos_diff_cc_ratio": _sv_safe_div(pos_diff_cc, cov),
            "sep_diff_gt_ratio": _sv_safe_div(len(sep_views.get(pair, set())), cov),
            "diff_cc_given_same_gt_ratio": _sv_safe_div(pos_diff_cc, max(1, pos_same_gt_views)),
            "examples_json": json.dumps(ag["examples"], ensure_ascii=False),
        }
        rows.append(row)

    for r in rows:
        r["edge_score"] = _sv_edge_score(r)
    rows.sort(key=lambda r: float(r.get("edge_score", 0.0)), reverse=True)
    return rows


def apply_final_separation_veto_merge(
    gaussians,
    scene,
    pipe,
    background,
    dataset,
    n_g_cur,
    out_dir,
    min_region_pixels=50,
    active_hard_min_frac=0.02,
    active_soft_min_frac=0.02,
    max_active_ids_per_gt=8,
    min_visible_pixels=30,
    sep_dom_frac=0.30,
    max_sep_ratio=0.30,
    max_diff_cc_ratio=0.25,
    max_diff_cc_given_same_gt=0.50,
    shape_containment=0.80,
):
    rows = collect_final_sep_veto_merge_rows(
        gaussians=gaussians,
        scene=scene,
        pipe=pipe,
        background=background,
        dataset=dataset,
        n_g_cur=n_g_cur,
        min_region_pixels=min_region_pixels,
        active_hard_min_frac=active_hard_min_frac,
        active_soft_min_frac=active_soft_min_frac,
        max_active_ids_per_gt=max_active_ids_per_gt,
        min_visible_pixels=min_visible_pixels,
        sep_dom_frac=sep_dom_frac,
    )

    def pass_base(r):
        # [SIMPLIFIED] Positive gate is now same-semantic + shape containment only.
        return (
            bool(r.get("same_semantic", 0))
            and float(r.get("max_min_containment", 0.0)) >= shape_containment
        )

    def pass_sep(r):
        return (
            float(r.get("sep_diff_gt_ratio", 0.0)) <= max_sep_ratio
            and float(r.get("pos_diff_cc_ratio", 0.0)) <= max_diff_cc_ratio
            and float(r.get("diff_cc_given_same_gt_ratio", 0.0)) <= max_diff_cc_given_same_gt
        )

    for r in rows:
        r["pass_base_shape"] = int(pass_base(r))
        r["pass_separation_veto"] = int(pass_sep(r))
        r["pass_final_sep_merge"] = int(pass_base(r) and pass_sep(r))

    candidates = [r for r in rows if r["pass_final_sep_merge"]]
    candidates.sort(key=lambda r: float(r.get("edge_score", 0.0)), reverse=True)

    used = set()
    selected = []
    id_map = {}
    assigned = gaussians._instance_dc[:n_g_cur, 0].detach().long().clone()
    for r in candidates:
        a, b = int(r["a"]), int(r["b"])
        if a in used or b in used:
            continue
        ca = int(r.get("gauss_count_a", int((assigned == a).sum().item())))
        cb = int(r.get("gauss_count_b", int((assigned == b).sum().item())))
        keep, drop = (a, b) if ca >= cb else (b, a)
        id_map[drop] = keep
        used.add(a); used.add(b)
        rr = dict(r)
        rr["keep_id"] = keep
        rr["drop_id"] = drop
        rr["selected_by"] = "final_shape_sep_veto_non_chaining"
        selected.append(rr)

    if id_map:
        new_assigned = assigned.clone()
        for old_id, new_id in id_map.items():
            new_assigned[assigned == int(old_id)] = int(new_id)
        gaussians._instance_dc[:n_g_cur, 0] = new_assigned.to(torch.int32)

    os.makedirs(out_dir, exist_ok=True)
    _sv_write_csv(os.path.join(out_dir, "final_sep_veto_pair_evidence.csv"), rows)
    _sv_write_csv(os.path.join(out_dir, "final_sep_veto_selected_merges.csv"), selected)
    summary = {
        "num_pairs": len(rows),
        "num_candidates_after_base_and_sep": len(candidates),
        "num_selected_non_chaining": len(selected),
        "num_id_remaps": len(id_map),
        "id_map": {str(k): int(v) for k, v in id_map.items()},
        "thresholds": {
            "max_sep_ratio": max_sep_ratio,
            "max_diff_cc_ratio": max_diff_cc_ratio,
            "max_diff_cc_given_same_gt": max_diff_cc_given_same_gt,
            "shape_containment": shape_containment,
        },
    }
    with open(os.path.join(out_dir, "final_sep_veto_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return len(id_map), summary


# ------------------------- File B Gaussian-level instance semantic consensus -------------------------

def apply_gaussian_instance_semantic_consensus(
    gaussians,
    scene=None,
    pipe=None,
    background=None,
    dataset=None,
    num_semantic_classes=None,
    mode="count",
    mapping_views="train",
    top_frac=0.0,
    min_gaussians=1,
    ignore_inst0=True,
    output_csv=None,
):
    """Assign one semantic class to all Gaussians that share a predicted instance ID.

    This is the Gaussian/PLY-level counterpart of the successful post-processing
    variant `global_inst_majority__tf0_mp1`, but it modifies
    `gaussians._semantic_dc` before saving/rendering so that the existing
    renderer and `evaluate.py` can be used unchanged.

    Modes:
      - count:        each Gaussian votes once with its current semantic label.
      - opacity:      each Gaussian votes with opacity weight.
      - render_slot:  visible rendered slots vote with alpha/raster weight.
      - render_pixel: first render current pred_sem/pred_inst maps, then build
                      the same pixel-level histogram as post-processing; finally
                      write the selected semantic back to all Gaussians with
                      the corresponding instance ID. This is the closest to the
                      previous eval_render post-process behavior.

    Notes:
      `count` is cheap but not equivalent to PQ/eval behavior because invisible,
      tiny, or occluded Gaussians count equally. `render_pixel` is usually the
      safest if the goal is to preserve the post-process gain while still saving
      a PLY-level semantic field.
    """
    if not hasattr(gaussians, "_semantic_dc") or not hasattr(gaussians, "_instance_dc"):
        print("[GAUSS-SEM-CONSENSUS] skipped: gaussians has no _semantic_dc/_instance_dc")
        return []

    sem = gaussians._semantic_dc[:, 0].detach().long()
    inst = gaussians._instance_dc[:, 0].detach().long()
    device = sem.device
    N = int(sem.shape[0])

    if num_semantic_classes is None:
        max_sem = int(sem.max().item()) if sem.numel() else 0
        num_semantic_classes = max(max_sem + 1, 2)
    C = int(num_semantic_classes)

    hist = defaultdict(lambda: torch.zeros(C, dtype=torch.float64, device=device))
    raw_counts = defaultdict(int)

    def _add_hist(inst_ids, sem_ids, weights=None):
        inst_ids = inst_ids.detach().long().reshape(-1)
        sem_ids = sem_ids.detach().long().reshape(-1)
        valid = (sem_ids > 0) & (sem_ids < C)
        if ignore_inst0:
            valid = valid & (inst_ids > 0)
        else:
            valid = valid & (inst_ids >= 0)
        if not valid.any():
            return
        inst_v = inst_ids[valid]
        sem_v = sem_ids[valid]
        if weights is None:
            w_v = torch.ones_like(sem_v, dtype=torch.float64, device=device)
        else:
            w_v = weights.detach().reshape(-1)[valid].to(device=device, dtype=torch.float64)
        for iid in inst_v.unique().tolist():
            iid = int(iid)
            m = inst_v == iid
            hist[iid].scatter_add_(0, sem_v[m].clamp(0, C - 1), w_v[m])
            raw_counts[iid] += int(m.sum().item())

    mode = str(mode).lower()
    if mode in ("count", "opacity"):
        valid_inst = (inst > 0) if ignore_inst0 else (inst >= 0)
        valid = valid_inst & (sem > 0) & (sem < C)
        weights = None
        if mode == "opacity":
            try:
                weights = gaussians.get_opacity.squeeze().detach().float().clamp(min=0)[:N]
            except Exception:
                print("[GAUSS-SEM-CONSENSUS] opacity mode requested, but opacity unavailable; falling back to count")
                weights = None
        _add_hist(inst[valid], sem[valid], None if weights is None else weights[valid])

    elif mode in ("render_slot", "render_pixel"):
        if scene is None or pipe is None or background is None or dataset is None:
            raise ValueError("render_slot/render_pixel consensus requires scene, pipe, background, and dataset")

        if mapping_views == "train":
            cams = list(scene.getTrainCameras())
        elif mapping_views == "test":
            cams = list(scene.getTestCameras())
        elif mapping_views == "all":
            cams = list(scene.getTrainCameras()) + list(scene.getTestCameras())
        else:
            raise ValueError(f"Unknown mapping_views={mapping_views!r}; expected train/test/all")

        print(f"[GAUSS-SEM-CONSENSUS] collecting {mode} histogram from {len(cams)} {mapping_views} views")
        for cam in tqdm(cams, desc=f"Gaussian semantic consensus ({mode})"):
            pkg = render(
                cam, gaussians, pipe, background,
                num_obj_slots=dataset.num_obj_slots,
                num_median_slots=dataset.num_median_slots,
            )
            # Keep the same keys used elsewhere in this training file.
            slot_ids = pkg.get("gaussian_ids", pkg.get("median_gaussian_ids"))
            slot_w = pkg.get("gaussian_weights", pkg.get("median_gaussian_weights"))
            if slot_ids is None or slot_w is None:
                raise KeyError("renderer output must contain gaussian_ids/gaussian_weights or median_gaussian_ids/median_gaussian_weights")

            if mode == "render_slot":
                gids = slot_ids.detach().long().clamp(min=0)
                invalid = slot_ids < 0
                s_slot = sem[gids].masked_fill(invalid, 0)
                i_slot = inst[gids].masked_fill(invalid, 0)
                w_slot = slot_w.detach().float().masked_fill(invalid, 0.0)
                _add_hist(i_slot.reshape(-1), s_slot.reshape(-1), w_slot.reshape(-1))
            else:
                # Match the previous post-process statistic: histogram over
                # rendered pred_semantics inside rendered pred_surrogateid.
                pred_sem = get_semantic_pred(gaussians, slot_ids.detach(), slot_w.detach()).long()
                pred_inst = get_instance_pred(gaussians, slot_ids.detach(), slot_w.detach()).long()
                _add_hist(pred_inst.reshape(-1), pred_sem.reshape(-1), None)

            del pkg, slot_ids, slot_w
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        raise ValueError(f"Unknown gaussian semantic consensus mode: {mode}")

    rows = []
    sem_new = sem.clone()
    changed_gaussians_total = 0
    changed_ids = 0

    for iid in sorted(hist.keys()):
        h = hist[iid]
        total = float(h.sum().item())
        if total <= 0:
            continue
        top_class = int(torch.argmax(h).item())
        top_mass = float(h[top_class].item())
        frac = top_mass / max(total, 1e-12)
        inst_mask = inst == int(iid)
        n_gauss = int(inst_mask.sum().item())
        old_vals = sem[inst_mask]
        old_nonzero = old_vals[old_vals > 0]
        old_major = 0
        if old_nonzero.numel() > 0:
            old_major = int(torch.bincount(old_nonzero.clamp(0, C - 1), minlength=C).argmax().item())

        apply = (top_class > 0) and (frac >= float(top_frac)) and (n_gauss >= int(min_gaussians))
        n_changed = 0
        if apply:
            before = sem_new[inst_mask]
            sem_new[inst_mask] = top_class
            n_changed = int((before != top_class).sum().item())
            changed_gaussians_total += n_changed
            if n_changed > 0:
                changed_ids += 1

        rows.append({
            "instance_id": int(iid),
            "selected_semantic": int(top_class),
            "old_majority_semantic": int(old_major),
            "top_frac": frac,
            "top_mass": top_mass,
            "total_mass": total,
            "num_gaussians_in_instance": n_gauss,
            "num_vote_observations": int(raw_counts.get(int(iid), 0)),
            "applied": int(apply),
            "num_changed_gaussians": int(n_changed),
        })

    gaussians._semantic_dc[:N, 0] = sem_new.to(dtype=gaussians._semantic_dc.dtype)

    print(
        f"[GAUSS-SEM-CONSENSUS] mode={mode}, mapping_views={mapping_views}, "
        f"ids_with_hist={len(hist)}, changed_ids={changed_ids}, "
        f"changed_gaussians={changed_gaussians_total}/{N}, "
        f"top_frac>={top_frac}, min_gaussians>={min_gaussians}"
    )

    if output_csv is not None:
        try:
            _sv_write_csv(output_csv, rows)
            print(f"[GAUSS-SEM-CONSENSUS] wrote {output_csv}")
        except Exception as e:
            print(f"[GAUSS-SEM-CONSENSUS] failed to write CSV: {e}")
    return rows


# ------------------------- Main Training -------------------------

def training(dataset, opt, pipe, saving_iterations=None,
             checkpoint_iterations=None, checkpoint=None, debug_from=-1,
             ply_dir=None, warmup_iters_arg=30000,
             eval_iterations=None,
             precomputed_instance_dir=None,
             skip_semantic=False,
             inst_final_sep_merge=True,
             inst_final_sep_merge_max_sep_ratio=0.30,
             inst_final_sep_merge_max_diff_cc_ratio=0.25,
             inst_final_sep_merge_containment=0.80,
             inst_min_gaussians=0,
             inst_num_iters=7,
             inst_local_view_uniform=False,
             local_voting_epochs=0,
             local_gate_min_weight=False,
             local_gate_min_weight_val=1.0,
             inst_local_size_norm=False,
             inst_local_size_norm_alpha=0.5,
             inst_global_size_norm_alpha=0.5,
             local_voting_order='sequential',
             use_fg_mask=True,
             depth_of_contrib_ids=7,
             inst_match_mode="median",
             max_inst_ids=500,
             prune_probe=False,
             straddle_analysis=False,
             sem_gaussian_inst_consensus=False,
             sem_gaussian_inst_consensus_mode="count",
             sem_gaussian_inst_consensus_top_frac=0.0,
             sem_gaussian_inst_consensus_min_gaussians=1,
             warp_conf_k=5,
             warp_conf_thr=0.0,
             sem_contrast_purity_thr=0.70,
             sem_contrast_margin_thr=0.15,
             sem_contrast_neg_lambda=0.50,
             inst_mlp_fill=True,
             inst_mlp_fill_conf=0.0,
             inst_mlp_hidden=128,
             inst_mlp_layers=4,
             inst_mlp_dropout=0.10,
             inst_mlp_steps=1500,
             inst_mlp_batch_size=8192,
             inst_mlp_max_train_points=1300000,
             inst_mlp_posenc_freqs=4,
             inst_mlp_refine=True,
             inst_mlp_teacher_min_votes=1.0,
             inst_mlp_teacher_margin=0.30,
             inst_mlp_teacher_entropy=0.60,
             inst_mlp_protect_min_votes=1.0,
             inst_mlp_protect_margin=0.50,
             inst_mlp_protect_entropy=0.40,
             inst_mlp_overwrite_conf=0.70,
             sem_mlp_fill=False,
             sem_mlp_fill_conf=0.55,
             sem_mlp_train_min_conf=0.0,
             sem_mlp_train_min_votes=1.0,
             sem_mlp_hidden=128,
             sem_mlp_layers=4,
             sem_mlp_dropout=0.10,
             sem_mlp_steps=1500,
             sem_mlp_batch_size=8192,
             sem_mlp_max_train_points=200000,
             sem_mlp_posenc_freqs=4,
             sem_mlp_overwrite=False,
             no_opacity_gate=False,
             inst_mlp_xyz_only=False,
             inst_mlp_pe_type="fourier",
             inst_mlp_hash_levels=16,
             inst_mlp_hash_features=2,
             inst_mlp_hash_log2_size=15,
             inst_mlp_hash_base_res=16,
             inst_mlp_hash_finest_res=512,
             inst_mlp_use_residual=False,
             inst_mlp_feat_scale=False,
             inst_mlp_feat_opacity=False,
             inst_mlp_feat_normal=False,
             # completion backend
             completion_backend="mlp",
             completion_knn_k=10,
             completion_knn_weighting="rbf",
             completion_knn_bandwidth_mult=1.0,
             completion_graph_k=16,
             completion_graph_alpha=0.9,
             completion_graph_bandwidth_mult=1.0,
             completion_graph_max_iters=100,
             completion_graph_tol=1e-4,
             inst_mlp_dump_state=False):
    # [Merged] Minimal CLI defaults are normalized here so training() can still
    # be called programmatically with omitted optional lists.
    if saving_iterations is None:
        saving_iterations = []
    if checkpoint_iterations is None:
        checkpoint_iterations = []
    if eval_iterations is None:
        eval_iterations = []
    first_iter = 0
    prepare_output_and_logger(dataset)

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)

    # Determine num_semantic_classes from segmentation_data.pkl if available,
    # otherwise fall back to gaussians.num_semantics (256).
    # Reference: Contrastive-Lift (dataset/panopli.py, dataset/many_object_scenes.py)
    # stores num_semantic_classes in segmentation_data.pkl during preprocessing,
    # then loads it at training time to configure the model.
    # Load segmentation_data.pkl and build structured seg info, following
    # the same convention as Contrastive-Lift:
    #   PanopLi:  pkl → create_segmentation_data_panopli()  (panopli.py:327)
    #   MOS:      hardcoded fg=[1], bg=[0]                   (many_object_scenes.py:135)
    #   Base:     pkl → create_segmentation_data_base()      (base.py:20)
    seg_pkl_path = os.path.join(dataset.source_path, "segmentation_data.pkl")
    seg_data_pkl = None
    if os.path.exists(seg_pkl_path):
        with open(seg_pkl_path, "rb") as f:
            seg_data_pkl = pickle.load(f)
        print(f"[SEMANTIC] Loaded segmentation_data.pkl from {seg_pkl_path}")
    else:
        print(f"[SEMANTIC] segmentation_data.pkl not found, using defaults")

    seg_data = create_segmentation_data(seg_data_pkl, source_path=dataset.source_path)
    num_semantic_classes = seg_data['num_semantic_classes']
    scene_class_names = seg_data['class_names']
    is_mos = seg_data.get('is_mos', False)
    fg_classes = seg_data['fg_classes']   # thing classes that have discrete instances
    print(f"[SEMANTIC] num_semantic_classes={num_semantic_classes}, "
          f"fg_classes={fg_classes}, bg_classes={seg_data['bg_classes']}, "
          f"is_mos={is_mos}")
    print(f"[SEMANTIC] class_names={scene_class_names}")
    # ply_dir이 지정되면 해당 ply를 로드하고 warmup 스킵
    if ply_dir is not None and os.path.exists(ply_dir):
        print(f"[PLY] Loading pre-trained gaussians from {ply_dir}")
        gaussians.load_ply(ply_dir)
        # load_ply 후 버퍼 크기를 gaussian 수에 맞게 리셋
        num_pts = gaussians.get_xyz.shape[0]
        gaussians.max_radii2D = torch.zeros(num_pts, device="cuda")
        gaussians.xyz_gradient_accum = torch.zeros((num_pts, 1), device="cuda")
        gaussians.denom = torch.zeros((num_pts, 1), device="cuda")
        first_iter = warmup_iters_arg
        print(f"[PLY] Skipping warmup, starting from iteration {first_iter} (num_gaussians={num_pts})")

    if pipe.skip_warmup:
        first_iter += 30000
        gaussians.load_ply(f"{pipe.ply_path}/point_cloud.ply")

    gaussians.training_setup(opt)

    # confidence_scores_dict removed — using random instance selection instead

    if checkpoint:
        model_params, first_iter = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    # [PRECOMPUTED INSTANCE MAPS] Load external instance ID maps onto cameras.
    # Each PNG is a grayscale (mode L) image with integer IDs in 0–255.
    # The maps override whatever was loaded from --instance_path at data-load time.
    # Semantic assignment is expected to be skipped (--skip_semantic) when using this.
    if precomputed_instance_dir is not None:
        from PIL import Image as _PIL_precomp
        all_cams_pi = scene.getTrainCameras() + scene.getTestCameras()
        n_pi_loaded = 0
        for _pcam in all_cams_pi:
            _mask_path = os.path.join(precomputed_instance_dir, _pcam.image_name + ".png")
            if os.path.exists(_mask_path):
                _arr = np.array(_PIL_precomp.open(_mask_path).convert("L")).astype(np.int64)
                # Squeeze shape (1, H, W) → (H, W) if present; PIL gives (H, W) directly.
                _t = torch.from_numpy(_arr).long()  # (H, W)
                _pcam.__dict__['instances'] = _t
                _pcam.__dict__['objects'] = _t       # fallback alias used by some call sites
                n_pi_loaded += 1
        print(
            f"[PRECOMPUTED INST] Loaded {n_pi_loaded}/{len(all_cams_pi)} instance maps "
            f"from {precomputed_instance_dir}"
        )
        if n_pi_loaded == 0:
            print("[PRECOMPUTED INST] WARNING: no matching files found. "
                  "Check that image names match PNG stems (e.g. frame_00001 → frame_00001.png).")

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1

    # Instance assignment state
    inst_start_multi_view = False
    inst_weight       = None   # (N_gaussians, num_instances) float32 — accumulated alpha weights
    inst_iter_count   = 0      # current voting iteration
    INST_NUM_ITERS    = inst_num_iters  # total voting iterations (local + global)
    INST_NUM_VOTE_SLOTS = depth_of_contrib_ids

    # [C1 ablation] 2D-3D matching source for vote lifting:
    #   "median"  -> top-K Gaussians at the median-depth surface (default)
    #   "contrib" -> top-K Gaussians by alpha contribution (obj_ids)
    if str(inst_match_mode) == "contrib":
        _MID_KEY, _MWT_KEY = "gaussian_ids", "gaussian_weights"
    else:
        _MID_KEY, _MWT_KEY = "median_gaussian_ids", "median_gaussian_weights"
    print(f"[C1 MATCH] vote lifting uses '{inst_match_mode}' → keys ({_MID_KEY}, {_MWT_KEY})")

    # Final instance-vote statistics saved for the refine MLP.
    mlp_vote_total = None
    mlp_vote_margin = None
    mlp_vote_entropy = None
    mlp_noisy_id_mask = None
    mlp_inst_weight_raw = None   # raw vote buffer for forced_evidence completion backend

    # =====================================================================
    # Semantic assignment state
    # =====================================================================
    sem_start_multi_view = False          # True once voting begins
    SEM_NUM_ITERS           = 1
    SEM_EROSION_PX          = 3           # GT boundary erosion applied once at start
    SEM_NUM_VOTE_SLOTS      = depth_of_contrib_ids
    sem_iter_count          = 0           # current voting iter (0 .. SEM_NUM_ITERS-1)
    sem_weight_by_class     = None        # initialized in semantic voting init block

    # =====================================================================
    # Warmup / PLY loading
    # =====================================================================
    warmup_iters      = warmup_iters_arg
    warmup_ply_saved  = (ply_dir is not None and os.path.exists(str(ply_dir)))

    # =====================================================================
    # Hyperparameters from opt
    # =====================================================================
    # Misc
    use_geo = getattr(opt, "geo_contrastive", False)

    # =====================================================================
    # Output directories
    # =====================================================================
    os.makedirs(os.path.join(scene.model_path, "save_img"), exist_ok=True)

    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn is None:
            network_gui.try_connect()

        while network_gui.conn is not None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifier = network_gui.receive()
                if custom_cam is not None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifier)["render"]
                    net_image_bytes = memoryview(
                        (torch.clamp(net_image, 0, 1.0) * 255)
                        .byte()
                        .permute(1, 2, 0)
                        .contiguous()
                        .cpu()
                        .numpy()
                    )
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception:
                network_gui.conn = None

        iter_start.record()
        gaussians.update_learning_rate(iteration)

        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        root_viewpoint_stack = scene.getTrainCameras()
        if not viewpoint_stack:
            opacities = gaussians.get_opacity.squeeze()
            _ = torch.quantile(opacities, 0.6)

            viewpoint_stack = root_viewpoint_stack.copy()

            # Save PLY at warmup completion (once)
            if iteration >= warmup_iters and not warmup_ply_saved:
                pc_dir = os.path.join(scene.model_path, "point_cloud")
                os.makedirs(pc_dir, exist_ok=True)
                ply_save_path = os.path.join(pc_dir, f"iteration_{iteration}.ply")
                gaussians.save_ply(ply_save_path)
                print(f"[PLY] Saved warmup gaussians to {ply_save_path}")
                warmup_ply_saved = True

            # [SKIP SEMANTIC] When --skip_semantic is active, immediately advance past
            # the semantic voting stage right after warmup so that instance voting can
            # start without any semantic assignment. Semantic _semantic_dc stays at 0.
            if skip_semantic and not sem_start_multi_view and iteration >= warmup_iters:
                sem_start_multi_view = True
                sem_iter_count = SEM_NUM_ITERS
                print(f"[SKIP SEMANTIC] Bypassed semantic assignment at iter {iteration}. "
                      f"Instance voting will start next epoch boundary.")

            # Semantic assignment epoch boundary — merged per-view voting,
            # followed by a post-voting recovery phase (prune + densify).
            # The actual relabel+vote work happens in the per-view block below
            # (after loss computation). Here we only handle state transitions.
            if iteration >= opt.semantic_start_iter and opt.semantic_start_iter >= 0 and not skip_semantic:
                if not sem_start_multi_view:
                    N_g = gaussians.get_xyz.shape[0]
                    sem_weight_by_class = torch.zeros(
                        N_g, num_semantic_classes, dtype=torch.float32, device="cuda"
                    )
                    # Raw positive evidence used for diagnostics, minimum-evidence
                    # filtering, and boundary-straddling ratio.
                    sem_conf_by_class = torch.zeros(
                        N_g, num_semantic_classes, dtype=torch.float32, device="cuda"
                    )
                    # Contrastive semantic score used for assignment when no warp
                    # confidence exists for a Gaussian. Can contain negative values.
                    sem_score_by_class = torch.zeros(
                        N_g, num_semantic_classes, dtype=torch.float32, device="cuda"
                    )
                    # Positive support for confidence-weighted contrastive score.
                    # We cannot use sem_conf_by_class.sum() because contrastive
                    # penalties can make the summed score small or negative.
                    sem_conf_support = torch.zeros(
                        N_g, dtype=torch.float32, device="cuda"
                    )

                    sem_iter_count = 0
                    sem_start_multi_view = True

                    # Apply erosion to all cameras ONCE at the start.
                    # This eroded version is stored in vcam.semantics and used
                    # for both voting and sem_loss — no repeated erosion.
                    all_cams_for_erosion = scene.getTrainCameras()
                    for vcam in all_cams_for_erosion:
                        raw = getattr(vcam, "original_semantics", None)
                        if raw is not None:
                            gt = raw.cuda().long()
                            if is_mos:
                                gt = remap_mos_labels(gt)
                            eroded = erode_mask_boundaries(
                                gt, erosion_pixels=SEM_EROSION_PX, remove=True
                            ).long()
                            vcam.__dict__['semantics'] = eroded.cpu()
                    print(f"[SEMANTIC] Applied {SEM_EROSION_PX}px erosion to all cameras (once)")

                    print(f"[SEMANTIC] Initialized merged voting at iter {iteration} "
                          f"(N_g={N_g}, num_cls={num_semantic_classes})")
                    print(f"[SEMANTIC] Starting iter {sem_iter_count} (vote-only bootstrap)")
            # Instance assignment epoch boundary.
            # Starts automatically once semantic voting is complete.
            if sem_start_multi_view and sem_iter_count >= SEM_NUM_ITERS:
                if not inst_start_multi_view:
                    print(f"[INSTANCE] Starting instance assignment at iter {iteration}")
                    N_g = gaussians.get_xyz.shape[0]
                    # Size inst_weight based on warmup Gaussian max instance ID
                    # (read BEFORE reset so the warmup slot count is preserved).
                    _max_id_warmup = int(gaussians._instance_dc[:N_g, 0].max().item()) + 1
                    num_inst_ids = max(_max_id_warmup, 2)
                    gaussians.reset_instance_ids()   # all IDs = 0 (STEP 0)

                    # Apply instance-mask erosion to all cameras ONCE at the start.
                    # Also remap instance IDs to be globally unique across views
                    # so that the same local ID in different views doesn't cause
                    # cross-view confusion during voting.
                    all_cams_for_inst_erosion = scene.getTrainCameras()
                    global_next_id = 1
                    for vcam in all_cams_for_inst_erosion:
                        gt_inst_raw = get_camera_instance_maps(vcam)
                        # [Decision D5 / File B] No instance-mask erosion; only
                        # global ID remapping is applied before instance voting.
                        eroded_inst = erode_mask_boundaries(
                            gt_inst_raw.cuda().long(), erosion_pixels=0, remove=True
                        ).long()
                        # Remap local IDs to global unique IDs
                        local_ids = eroded_inst.unique()
                        local_ids = local_ids[local_ids > 0]
                        remapped = torch.zeros_like(eroded_inst)
                        for lid in local_ids.tolist():
                            remapped[eroded_inst == lid] = global_next_id
                            global_next_id += 1
                        vcam.__dict__['instances'] = remapped.cpu()
                    inst_weight = torch.zeros(N_g, num_inst_ids, dtype=torch.float32, device="cuda")
                    print(f"[INSTANCE] Applied no erosion + global ID remapping to all cameras "
                          f"(total unique IDs: {global_next_id - 1})")
                    print(f"[INSTANCE] Initialized weighted voting buffers "
                          f"(N_g={N_g}, num_inst_ids={num_inst_ids}, warmup_max={_max_id_warmup - 1})")
                    # Save ply at instance start
                    pc_dir = os.path.join(scene.model_path, "point_cloud")
                    os.makedirs(pc_dir, exist_ok=True)
                    ply_save_path = os.path.join(pc_dir, f"iteration_{iteration}.ply")
                    gaussians.save_ply(ply_save_path)
                    print(f"[PLY] Saved gaussians to {ply_save_path}")
                inst_start_multi_view = True

        viewpoint_cam = viewpoint_stack.pop(np.random.randint(0, len(viewpoint_stack)))

        if (iteration - 1) == debug_from:
            pipe.debug = True

        # Enable coord/depth rendering only when normal loss is active.
        # Recovery phase uses RGB-only — geometry is already stable, and we
        # don't want normal loss to glue "invading" Gaussians into place.
        use_normal = (
            iteration >= opt.normal_start_iter
            and opt.lambda_normal > 0
        )

        # Multi-view geometry loss (RaDe-GS): shares the normal_start_iter gate.
        use_mvgeo = (
            iteration >= opt.normal_start_iter
            and getattr(opt, 'lambda_multi_view_geo', 0.0) > 0
            and len(getattr(viewpoint_cam, 'nearest_id', []) or []) > 0
        )
        # Multi-view NCC loss (RaDe-GS): needs normal rendered → share use_normal's
        # requirements AND lambda_multi_view_ncc.
        use_mvncc = (
            iteration >= opt.normal_start_iter
            and getattr(opt, 'lambda_multi_view_ncc', 0.0) > 0
            and len(getattr(viewpoint_cam, 'nearest_id', []) or []) > 0
        )

        # During voting, no backward() is called — any autograd graph created
        # (render, gaussians.get_opacity, etc.) would never be freed and
        # accumulates GPU memory across iterations.  Wrap the entire forward
        # path in no_grad to prevent this.
        sem_voting_active = sem_start_multi_view and sem_iter_count < SEM_NUM_ITERS
        if sem_voting_active:
            _no_grad_ctx = torch.no_grad()
            _no_grad_ctx.__enter__()

        pkg = render(viewpoint_cam, gaussians, pipe, background,
                     require_coord=(use_normal or use_mvncc or sem_voting_active),
                     require_depth=(use_normal or use_mvgeo or use_mvncc),
                     num_obj_slots=dataset.num_obj_slots,
                     num_median_slots=dataset.num_median_slots)
        image = pkg["render"]
        slot_gaussian_idx = pkg["gaussian_ids"]          # (N_slots, H, W) int — Gaussian indices per slot
        slot_weights = pkg["gaussian_weights"]          # (N_slots, H, W) float — corresponding weights
        visibility_filter = pkg["visibility_filter"]   # (N,)
        viewspace_point_tensor = pkg["viewspace_points"]
        radii = pkg["radii"]
        contrib_map = pkg["contrib_map"]
        contrib_ids = pkg["contrib_ids"]

        gt_image = viewpoint_cam.original_image.cuda()
        view_id = get_image_id_from_name(viewpoint_cam.image_name)
        #view_confidences = confidence_scores_dict[str(view_id)]

        loss_rgb, _ = compute_rgb_loss(image, gt_image, opt.lambda_dssim)
        loss = loss_rgb
        skip_backward = False

        # [File B] Normal consistency loss.
        if use_normal:
            normal_loss = compute_normal_consistency_loss(
                viewpoint_cam, pkg, use_coord=True
            )
            loss = loss + opt.lambda_normal * normal_loss

        # Multi-view geometry + NCC (RaDe-GS): share sample_depth + d_mask.
        if use_mvgeo or use_mvncc:
            nearest_ids = viewpoint_cam.nearest_id[:5]
            nearest_idx = nearest_ids[np.random.randint(0, len(nearest_ids))]
            nearest_cam = scene.getTrainCameras()[nearest_idx]
            geo_loss, mv_d_mask, mv_weights, mv_pixels = compute_multi_view_geo_loss(
                viewpoint_cam, nearest_cam, pkg, gaussians, pipe,
                pixel_noise_th=getattr(opt, 'multi_view_pixel_noise_th', 1.0),
                kernel_size=0.3,
            )
            if use_mvgeo:
                loss = loss + opt.lambda_multi_view_geo * geo_loss
            if use_mvncc:
                # [Compatibility] File A expected a scalar; File B expected a tuple.
                # Accept either without changing the selected NCC algorithm.
                ncc_out = compute_multi_view_ncc_loss(
                    viewpoint_cam, nearest_cam, pkg,
                    mv_d_mask, mv_weights, mv_pixels,
                )
                ncc_loss = ncc_out[0] if isinstance(ncc_out, (tuple, list)) else ncc_out
                loss = loss + opt.lambda_multi_view_ncc * ncc_loss

        # During semantic voting (iter 0~2), freeze Gaussian params by zeroing
        # the loss. Voting only needs the forward render (for slot ids) — we
        # don't want RGB/normal gradients to move Gaussians while votes are
        # being accumulated (no densification to compensate for drift).
        sem_voting_active = sem_start_multi_view and sem_iter_count < SEM_NUM_ITERS
        if sem_voting_active:
            skip_backward = True  # voting 중: backward 자체를 skip하여 GPU 메모리 절약

        # ===================== SEMANTIC ASSIGNMENT (merged voting) =====================
        # Placed BEFORE the semantic loss block so that the relabel step can
        # update viewpoint_cam.semantics in-place, and the semantic loss that
        # follows will then use the *current-iter* new_gt as its target.
        #
        # For each view:
        #   iter 0:  vote only, using eroded original GT (bootstrap).
        #   iter 1+: compute s_pred from pkg -> relabel GT via majority-CC ->
        #            update vcam.semantics + save viz -> vote with relabeled GT.
        # At each epoch end: argmax -> gaussians._semantic_dc, sem_iter_count++.
        # When sem_iter_count reaches SEM_NUM_ITERS, semantic assignment is done.
        # [SKIP SEMANTIC] This block is bypassed when skip_semantic=True because
        # sem_iter_count is pre-advanced to SEM_NUM_ITERS at the warmup boundary.
        if sem_start_multi_view and sem_iter_count < SEM_NUM_ITERS and not skip_semantic:
            # Erosion was applied once at sem_start_multi_view init.
            # Use the pre-eroded vcam.semantics directly.
            gt_sem_eroded = getattr(viewpoint_cam, "semantics", None)
            if gt_sem_eroded is not None:
                gt_sem_eroded = gt_sem_eroded.cuda().long()
                # original_gt_sem: un-eroded, for relabel_gt_by_majority_cc
                raw_sem = getattr(viewpoint_cam, "original_semantics", None)
                gt_sem = raw_sem.cuda().long()
                if is_mos:
                    gt_sem = remap_mos_labels(gt_sem)
                original_gt_sem = gt_sem.clone()

                if sem_iter_count == 0:
                    # Bootstrap: no prior assign yet, vote with eroded GT.
                    vote_gt = gt_sem_eroded
                else:
                    # Relabel-then-vote: use previous iter's _semantic_dc.
                    s_pred = get_semantic_pred(
                        gaussians,
                        slot_gaussian_idx.detach(),
                        slot_weights.detach(),
                    ).detach()

                    new_g_sem = relabel_gt_by_majority_cc(
                        s_pred, gt_sem_eroded, original_gt_sem
                    )
                    new_sem_data = new_g_sem.squeeze(0).detach()

                    # Overwrite viewpoint_cam.semantics — always keep on CPU
                    # to prevent GPU memory from accumulating across views.
                    viewpoint_cam.__dict__['semantics'] = new_sem_data.cpu()

                    # Vote with the relabeled GT (required for voting logic).
                    vote_gt = new_sem_data.long()

                    del s_pred, new_g_sem

                # --- Vote (common to iter 0 and iter 1+) ---
                # Use the top NUM_VOTE_SLOTS surface-median Gaussians per pixel
                # (front-facing surface + a few behind) so that a single pixel
                # contributes votes to several Gaussians, giving denser coverage
                # than voting for just the front-most one.
                # Only Gaussians with opacity above the quantile threshold
                # participate — nearly-invisible Gaussians are noise.
                K_avail = pkg[_MID_KEY].shape[0]
                k_use = min(SEM_NUM_VOTE_SLOTS, K_avail)
                cids_v = pkg[_MID_KEY][:k_use].detach()      # (k_use, H, W)
                wts_v  = pkg[_MWT_KEY][:k_use].detach()       # (k_use, H, W)
                flat_cids = cids_v.reshape(-1).long()                     # (k_use * H * W,)
                flat_wts  = wts_v.reshape(-1).float()                     # (k_use * H * W,)
                # Replicate GT so every slot at a pixel gets the same class label.
                gt_expanded = vote_gt.unsqueeze(0).expand(k_use, -1, -1)  # (k_use, H, W)
                flat_sem = gt_expanded.reshape(-1).long()

                # Opacity filter: only let sufficiently-visible Gaussians vote.
                if no_opacity_gate:
                    opacity_ok = True
                else:
                    opacities = gaussians.get_opacity.squeeze()               # (N,)
                    flat_opacity = opacities[flat_cids.clamp(min=0)]          # (k_use*H*W,)
                    opacity_ok = flat_opacity >= 0.005

                # Warp confidence: lazy compute once per camera per epoch
                if warp_conf_k > 0 and "warp_conf" not in viewpoint_cam.__dict__:
                    _train_cams = scene.getTrainCameras()
                    viewpoint_cam.__dict__["warp_conf"] = compute_warp_confidence_map(
                        viewpoint_cam, pkg, _train_cams, dataset.source_path,
                        is_mos=is_mos, k=warp_conf_k,
                    )

                _warp_conf = viewpoint_cam.__dict__.get("warp_conf")
                if _warp_conf is not None:
                    _wc = _warp_conf.cuda()
                    if warp_conf_thr > 0.0:
                        _wc = _wc * (_wc >= warp_conf_thr).float()
                    flat_conf = _wc.unsqueeze(0).expand(k_use, -1, -1).reshape(-1)
                else:
                    flat_conf = None

                N_g_cur = gaussians.get_xyz.shape[0]
                valid = (flat_cids >= 0) & (flat_cids < N_g_cur) & (flat_sem > 0) & opacity_ok
                g_ids = flat_cids[valid]
                s_ids = flat_sem[valid].clamp(0, num_semantic_classes - 1)
                w_ids = flat_wts[valid]
                c_ids = flat_conf[valid] if flat_conf is not None else None

                # --------------------------------------------------------------
                # Per-view contrastive semantic voting.
                #
                # For this single view, first aggregate evidence per Gaussian and
                # class:
                #     view_gc[g, c] = sum of rendered weights for Gaussian g on
                #                     pixels whose semantic label is c.
                #
                # Then compute top1/top2, purity, and margin for each Gaussian.
                # If the Gaussian is clean in this view, add positive score to
                # its dominant class and subtract score from the competing classes.
                # If the Gaussian is ambiguous, skip all semantic votes from it
                # in this view.
                #
                # sem_weight_by_class remains non-negative raw evidence for
                # diagnostics / boundary filtering. sem_score_by_class and
                # sem_conf_by_class are contrastive assignment scores and can
                # contain negative values.
                # --------------------------------------------------------------
                if g_ids.numel() > 0:
                    flat_idx = g_ids * num_semantic_classes + s_ids

                    # Raw per-view Gaussian-class evidence.
                    view_gc = torch.zeros(
                        N_g_cur, num_semantic_classes,
                        dtype=torch.float32, device=g_ids.device
                    )
                    view_gc.reshape(-1).scatter_add_(0, flat_idx, w_ids.float())

                    # Optional warp-confidence-weighted per-view evidence.
                    if c_ids is not None:
                        view_gc_conf = torch.zeros_like(view_gc)
                        view_gc_conf.reshape(-1).scatter_add_(
                            0, flat_idx, (w_ids * c_ids).float()
                        )
                    else:
                        view_gc_conf = None

                    total_g = view_gc.sum(dim=1)
                    if num_semantic_classes >= 2:
                        top2_vals, top2_ids = view_gc.topk(2, dim=1)
                        top1_vals = top2_vals[:, 0]
                        top2_vals_only = top2_vals[:, 1]
                        top1_cls = top2_ids[:, 0].long()
                    else:
                        top1_vals = view_gc[:, 0]
                        top2_vals_only = torch.zeros_like(top1_vals)
                        top1_cls = torch.zeros_like(total_g, dtype=torch.long)

                    purity = top1_vals / total_g.clamp(min=1e-6)
                    margin = (top1_vals - top2_vals_only) / total_g.clamp(min=1e-6)

                    keep_g = (
                        (total_g >= 1e-6)
                        & (top1_cls > 0)
                        & (purity >= sem_contrast_purity_thr)
                        & (margin >= sem_contrast_margin_thr)
                    )
                    kept_g = keep_g.nonzero(as_tuple=True)[0]

                    if kept_g.numel() > 0:
                        kept_gc = view_gc[kept_g]
                        kept_top1 = top1_cls[kept_g]
                        rows = torch.arange(kept_g.numel(), device=g_ids.device)

                        # Keep full non-negative evidence for diagnostics and
                        # boundary-straddling filtering. Low-purity Gaussians do
                        # not contribute anything from this view.
                        sem_weight_by_class[kept_g] += kept_gc

                        # Contrastive score: top1 receives positive evidence;
                        # all other touched classes receive negative evidence.
                        score_delta = -sem_contrast_neg_lambda * kept_gc
                        score_delta[rows, kept_top1] = kept_gc[rows, kept_top1]
                        sem_score_by_class[kept_g] += score_delta

                        if view_gc_conf is not None:
                            kept_gc_conf = view_gc_conf[kept_g]
                            conf_delta = -sem_contrast_neg_lambda * kept_gc_conf
                            conf_delta[rows, kept_top1] = kept_gc_conf[rows, kept_top1]
                            sem_conf_by_class[kept_g] += conf_delta
                            sem_conf_support[kept_g] += kept_gc_conf[rows, kept_top1].clamp(min=0.0)
                            del kept_gc_conf, conf_delta

                        del kept_gc, kept_top1, rows, score_delta

                    if iteration % 500 == 0:
                        n_seen = int((total_g > 0).sum().item())
                        n_keep = int(kept_g.numel())
                        n_skip = n_seen - n_keep
                        print(
                            f"[SEM iter={sem_iter_count}] view={view_id}: "
                            f"contrastive voting kept {n_keep}/{n_seen} Gaussians, "
                            f"skipped {n_skip} ambiguous "
                            f"(purity_thr={sem_contrast_purity_thr:.2f}, "
                            f"margin_thr={sem_contrast_margin_thr:.2f}, "
                            f"neg_lambda={sem_contrast_neg_lambda:.2f})"
                        )

                    del flat_idx, view_gc, total_g, top1_vals, top2_vals_only
                    del top1_cls, purity, margin, keep_g, kept_g
                    if view_gc_conf is not None:
                        del view_gc_conf
                    if c_ids is not None:
                        del c_ids

                # Free voting intermediates to prevent GPU memory accumulation
                del flat_cids, flat_wts, flat_sem, flat_opacity, opacity_ok
                del valid, g_ids, s_ids, w_ids, cids_v, wts_v, gt_expanded
                del gt_sem_eroded, gt_sem, original_gt_sem, vote_gt
                if flat_conf is not None:
                    del flat_conf
                try:
                    del flat_idx
                except NameError:
                    pass

        # Epoch boundary: argmax assign and advance iter counter.
        if not viewpoint_stack and sem_start_multi_view and sem_weight_by_class is not None and sem_iter_count < SEM_NUM_ITERS:
            N_g_cur = sem_weight_by_class.shape[0]

            # --- Argmax assignment ---
            # Primary: confidence-weighted contrastive score.
            # Fallback: plain contrastive score for Gaussians with no warp
            # confidence support. sem_conf_by_class / sem_score_by_class can
            # contain negative values, so has_conf is based on a separate
            # positive-support vector, not on summed score.
            has_conf = sem_conf_support > 0
            assign_scores = sem_score_by_class.clone()
            assign_scores[has_conf] = sem_conf_by_class[has_conf]
            assigned = assign_scores.argmax(dim=1)
            n_conf_used  = int(has_conf.sum().item())
            n_fallback   = int((~has_conf).sum().item())

            # Minimum-evidence filter (uses weight buffer for threshold).
            max_v, _ = sem_weight_by_class.max(dim=1)
            total_v = sem_weight_by_class.sum(dim=1)
            n_nonzero = (sem_weight_by_class > 0).sum(dim=1)
            if opt.sem_strict_assign:
                keep = max_v > 0
            else:
                keep = total_v > 0
            assigned[~keep] = 0
            assigned[total_v == 0] = 0

            # Tied-vote stats (diagnostic, based on weight buffer).
            n_tied_for_max = (sem_weight_by_class == max_v.unsqueeze(1)).sum(dim=1)  # (N,)

            n_case1 = int(((max_v > 0) & (n_tied_for_max == 1)).sum().item())
            n_case2 = int(((max_v > 0) & (n_tied_for_max >= 2)).sum().item())
            n_case3 = int((total_v == 0).sum().item())

            # --- Boundary straddling filter ---
            if sem_iter_count == 0:
                INCORRECT_RATIO_THR = getattr(opt, 'sem_incorrect_ratio_thr_iter0', 1.0)
            elif sem_iter_count == 1:
                INCORRECT_RATIO_THR = getattr(opt, 'sem_incorrect_ratio_thr_iter1', 1.0)
            elif sem_iter_count == 2:
                INCORRECT_RATIO_THR = getattr(opt, 'sem_incorrect_ratio_thr_iter2', 1.0)
            elif sem_iter_count == 3:
                INCORRECT_RATIO_THR = getattr(opt, 'sem_incorrect_ratio_thr_iter3', 1.0)
            total_w = sem_weight_by_class.sum(dim=1)            # (N,)
            correct_w = sem_weight_by_class.gather(
                1, assigned.clamp(min=0).unsqueeze(1)
            ).squeeze(1)                                        # (N,)
            incorrect_ratio = (total_w - correct_w) / total_w.clamp(min=1e-6)
            straddling = (incorrect_ratio > INCORRECT_RATIO_THR) & (assigned > 0)
            n_straddling = int(straddling.sum().item())
            assigned[straddling] = 0
            if n_straddling > 0:
                print(f"[SEM iter={sem_iter_count}] "
                      f"Boundary filter: {n_straddling} Gaussians unassigned "
                      f"(incorrect_ratio > {INCORRECT_RATIO_THR:.0%})")

            gaussians._semantic_dc = assigned.reshape(-1, 1).to(torch.int16)
            n_assigned = int((assigned > 0).sum().item())
            print(f"[SEM iter={sem_iter_count}] "
                  f"Case1={n_case1}, Case2={n_case2}, unvoted={n_case3}, "
                  f"assigned={n_assigned}/{N_g_cur} "
                  f"(strict={opt.sem_strict_assign}) "
                  f"conf_used={n_conf_used} fallback={n_fallback}")

            sem_iter_count += 1
            if sem_iter_count < SEM_NUM_ITERS:
                sem_weight_by_class.zero_()
                sem_conf_by_class.zero_()
                sem_score_by_class.zero_()
                sem_conf_support.zero_()
                for _cam in scene.getTrainCameras():
                    _cam.__dict__.pop("warp_conf", None)
                print(f"[SEMANTIC] Starting iter {sem_iter_count} (relabel+vote)")
            else:
                print(f"[SEMANTIC] All {SEM_NUM_ITERS} semantic iterations complete.")
                if sem_mlp_fill and not skip_semantic:
                    sem_mlp_out_dir = os.path.join(scene.model_path, "semantic_mlp_fill")
                    apply_semantic_feature_mlp_fill(
                        gaussians=gaussians,
                        num_semantic_classes=num_semantic_classes,
                        sem_votes=sem_weight_by_class,
                        sem_weight_by_class=sem_weight_by_class,
                        output_dir=sem_mlp_out_dir,
                        fill_conf=sem_mlp_fill_conf,
                        train_min_conf=sem_mlp_train_min_conf,
                        train_min_votes=sem_mlp_train_min_votes,
                        hidden_dim=sem_mlp_hidden,
                        num_layers=sem_mlp_layers,
                        dropout=sem_mlp_dropout,
                        steps=sem_mlp_steps,
                        batch_size=sem_mlp_batch_size,
                        lr=1e-3,
                        weight_decay=1e-4,
                        max_train_points=sem_mlp_max_train_points,
                        posenc_freqs=sem_mlp_posenc_freqs,
                        overwrite=sem_mlp_overwrite,
                    )


        # Close the no_grad context opened for voting BEFORE the sem_loss
        # block: on the transitional iteration where sem_iter_count just
        # reached SEM_NUM_ITERS, sem_loss needs gradients to flow.
        if sem_voting_active:
            _no_grad_ctx.__exit__(None, None, None)
            _no_grad_ctx = None  # mark as closed

        # [Decision D3 / File A] Semantic loss is kept as written in File A:
        # use renderer-provided slot_weights with compute_aggregated_semantic_loss.
        # The discrete semantic labels remain fixed; gradients flow only through
        # the rendered slot weights provided by the renderer path.
        lambda_sem = getattr(opt, 'lambda_sem', 0.0)

        # Relabeling is done only during iter0/iter1 voting above.
        # After voting completes, vcam.semantics is fixed and used as-is
        # for sem_loss supervision — no live relabeling.
        sem_loss_active = (
            lambda_sem > 0
            and sem_start_multi_view
            and sem_iter_count >= SEM_NUM_ITERS
            and getattr(viewpoint_cam, "semantics", None) is not None
            and not skip_semantic  # [SKIP SEMANTIC] no semantic labels assigned
        )

        if sem_loss_active:
            gt_sem_loss = viewpoint_cam.semantics
            if not isinstance(gt_sem_loss, torch.Tensor):
                gt_sem_loss = torch.as_tensor(gt_sem_loss)
            gt_sem_loss = gt_sem_loss.to(device="cuda", dtype=torch.long)

            loss_sem = compute_aggregated_semantic_loss(
                slot_weights,
                slot_gaussian_idx,
                gaussians._semantic_dc,
                gt_sem_loss,
            )
            # Recovery phase에서는 sem loss skip (RGB+normal만 사용)
            sem_scale = lambda_sem
            # After densification ends: decay sem loss to a soft anchor
            # (just a "don't drift that way" hint, not active optimization).
            if (opt.densify_sem_until_iter > 0
                    and iteration >= opt.densify_sem_until_iter):
                sem_scale *= 0.01  # 1/10
            loss = loss + sem_scale * loss_sem


        sem_busy = sem_start_multi_view and sem_iter_count < SEM_NUM_ITERS

        # Debug mask saving (semantic prediction — per iteration)
        if sem_start_multi_view and not sem_voting_active and iteration % 500 == 0:
            sem_save_dir = os.path.join(scene.model_path, "semantic_map")
            os.makedirs(sem_save_dir, exist_ok=True)
            sem_pred = get_semantic_pred(gaussians, slot_gaussian_idx, slot_weights)
            gt_sem_dbg, original_gt_sem_dbg = get_camera_semantic_maps(viewpoint_cam)
            if gt_sem_dbg is not None:
                gt_sem_dbg = gt_sem_dbg.cuda()
                original_gt_sem_dbg = original_gt_sem_dbg.cuda()

                sem_pred_rgb = visualize_obj(sem_pred.cpu().numpy().astype(np.int64))
                gt_sem_rgb = visualize_obj(gt_sem_dbg.cpu().numpy().astype(np.int64))
                torchvision.utils.save_image(
                    torch.from_numpy(sem_pred_rgb).permute(2, 0, 1).float() / 255.0,
                    os.path.join(sem_save_dir, f"sem_pred_{iteration:05d}_v{view_id:04d}.png")
                )
                torchvision.utils.save_image(
                    torch.from_numpy(gt_sem_rgb).permute(2, 0, 1).float() / 255.0,
                    os.path.join(sem_save_dir, f"sem_gt_{iteration:05d}_v{view_id:04d}.png")
                )

        # ===================== INSTANCE ASSIGNMENT =====================
        if inst_start_multi_view:
            gt_obj = get_camera_instance_maps(viewpoint_cam)
            gt_obj = gt_obj.cuda()

            # ------------------------------------------------------------------
            # 1) Current prediction -> relabel GT for cross-view consistency
            # ------------------------------------------------------------------
            pred_inst = get_instance_pred(gaussians, slot_gaussian_idx, slot_weights)
            original_gt_obj = gt_obj.clone()  # save before relabeling

            # [Decision D6 / File B] No committed-map path: relabel each view
            # independently, then store the refined pseudo-GT back on the camera.
            # if skip_semantic:
            #     gt_obj = relabel_gt_instance_by_pred_local(gt_obj, pred_inst)
            # else:
            gt_obj = relabel_gt_instance_by_pred(gt_obj, pred_inst)
            viewpoint_cam.__dict__['instances'] = gt_obj.cpu()

            # Save 4-panel visualization every 100 steps (after relabeling)
            if iteration % 100 == 0:
                from PIL import Image as PILImage, ImageDraw, ImageFont
                inst_save_dir = os.path.join(scene.model_path, "instance_map")
                os.makedirs(inst_save_dir, exist_ok=True)

                real_gt_np = load_real_gt_instance(dataset.source_path, viewpoint_cam.image_name, pred_inst.shape, is_mos)

                panel1 = visualize_obj(pred_inst.cpu().numpy().astype(np.int64))
                panel2 = visualize_obj(original_gt_obj.cpu().numpy().astype(np.int64))
                panel3 = visualize_obj(gt_obj.cpu().numpy().astype(np.int64))
                panel4 = visualize_obj(real_gt_np)

                try:
                    _font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
                except Exception:
                    _font = ImageFont.load_default()

                def _add_title(panel_np, title):
                    H, W, _ = panel_np.shape
                    title_h = 28
                    img = PILImage.new('RGB', (W, H + title_h), (30, 30, 30))
                    img.paste(PILImage.fromarray(panel_np), (0, title_h))
                    ImageDraw.Draw(img).text((4, 4), title, fill=(255, 220, 50), font=_font)
                    return np.array(img, dtype=np.uint8)

                panels = [
                    _add_title(panel1, f"[voting#{inst_iter_count}] pred_inst"),
                    _add_title(panel2, f"[voting#{inst_iter_count}] pseudo-GT (detic)"),
                    _add_title(panel3, f"[voting#{inst_iter_count}] relabeled-GT"),
                    _add_title(panel4, f"[voting#{inst_iter_count}] real-GT (MOS)"),
                ]
                concat = np.concatenate(panels, axis=1)
                torchvision.utils.save_image(
                    torch.from_numpy(concat).permute(2, 0, 1).float() / 255.0,
                    os.path.join(inst_save_dir, f"inst_{iteration:05d}_v{view_id:04d}.png")
                )

            # ------------------------------------------------------------------
            # 2) Accumulate Gaussian-level instance votes / weights
            # ------------------------------------------------------------------
            if inst_iter_count >= local_voting_epochs:
                median_ids = pkg[_MID_KEY]
                median_wts = pkg[_MWT_KEY]

                k_use = min(INST_NUM_VOTE_SLOTS, median_ids.shape[0])
                cids_v = median_ids[:k_use].detach().reshape(-1).long()
                wts_v = median_wts[:k_use].detach().reshape(-1).float()
                inst_gt_flat = gt_obj.unsqueeze(0).expand(k_use, -1, -1).reshape(-1).long()

                N_g_cur = gaussians.get_xyz.shape[0]
                if no_opacity_gate:
                    opacity_ok = True
                else:
                    opacities = gaussians.get_opacity.squeeze()
                    opacity_ok = opacities[cids_v.clamp(min=0)] >= 0.005

                label_ok = (inst_gt_flat >= 0) & (inst_gt_flat < num_inst_ids)
                valid = (
                    (cids_v >= 0) &
                    (cids_v < N_g_cur) &
                    (inst_gt_flat >= 0) &   # [experiment] global voting에 background(0)도 투표/할당 참여
                    opacity_ok &
                    label_ok
                )

                if valid.any():
                    g_ids = cids_v[valid]
                    i_ids = inst_gt_flat[valid].long()
                    # [Decision D8 / File A] Always use rendering weights for global votes.
                    w_ids = wts_v[valid]

                    flat_idx = g_ids * num_inst_ids + i_ids
                    inst_weight.view(-1).scatter_add_(0, flat_idx, w_ids)

           
            # ------------------------------------------------------------------
            # 3) Epoch-end assignment
            # ------------------------------------------------------------------
            if not viewpoint_stack:
                N_g_cur = gaussians.get_xyz.shape[0]
                is_local_voting = (inst_iter_count < local_voting_epochs)
                vote_total_stats = None
                vote_margin_stats = None
                vote_entropy_stats = None
                noisy_id_mask_for_mlp = torch.zeros(N_g_cur, dtype=torch.bool, device="cuda")

                if is_local_voting:
                    # [Decision D7 / File B] Staged local instance voting.
                    all_cams_local = scene.getTrainCameras()
                    cam_list_local = list(all_cams_local)

                    # original pseudo GT 저장 (fallback용)

                    while inst_iter_count < local_voting_epochs:
                        print(f"[INST iter={inst_iter_count}] Local voting: {len(cam_list_local)} anchor views")
                        with torch.no_grad():
                            # Gaussian당 Step2 최고 confidence 추적 (anchor 간 비교용)
                            local_confidence = torch.zeros(N_g_cur, dtype=torch.float32, device="cuda")

                            if local_voting_order == 'greedy_nn':
                                # greedy nearest-neighbor: 현재 anchor에서 가장 가까운 미방문 카메라 순서
                                centers = torch.stack([
                                    cam.camera_center.detach().cpu()
                                    for cam in cam_list_local
                                ], dim=0).float()  # (N, 3)
                                N_cams = len(cam_list_local)
                                visited = torch.zeros(N_cams, dtype=torch.bool)
                                order = []
                                cur = 0
                                visited[cur] = True
                                order.append(cur)
                                for _ in range(N_cams - 1):
                                    dists = torch.norm(centers - centers[cur].unsqueeze(0), dim=1)
                                    dists[visited] = float('inf')
                                    cur = int(dists.argmin().item())
                                    visited[cur] = True
                                    order.append(cur)
                                ordered_cams = [(idx, cam_list_local[idx]) for idx in order]
                            elif local_voting_order == 'random':
                                shuffled_indices = torch.randperm(len(cam_list_local)).tolist()
                                ordered_cams = [(idx, cam_list_local[idx]) for idx in shuffled_indices]
                            else:  # sequential
                                ordered_cams = [(idx, cam_list_local[idx]) for idx in range(len(cam_list_local))]
                            for li, anchor_cam in tqdm(ordered_cams, total=len(ordered_cams),
                                                       desc=f"Local voting epoch#{inst_iter_count}"):
                                nearest_ids_local = list(getattr(anchor_cam, 'nearest_id', []) or [])[:5]
                                local_indices = [li] + nearest_ids_local
                                local_indices = [idx for idx in local_indices if 0 <= idx < len(cam_list_local)]
                                local_cams = [cam_list_local[idx] for idx in local_indices]

                                # 렌더링 한 번만 수행, gaussian_ids/wts도 보존 (pass2 relabeling용)
                                render_cache = []
                                for lcam in local_cams:
                                    lpkg = render(lcam, gaussians, pipe, background,
                                                  num_obj_slots=dataset.num_obj_slots,
                                                  num_median_slots=dataset.num_median_slots)
                                    render_cache.append({
                                        # [C1 ablation] vote-lifting source follows inst_match_mode
                                        'median_ids': lpkg[_MID_KEY].detach(),
                                        'median_wts': lpkg[_MWT_KEY].detach(),
                                        'gaussian_ids': lpkg["gaussian_ids"].detach(),
                                        'gaussian_wts': lpkg["gaussian_weights"].detach(),
                                        'cam': lcam,
                                    })
                                    del lpkg

                                def _build_and_assign(local_renders, use_gate, only_unassigned=False, use_confidence=False):
                                    all_ids = torch.cat([r[2].reshape(-1) for r in local_renders])
                                    unique_l = all_ids[all_ids > 0].unique()
                                    if unique_l.numel() == 0:
                                        return
                                    n_cls = len(unique_l) + 1
                                    max_id = int(unique_l.max().item()) + 1
                                    i2l = torch.zeros(max_id, dtype=torch.long, device="cuda")
                                    l2i = torch.zeros(n_cls, dtype=torch.long, device="cuda")
                                    for ci, oid in enumerate(unique_l.tolist(), start=1):
                                        i2l[oid] = ci
                                        l2i[ci] = oid
                                    buf = torch.zeros(N_g_cur, n_cls, device="cuda")
                                    lopac = gaussians.get_opacity.squeeze()
                                    for lmed_ids, lmed_wts, lgt_l in local_renders:
                                        lk = min(INST_NUM_VOTE_SLOTS, lmed_ids.shape[0])
                                        lcids = lmed_ids[:lk].reshape(-1).long()
                                        lgt_flat = lgt_l.unsqueeze(0).expand(lk, -1, -1).reshape(-1).long()
                                        lgt_mapped = torch.where(
                                            (lgt_flat > 0) & (lgt_flat < max_id),
                                            i2l[lgt_flat.clamp(0, max_id - 1)],
                                            torch.zeros_like(lgt_flat)
                                        )
                                        lopac_ok = True if no_opacity_gate else (lopac[lcids.clamp(min=0)] >= 0.005)
                                        lvalid = (lcids >= 0) & (lcids < N_g_cur) & (lgt_mapped > 0) & lopac_ok
                                        if lvalid.any():
                                            # [Decision D8 / File A] Always use rendering weights in local votes.
                                            lw = lmed_wts[:lk].reshape(-1)[lvalid]
                                            lflat_idx = lcids[lvalid] * n_cls + lgt_mapped[lvalid].clamp(0, n_cls - 1)
                                            if inst_local_view_uniform:
                                                unique_flat_idx, pair_counts = torch.unique(lflat_idx, return_counts=True)
                                                pair_counts = pair_counts.to(dtype=torch.float32, device="cuda")
                                                unique_g = (unique_flat_idx // n_cls).long()
                                                ltotal_per_g = torch.zeros(N_g_cur, dtype=torch.float32, device="cuda")
                                                ltotal_per_g.scatter_add_(0, unique_g, pair_counts)
                                                lw_norm = pair_counts / ltotal_per_g[unique_g].clamp(min=1e-12)
                                                buf.view(-1).scatter_add_(0, unique_flat_idx, lw_norm)
                                                del unique_flat_idx, pair_counts, unique_g, ltotal_per_g, lw_norm
                                            else:
                                                buf.view(-1).scatter_add_(0, lflat_idx, lw)
                                    total_w = buf.sum(dim=1)
                                    old_ids = gaussians._instance_dc[:N_g_cur, 0].long()
                                    cand_compact = buf.argmax(dim=1)
                                    assigned = l2i[cand_compact]
                                    top2 = buf.topk(2, dim=1).values
                                    tie_mask = top2[:, 0] == top2[:, 1]
                                    assigned[tie_mask] = 0
                                    if only_unassigned:
                                        # ID가 이미 있는 Gaussian은 건드리지 않음
                                        assigned[old_ids > 0] = old_ids[old_ids > 0]
                                    elif use_confidence:
                                        # confidence 비교: 이전 anchor보다 득표수가 많을 때만 교체.
                                        # [size-norm] 큰 instance일수록 total_w가 커지는 편향을 줄이기 위해,
                                        # 각 Gaussian이 향하는 후보 instance의 3D 크기(=그 id를 argmax로
                                        # 고른 Gaussian 개수)로 total_w를 정규화한다. 작은 instance가 절대
                                        # 득표량이 적어도 confidence 경쟁에서 밀려 사라지지 않게 한다.
                                        if inst_local_size_norm:
                                            inst_count = torch.bincount(cand_compact, minlength=n_cls).float()
                                            size_per_g = inst_count[cand_compact].clamp(min=1.0)
                                            conf = total_w / size_per_g.pow(inst_local_size_norm_alpha)
                                        else:
                                            conf = total_w
                                        gate_pass = conf > local_confidence
                                        if use_gate and local_gate_min_weight:
                                            # 절대 최소 득표량 floor는 raw total_w 기준 유지(노이즈 차단).
                                            gate_pass = gate_pass & (total_w >= local_gate_min_weight_val)
                                        assigned[~gate_pass] = old_ids[~gate_pass]
                                        # confidence 업데이트(비교 일관성을 위해 정규화된 값으로 저장)
                                        local_confidence[gate_pass] = conf[gate_pass]
                                    elif use_gate and local_gate_min_weight:
                                        assigned[total_w < local_gate_min_weight_val] = old_ids[total_w < local_gate_min_weight_val]
                                    else:
                                        assigned[total_w == 0] = old_ids[total_w == 0]
                                    # [SKIP SEMANTIC] Semantic FG filter bypassed: treat all
                                    # Gaussians as foreground when skip_semantic is active.
                                    if not skip_semantic:
                                        lsem_dc = gaussians._semantic_dc.squeeze(-1)[:N_g_cur]
                                        if is_mos:
                                            assigned[lsem_dc != 1] = 0
                                        elif fg_classes:
                                            lfg_t = torch.tensor(fg_classes, device=lsem_dc.device, dtype=lsem_dc.dtype)
                                            assigned[~torch.isin(lsem_dc, lfg_t)] = 0
                                        else:
                                            assigned[lsem_dc == 0] = 0
                                    gaussians._instance_dc = assigned.reshape(-1, 1).to(torch.int32)
                                    del buf

                                # save pre-step1 state for rollback
                                pre_local_dc = gaussians._instance_dc.clone()

                                # --- Step 1: anchor only, raw pseudo GT, no gate ---
                                anchor_p1 = [(
                                    render_cache[0]['median_ids'],
                                    render_cache[0]['median_wts'],
                                    get_camera_instance_maps(render_cache[0]['cam']).cuda(),
                                )]
                                _build_and_assign(anchor_p1, use_gate=False, only_unassigned=True)
                                del anchor_p1

                                # --- Step 2: nearest views only, relabel with step1 IDs, gate ---
                                if len(render_cache) > 1:
                                    nearest_p2 = []
                                    _vis_pred_panels = []
                                    for r in render_cache[1:]:
                                        lpred_inst = get_instance_pred(gaussians, r['gaussian_ids'], r['gaussian_wts'])
                                        lgt_obj = get_camera_instance_maps(r['cam']).cuda()
                                        _vis_pred_panels.append(lpred_inst.cpu().numpy().astype(np.int64))
                                        lgt_obj = relabel_gt_instance_by_pred_local(lgt_obj, lpred_inst)
                                        nearest_p2.append((r['median_ids'], r['median_wts'], lgt_obj))
                                        del lpred_inst

                                    # step1 rollback
                                    gaussians._instance_dc = pre_local_dc.clone()
                                    _build_and_assign(nearest_p2, use_gate=True, use_confidence=True)
                                    del nearest_p2

                                else:
                                    # nearest view 없음 → step1 rollback
                                    gaussians._instance_dc = pre_local_dc.clone()

                                # --- Step 3: pseudo GT 교체 ---
                                for r in render_cache:
                                    lpred_inst = get_instance_pred(gaussians, r['gaussian_ids'], r['gaussian_wts'])
                                    lgt_obj = get_camera_instance_maps(r['cam']).cuda()
                                    lgt_refined = relabel_gt_instance_by_pred_local(lgt_obj, lpred_inst)
                                    r['cam'].__dict__['instances'] = lgt_refined.cpu()
                                    del lpred_inst, lgt_obj, lgt_refined

                                del pre_local_dc, render_cache

                                if li % 50 == 0:
                                    torch.cuda.empty_cache()
                                    from PIL import Image as PILImage, ImageDraw, ImageFont
                                    lvis_dir = os.path.join(scene.model_path, "instance_map_local")
                                    os.makedirs(lvis_dir, exist_ok=True)
                                    try:
                                        _lfont = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
                                    except Exception:
                                        _lfont = ImageFont.load_default()

                                    def _ltitle(arr, title):
                                        H_, W_, _ = arr.shape
                                        img = PILImage.new('RGB', (W_, H_ + 28), (30, 30, 30))
                                        img.paste(PILImage.fromarray(arr), (0, 28))
                                        ImageDraw.Draw(img).text((4, 4), title, fill=(255, 220, 50), font=_lfont)
                                        return np.array(img, dtype=np.uint8)

                                    with torch.no_grad():
                                        avis_pkg = render(anchor_cam, gaussians, pipe, background,
                                                          num_obj_slots=dataset.num_obj_slots,
                                                          num_median_slots=dataset.num_median_slots)
                                        anchor_pred = get_instance_pred(gaussians, avis_pkg["gaussian_ids"], avis_pkg["gaussian_weights"])
                                        del avis_pkg
                                    anchor_detic = get_camera_instance_maps(anchor_cam).cuda()
                                    real_gt_np = load_real_gt_instance(dataset.source_path, anchor_cam.image_name, anchor_pred.shape, is_mos)

                                    lp1 = _ltitle(visualize_obj(anchor_pred.cpu().numpy().astype(np.int64)),
                                                  f"[local#{inst_iter_count} anchor#{li}] pred_inst")
                                    lp2 = _ltitle(visualize_obj(anchor_detic.cpu().numpy().astype(np.int64)),
                                                  f"[local#{inst_iter_count} anchor#{li}] pseudo-GT")
                                    lp3 = _ltitle(visualize_obj(real_gt_np),
                                                  f"[local#{inst_iter_count} anchor#{li}] real-GT")
                                    lconcat = np.concatenate([lp1, lp2, lp3], axis=1)
                                    torchvision.utils.save_image(
                                        torch.from_numpy(lconcat).permute(2, 0, 1).float() / 255.0,
                                        os.path.join(lvis_dir, f"epoch{inst_iter_count:02d}_anchor{li:04d}.png")
                                    )

                        assigned = gaussians._instance_dc[:N_g_cur, 0].long()
                        n_assigned = int((assigned > 0).sum().item())
                        n_unique = int(assigned[assigned > 0].unique().numel())
                        print(f"[INST iter={inst_iter_count}] Local voting epoch done. "
                              f"assigned={n_assigned}/{N_g_cur} unique_ids={n_unique}")
                        inst_iter_count += 1

                    assigned = gaussians._instance_dc[:N_g_cur, 0].long()

                    # local voting 중 교체된 pseudo GT를 original로 복원

                else:
                    # -------------------------------------------------------
                    # GLOBAL VOTING
                    # -------------------------------------------------------
                    # BOOTSTRAP STEP 3: random fill unassigned FG Gaussians
                    if inst_iter_count == 0:
                        # [SKIP SEMANTIC] When semantic assignment is skipped, only treat
                        # Gaussians that already received an instance ID from local voting
                        # as foreground.
                        if skip_semantic:
                            is_fg_s3 = (gaussians._instance_dc[:N_g_cur, 0].long() > 0)
                        else:
                            sem_dc_s3 = gaussians._semantic_dc.squeeze(-1)[:N_g_cur]
                            if is_mos:
                                is_fg_s3 = (sem_dc_s3 == 1)
                            elif fg_classes:
                                fg_t_s3 = torch.tensor(fg_classes, device=sem_dc_s3.device, dtype=sem_dc_s3.dtype)
                                is_fg_s3 = torch.isin(sem_dc_s3, fg_t_s3)
                            else:
                                is_fg_s3 = (sem_dc_s3 != 0)
                        current_ids_s3 = gaussians._instance_dc[:N_g_cur, 0].long()
                        unassigned_s3 = is_fg_s3 & (current_ids_s3 == 0)
                        n_unassigned_s3 = int(unassigned_s3.sum().item())
                        if n_unassigned_s3 > 0:
                            used_ids_s3 = set(current_ids_s3[current_ids_s3 > 0].unique().cpu().tolist())
                            unused_ids_s3 = [i for i in range(1, num_inst_ids) if i not in used_ids_s3]
                            if unused_ids_s3:
                                unused_t_s3 = torch.tensor(unused_ids_s3, dtype=torch.int32, device="cuda")
                                idx_s3 = unassigned_s3.nonzero(as_tuple=True)[0]
                                if n_unassigned_s3 <= len(unused_ids_s3):
                                    perm = torch.randperm(len(unused_ids_s3), device="cuda")[:n_unassigned_s3]
                                    gaussians._instance_dc.data[idx_s3, 0] = unused_t_s3[perm]
                                else:
                                    repeats = (n_unassigned_s3 + len(unused_ids_s3) - 1) // len(unused_ids_s3)
                                    tiled = unused_t_s3.repeat(repeats)[:n_unassigned_s3]
                                    perm = torch.randperm(n_unassigned_s3, device="cuda")
                                    gaussians._instance_dc.data[idx_s3, 0] = tiled[perm]
                                print(f"[BOOTSTRAP STEP 3] Random-filled {n_unassigned_s3} "
                                      f"unassigned FG Gaussians into _instance_dc")

                    # [size-norm] 큰 instance일수록 더 많은 표를 받아 작은 instance를
                    # 흡수하는 편향을 줄인다. argmax 직전에 각 instance column을 그
                    # instance의 3D 크기(=raw argmax로 그 id를 고른 Gaussian 수)로 나눠
                    # 작은 id의 표를 상대적으로 보존한다. id 0(배경/미할당)은 정규화에서
                    # 제외(divisor=1)하여 FG 쪽으로 끌려가지 않게 한다.
                    # 메모리: inst_weight(N_g x C)의 전체 복사본을 만들면 큰 씬(garden 등)에서
                    # OOM이 나므로, 정규화는 행(Gaussian) 청크 단위로 argmax/tie만 계산한다.
                    use_size_norm = inst_local_size_norm and float(inst_global_size_norm_alpha) != 0.0
                    if use_size_norm:
                        raw_assigned = inst_weight.argmax(dim=1)
                        inst_count = torch.bincount(
                            raw_assigned, minlength=inst_weight.shape[1]
                        ).float()
                        size_div = inst_count.clamp(min=1.0).pow(inst_global_size_norm_alpha)
                        size_div[0] = 1.0
                        inv = (1.0 / size_div).unsqueeze(0)              # (1, C)
                        N_gw = inst_weight.shape[0]
                        assigned = torch.empty(N_gw, dtype=torch.long, device=inst_weight.device)
                        tie_mask = torch.empty(N_gw, dtype=torch.bool, device=inst_weight.device)
                        row_chunk = 524288
                        for s in range(0, N_gw, row_chunk):
                            e = min(s + row_chunk, N_gw)
                            w_chunk = inst_weight[s:e] * inv             # (chunk, C) only
                            t2 = w_chunk.topk(2, dim=1).values
                            assigned[s:e] = w_chunk.argmax(dim=1)
                            tie_mask[s:e] = t2[:, 0] == t2[:, 1]
                            del w_chunk, t2
                        del inv
                    else:
                        # size-norm off(또는 alpha=0): 원본 동작, 전체 복사 없음.
                        assigned = inst_weight.argmax(dim=1)
                        # Exclude ties: if two or more IDs share the max vote, leave unassigned
                        top2 = inst_weight.topk(2, dim=1).values
                        tie_mask = top2[:, 0] == top2[:, 1]
                    assigned[tie_mask] = 0

                    # total_w / vote 통계는 raw inst_weight 기준 유지(MLP teacher/protect·fallback용).
                    total_w = inst_weight.sum(dim=1)
                    vote_total_stats, vote_margin_stats, vote_entropy_stats, _vote_top1_stats = compute_instance_vote_refine_stats(inst_weight)

                    # No-weight Gaussians: preserve random IDs written by STEP 3 above
                    assigned[total_w == 0] = gaussians._instance_dc[:N_g_cur, 0].long()[total_w == 0]
                    assigned = assigned.clamp(0, num_inst_ids - 1)

                    # Gaussians without valid semantic labels stay unassigned.
                    # [SKIP SEMANTIC] When semantic assignment is skipped, treat all
                    # Gaussians as foreground so instance voting is not blocked.
                    if skip_semantic:
                        no_sem = torch.zeros(N_g_cur, dtype=torch.bool, device=assigned.device)
                    else:
                        sem_dc = gaussians._semantic_dc.squeeze(-1)[:N_g_cur]
                        if is_mos:
                            no_sem = (sem_dc != 1)
                        elif fg_classes:
                            fg_tensor = torch.tensor(fg_classes, device=sem_dc.device, dtype=sem_dc.dtype)
                            no_sem = ~torch.isin(sem_dc, fg_tensor)
                        else:
                            no_sem = (sem_dc == 0)
                        if use_fg_mask:
                            assigned[no_sem] = 0
                    is_fg = ~no_sem

                    # ------------------------------------------------------------------
                    # 4) Foreground fallback
                    # ------------------------------------------------------------------
                    unassigned_fg = is_fg & (assigned == 0)

                    if use_fg_mask and unassigned_fg.any():
                        # 4-1) Restore weight argmax for FG Gaussians with weight and low entropy.
                        fallback_raw = unassigned_fg & (total_w > 0)
                        if fallback_raw.any():
                            # 메모리: w_fb=inst_weight[fallback](M x C)와 그 파생 임시들이
                            # 큰 씬(garden 등)에서 OOM을 낸다. fallback 대상 행을 청크로
                            # 나눠 low-entropy argmax 복원을 수행한다(수학적으로 동일).
                            fb_idx = fallback_raw.nonzero(as_tuple=True)[0]
                            row_chunk = 262144
                            for s in range(0, fb_idx.numel(), row_chunk):
                                idx_c = fb_idx[s:s + row_chunk]
                                w_c = inst_weight[idx_c]                          # (chunk, C)
                                tw_c = w_c.sum(dim=1, keepdim=True).clamp(min=1e-6)
                                p_c = w_c / tw_c
                                raw_ent = -(p_c.clamp(min=1e-8).log() * p_c).sum(dim=1)
                                n_nz = (w_c > 0).float().sum(dim=1).clamp(min=2)
                                low_entropy = (raw_ent / n_nz.log()) < 0.7        # [0, 1]
                                if low_entropy.any():
                                    sel = idx_c[low_entropy]
                                    assigned[sel] = w_c[low_entropy].argmax(dim=1)
                                del w_c, tw_c, p_c, raw_ent, n_nz, low_entropy

                        # Gated NN fallback replaced by INST-MLP (called once at the
                        # very end after split + sep-veto merge).  Remaining ID-0
                        # foreground Gaussians are intentionally left here so the MLP
                        # fills them from XYZ+SH features.
                        still_unassigned = is_fg & (assigned == 0)
                        if still_unassigned.any() and inst_iter_count >= INST_NUM_ITERS - 1:
                            print(
                                f"[INST iter={inst_iter_count}] "
                                f"No NN fill: leaving {int(still_unassigned.sum().item())} "
                                f"foreground ID-0 Gaussians for INST-MLP"
                            )

                        n_recovered = int((is_fg & (assigned > 0)).sum().item()) - int(
                            (is_fg & (assigned > 0) & ~unassigned_fg).sum().item()
                        )
                        print(
                            f"[INST iter={inst_iter_count}] "
                            f"Foreground fallback (low-entropy argmax): {n_recovered} Gaussians recovered"
                        )


                # ------------------------------------------------------------------
                # Noise removal: zero out instance IDs with too few Gaussians.
                # Removed Gaussians re-enter voting in the next iteration.
                # ------------------------------------------------------------------
                if inst_min_gaussians > 0:
                    max_id = int(assigned.max().item())
                    if max_id > 0:
                        id_counts = torch.bincount(
                            assigned.clamp(min=0), minlength=max_id + 1
                        )
                        small_mask = torch.zeros(max_id + 1, dtype=torch.bool,
                                                 device=assigned.device)
                        small_mask[1:] = (id_counts[1:] > 0) & (id_counts[1:] < inst_min_gaussians)
                        if small_mask.any():
                            noise_gauss = small_mask[assigned]
                            n_noise_ids = int(small_mask.sum().item())
                            n_noise_g   = int(noise_gauss.sum().item())
                            noisy_id_mask_for_mlp |= noise_gauss
                            assigned[noise_gauss] = 0
                            print(f"[INST iter={inst_iter_count}] "
                                  f"Noise removal: {n_noise_ids} small IDs "
                                  f"({n_noise_g} Gaussians) → unassigned for re-vote")

                            # No gated-NN re-propagation after noise removal on the
                            # final iter: INST-MLP handles all remaining ID-0 foreground
                            # Gaussians (including those just zeroed) in one pass.
                            if inst_iter_count >= INST_NUM_ITERS - 1:
                                re_unassigned = is_fg & (assigned == 0)
                                if re_unassigned.any():
                                    print(f"[INST iter={inst_iter_count}] "
                                          f"No NN re-assign after noise removal: "
                                          f"{int(re_unassigned.sum().item())} Gaussians left for INST-MLP")

                # ------------------------------------------------------------------
                # OOM safety: cap the number of distinct instance IDs. Global voting
                # allocates N_g x num_ids and per-view get_instance_pred allocates
                # num_ids x H x W; both blow up when unique_ids is large. Keep the
                # largest-by-Gaussian-count IDs and zero the rest (they re-enter as
                # ID-0 foreground and the INST-MLP refills them).
                # ------------------------------------------------------------------
                if max_inst_ids > 0:
                    pres = assigned[assigned > 0].unique()
                    if pres.numel() > max_inst_ids:
                        amax = int(assigned.max().item())
                        counts = torch.bincount(assigned.clamp(min=0), minlength=amax + 1)
                        keep = pres[torch.argsort(counts[pres], descending=True)[:max_inst_ids]]
                        keep_lut = torch.zeros(amax + 1, dtype=torch.bool, device=assigned.device)
                        keep_lut[keep] = True
                        drop_mask = (assigned > 0) & (~keep_lut[assigned.clamp(min=0)])
                        n_drop_g = int(drop_mask.sum().item())
                        assigned[drop_mask] = 0
                        noisy_id_mask_for_mlp |= drop_mask
                        print(f"[INST iter={inst_iter_count}] ID cap {pres.numel()}->{max_inst_ids}: "
                              f"dropped {pres.numel() - max_inst_ids} smallest IDs "
                              f"({n_drop_g} Gaussians) for OOM safety")

                if inst_iter_count >= INST_NUM_ITERS - 1:
                    mlp_vote_total = vote_total_stats.detach().clone() if vote_total_stats is not None else None
                    mlp_vote_margin = vote_margin_stats.detach().clone() if vote_margin_stats is not None else None
                    mlp_vote_entropy = vote_entropy_stats.detach().clone() if vote_entropy_stats is not None else None
                    mlp_noisy_id_mask = noisy_id_mask_for_mlp.detach().clone()
                    # Raw vote buffer (column j = compact ID j) for forced_evidence backend.
                    mlp_inst_weight_raw = inst_weight.detach().clone() if inst_weight is not None else None

                gaussians._instance_dc = assigned.reshape(-1, 1).to(torch.int32)

                n_assigned = int((assigned > 0).sum().item())
                n_unique = int(assigned[assigned > 0].unique().numel())
                print(f"[INST iter={inst_iter_count}] assigned={n_assigned}/{N_g_cur} unique_ids={n_unique}")

                inst_iter_count += 1
                if inst_iter_count < INST_NUM_ITERS:
                    next_is_global = (inst_iter_count >= local_voting_epochs)
                    if next_is_global:
                        # Compact remap: unique IDs → 1..N to avoid OOM from sparse large IDs
                        unique_assigned = assigned[assigned > 0].unique()
                        n_compact = len(unique_assigned) + 1  # +1 for background 0
                        remap = torch.zeros(int(assigned.max().item()) + 1, dtype=torch.long, device="cuda")
                        remap[unique_assigned] = torch.arange(1, len(unique_assigned) + 1, device="cuda")
                        assigned = remap[assigned]
                        gaussians._instance_dc = assigned.reshape(-1, 1).to(torch.int32)
                        num_inst_ids = max(n_compact, 2)
                        inst_weight = torch.zeros(N_g_cur, num_inst_ids, dtype=torch.float32, device="cuda")
                        print(f"[INSTANCE] Starting iter {inst_iter_count} (global vote), "
                              f"compact buffer size={num_inst_ids}")
                    else:
                        print(f"[INSTANCE] Starting iter {inst_iter_count} (local vote)")
                else:
                    print(f"[INSTANCE] All {INST_NUM_ITERS} instance iterations complete.")

                    # [Decision D11 / File B] Final-only shape-continuation merge
                    # with multi-view separation veto. Default is ON in this merge.
                    if inst_final_sep_merge:
                        sep_out_dir = os.path.join(scene.model_path, "final_sep_veto_merge")
                        n_remap, sep_summary = apply_final_separation_veto_merge(
                            gaussians=gaussians,
                            scene=scene,
                            pipe=pipe,
                            background=background,
                            dataset=dataset,
                            n_g_cur=N_g_cur,
                            out_dir=sep_out_dir,
                            max_sep_ratio=inst_final_sep_merge_max_sep_ratio,
                            max_diff_cc_ratio=inst_final_sep_merge_max_diff_cc_ratio,
                            shape_containment=inst_final_sep_merge_containment,
                        )
                        print(
                            f"[FINAL SEP MERGE] remapped={n_remap}, "
                            f"selected={sep_summary.get('num_selected_non_chaining', 0)}, "
                            f"pairs={sep_summary.get('num_pairs', 0)}, "
                            f"out={sep_out_dir}"
                        )

                    # Instance MLP: fill foreground ID-0 Gaussians that voting,
                    # split, and sep-veto merge could not resolve.
                    # Runs AFTER all geometric post-processing and BEFORE
                    # semantic-instance consensus so consensus sees complete IDs.
                    if inst_mlp_fill:
                        inst_mlp_out_dir = os.path.join(scene.model_path, "instance_mlp_fill")
                        if inst_mlp_dump_state:
                            # Inputs of the completion step, for offline backend replay
                            # (scripts/replay_completion_backends.py).
                            os.makedirs(inst_mlp_out_dir, exist_ok=True)
                            _ng = int(N_g_cur)
                            _cpu = lambda t: None if t is None else t.detach().cpu()
                            torch.save(dict(
                                n_g=_ng, xyz=_cpu(gaussians.get_xyz[:_ng]),
                                features_dc=_cpu(gaussians._features_dc[:_ng]),
                                instance_dc=_cpu(gaussians._instance_dc[:_ng]),
                                semantic_dc=_cpu(gaussians._semantic_dc[:_ng]),
                                vote_total=_cpu(mlp_vote_total), vote_margin=_cpu(mlp_vote_margin),
                                vote_entropy=_cpu(mlp_vote_entropy), noisy_id_mask=_cpu(mlp_noisy_id_mask),
                                fg_classes=fg_classes, bg_classes=seg_data.get('bg_classes', []), is_mos=is_mos,
                            ), os.path.join(inst_mlp_out_dir, "completion_state.pt"))
                        apply_instance_feature_mlp_fill(
                            gaussians=gaussians,
                            fg_classes=fg_classes,
                            bg_classes=seg_data.get('bg_classes', []),
                            is_mos=is_mos,
                            n_g=N_g_cur,
                            output_dir=inst_mlp_out_dir,
                            fill_conf=inst_mlp_fill_conf,
                            hidden_dim=inst_mlp_hidden,
                            num_layers=inst_mlp_layers,
                            dropout=inst_mlp_dropout,
                            steps=inst_mlp_steps,
                            batch_size=inst_mlp_batch_size,
                            lr=1e-3,
                            weight_decay=1e-4,
                            max_train_points=inst_mlp_max_train_points,
                            posenc_freqs=inst_mlp_posenc_freqs,
                            refine_existing=inst_mlp_refine,
                            vote_total=mlp_vote_total,
                            vote_margin=mlp_vote_margin,
                            vote_entropy=mlp_vote_entropy,
                            noisy_id_mask=mlp_noisy_id_mask,
                            teacher_min_votes=inst_mlp_teacher_min_votes,
                            teacher_min_margin=inst_mlp_teacher_margin,
                            teacher_max_entropy=inst_mlp_teacher_entropy,
                            protect_min_votes=inst_mlp_protect_min_votes,
                            protect_min_margin=inst_mlp_protect_margin,
                            protect_max_entropy=inst_mlp_protect_entropy,
                            overwrite_conf=inst_mlp_overwrite_conf,
                            xyz_only=inst_mlp_xyz_only,
                            pe_type=inst_mlp_pe_type,
                            hashgrid_cfg={
                                "n_levels": inst_mlp_hash_levels,
                                "n_features_per_level": inst_mlp_hash_features,
                                "log2_hashmap_size": inst_mlp_hash_log2_size,
                                "base_resolution": inst_mlp_hash_base_res,
                                "finest_resolution": inst_mlp_hash_finest_res,
                            },
                            use_residual=inst_mlp_use_residual,
                            include_scale=inst_mlp_feat_scale,
                            include_opacity=inst_mlp_feat_opacity,
                            include_normal=inst_mlp_feat_normal,
                            # completion backend
                            completion_backend=completion_backend,
                            inst_weight_raw=mlp_inst_weight_raw,
                            knn_k=completion_knn_k,
                            knn_weighting=completion_knn_weighting,
                            knn_bandwidth_mult=completion_knn_bandwidth_mult,
                            graph_k=completion_graph_k,
                            graph_alpha=completion_graph_alpha,
                            graph_bandwidth_mult=completion_graph_bandwidth_mult,
                            graph_max_iters=completion_graph_max_iters,
                            graph_tol=completion_graph_tol,
                        )

                    # [RGB PROBE] Test whether pruning low-instance-confidence
                    # foreground Gaussians changes PSNR/SSIM (hypothesis check).
                    if straddle_analysis:
                        analyze_straddling_correlation(
                            gaussians=gaussians, scene=scene, pipe=pipe, background=background,
                            dataset=dataset, vote_total=mlp_vote_total, vote_margin=mlp_vote_margin,
                            vote_entropy=mlp_vote_entropy, out_dir=scene.model_path,
                        )
                    if prune_probe:
                        probe_confidence_prune(
                            gaussians=gaussians, scene=scene, pipe=pipe, background=background,
                            vote_total=mlp_vote_total, vote_margin=mlp_vote_margin,
                            vote_entropy=mlp_vote_entropy, out_dir=scene.model_path,
                        )

                    # [Decision D12 / File B] Optional Gaussian-level instance→semantic consensus.
                    if sem_gaussian_inst_consensus:
                        consensus_csv = os.path.join(
                            scene.model_path,
                            f"gaussian_instance_semantic_consensus_{sem_gaussian_inst_consensus_mode}.csv"
                        )
                        apply_gaussian_instance_semantic_consensus(
                            gaussians=gaussians,
                            scene=scene,
                            pipe=pipe,
                            background=background,
                            dataset=dataset,
                            num_semantic_classes=num_semantic_classes,
                            mode=sem_gaussian_inst_consensus_mode,
                            mapping_views="train",
                            top_frac=sem_gaussian_inst_consensus_top_frac,
                            min_gaussians=sem_gaussian_inst_consensus_min_gaussians,
                            ignore_inst0=True,
                            output_csv=consensus_csv,
                        )

                    pc_dir = os.path.join(scene.model_path, "point_cloud")
                    os.makedirs(pc_dir, exist_ok=True)
                    ply_save_path = os.path.join(pc_dir, f"iteration_{iteration}.ply")
                    gaussians.save_ply(ply_save_path)
                    print(f"[PLY] Saved final gaussians to {ply_save_path}")
                    progress_bar.close()
                    return

        if use_geo:
            geo_labels = get_gaussian_instance_labels(gaussians).squeeze(1)
            # If you want a geometry regularizer here, plug it in using geo_labels.
            # This branch is intentionally kept minimal because the old helper was unused.
            _ = geo_labels

        # Close no_grad if still open (normal voting iterations where
        # sem_loss didn't trigger — the transitional iteration already
        # closed it above the sem_loss block).
        if sem_voting_active and _no_grad_ctx is not None:
            _no_grad_ctx.__exit__(None, None, None)
            _no_grad_ctx = None

        # Free render outputs once all per-view stages (semantic, instance, loss)
        # are done. Placed here — just before backward — so every stage above
        # can safely use pkg / slot_gaussian_idx / slot_weights.
        still_in_voting = sem_start_multi_view and sem_iter_count < SEM_NUM_ITERS
        if sem_voting_active and still_in_voting:
            del pkg, slot_gaussian_idx, slot_weights, contrib_map, contrib_ids
            del image, gt_image
            torch.cuda.empty_cache()

        if not skip_backward:
            loss.backward()

        iter_end.record()

        with torch.no_grad():
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log

            if iteration % 10 == 0:
                log_msg = f"[{iteration}] loss={ema_loss_for_log:.6f}"
                if iteration >= opt.normal_start_iter and opt.lambda_normal > 0:
                    try:
                        log_msg += f" L_normal={normal_loss.item():.4f}"
                    except NameError:
                        pass
                try:
                    if sem_loss_active:
                        log_msg += f" L_sem={loss_sem.item():.6f}"
                    # Always print gradient norms during semantic phase
                    if sem_start_multi_view:
                        xyz_gn = gaussians._xyz.grad.norm().item() if gaussians._xyz.grad is not None else 0
                        opa_gn = gaussians._opacity.grad.norm().item() if gaussians._opacity.grad is not None else 0
                        scl_gn = gaussians._scaling.grad.norm().item() if gaussians._scaling.grad is not None else 0
                        rot_gn = gaussians._rotation.grad.norm().item() if gaussians._rotation.grad is not None else 0
                        log_msg += f" grad(xyz={xyz_gn:.8f} opa={opa_gn:.8f} scl={scl_gn:.8f} rot={rot_gn:.8f})"
                except NameError:
                    pass
                tqdm.write(log_msg)
                progress_bar.update(10)

            if iteration == opt.iterations:
                progress_bar.close()

            if (iteration % 500 == 0 or iteration == 33001) and not sem_voting_active:
                def _label_to_tensor(label_map):
                    if label_map is None:
                        H, W = gt_image.shape[-2], gt_image.shape[-1]
                        return torch.zeros(3, H, W)
                    arr = label_map.cpu().numpy() if isinstance(label_map, torch.Tensor) else np.asarray(label_map)
                    if arr.ndim > 2:
                        arr = arr[0]
                    rgb = visualize_obj(arr.astype(np.int32))
                    return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0

                gt_sem_raw = getattr(viewpoint_cam, "semantics", None)
                gt_inst_raw = getattr(viewpoint_cam, "instances", None)
                if gt_inst_raw is None:
                    gt_inst_raw = getattr(viewpoint_cam, "objects", None)

                _sid = slot_gaussian_idx.detach()
                _sw  = slot_weights.detach()
                if int(gaussians.get_semantic.max().item()) > 0:
                    pred_sem_t = _label_to_tensor(
                        get_semantic_pred(gaussians, _sid, _sw)
                    )
                else:
                    coverage = _sw.max(dim=0).values.cpu().clamp(0, 1)
                    pred_sem_t = coverage.unsqueeze(0).expand(3, -1, -1)
                pred_inst = get_instance_pred(gaussians, _sid, _sw)

                grid = torchvision.utils.make_grid(
                    torch.stack([
                        gt_image.cpu().clamp(0, 1),
                        _label_to_tensor(gt_sem_raw),
                        _label_to_tensor(gt_inst_raw),
                        image.detach().cpu().clamp(0, 1),
                        pred_sem_t.cpu(),
                        _label_to_tensor(pred_inst),
                    ]),
                    nrow=3, padding=4, pad_value=1.0,
                )
                torchvision.utils.save_image(
                    grid,
                    os.path.join(scene.model_path, f"save_img/grid_{iteration:05d}.png")
                )

            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)

            if eval_iterations and iteration in eval_iterations:
                evaluate_reconstruction(gaussians, scene, pipe, background, iteration)

            if iteration < opt.densify_until_iter and not skip_backward:
                gaussians.max_radii2D[visibility_filter] = torch.max(
                    gaussians.max_radii2D[visibility_filter],
                    radii[visibility_filter]
                )
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(
                        opt.densify_grad_threshold,
                        0.005,
                        scene.cameras_extent,
                        size_threshold,
                        need_extra=False,
                    )

                if iteration % opt.opacity_reset_interval == 0 or (
                    dataset.white_background and iteration == opt.densify_from_iter
                ):
                    gaussians.reset_opacity()

            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

            if iteration in checkpoint_iterations:
                torch.save(
                    (gaussians.capture(), iteration),
                    os.path.join(scene.model_path, f"chkpnt{iteration}.pth")
                )

    print("\nTraining complete.")


# ------------------------- Entrypoint -------------------------

if __name__ == "__main__":
    parser = ArgumentParser(
        description="Merged 3DGS training: contrastive semantic voting + staged instance voting"
    )

    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)

    # [Minimal CLI] Keep only controls needed by the selected merged algorithms.
    parser.add_argument("--warmup_iters", type=int, default=30000,
                        help="Stage-1 duration before multi-view assignment starts.")
    parser.add_argument("--ply_dir", type=str, default=None,
                        help="Path to pre-trained PLY. If set, skip warmup and load this file.")
    parser.add_argument("--eval_iterations", nargs="+", type=int, default=[],
                        help="Iterations at which to run PSNR/SSIM/LPIPS evaluation.")
    # File A contrastive semantic voting / semantic loss controls.
    parser.add_argument("--warp_conf_k", type=int, default=5,
                        help="Number of nearest views to warp for semantic confidence; 0 disables warp confidence.")
    parser.add_argument("--warp_conf_thr", type=float, default=0.0,
                        help="Zero out warp confidence below this threshold.")
    parser.add_argument("--sem_contrast_purity_thr", type=float, default=0.70,
                        help="Keep per-view semantic votes only when top1/total evidence exceeds this purity.")
    parser.add_argument("--sem_contrast_margin_thr", type=float, default=0.15,
                        help="Keep per-view semantic votes only when (top1-top2)/total exceeds this margin.")
    parser.add_argument("--sem_contrast_neg_lambda", type=float, default=0.50,
                        help="Negative contrastive penalty multiplier for non-dominant touched classes.")

    # File B staged local voting and gated foreground recovery.
    parser.add_argument("--inst_num_iters", type=int, default=7,
                        help="Total number of instance voting epochs: local + global.")
    parser.add_argument("--local_voting_epochs", type=int, default=0,
                        help="Number of staged local voting epochs before global voting.")
    parser.add_argument("--local_voting_order", type=str, default="sequential",
                        choices=["sequential", "random", "greedy_nn"],
                        help="Anchor view order for staged local voting.")
    parser.add_argument("--local_gate_min_weight", action="store_true", default=False,
                        help="Preserve old local ID if total vote weight is below --local_gate_min_weight_val.")
    parser.add_argument("--local_gate_min_weight_val", type=float, default=1.0,
                        help="Threshold used by --local_gate_min_weight.")
    parser.add_argument("--inst_local_size_norm", action="store_true", default=False,
                        help="In local voting, normalize confidence by candidate instance 3D size "
                             "(# Gaussians choosing that id) so small instances are not absorbed by large ones.")
    parser.add_argument("--inst_local_size_norm_alpha", type=float, default=0.0,
                        help="Exponent for --inst_local_size_norm in LOCAL voting (0=off-like, 1=full size division).")
    parser.add_argument("--inst_global_size_norm_alpha", type=float, default=0.0,
                        help="Exponent for --inst_local_size_norm in GLOBAL voting (0=off-like, 1=full size division).")

    # Instance MLP — fills foreground ID-0 Gaussians after split/sep-veto merge.
    parser.set_defaults(inst_mlp_fill=True)
    parser.add_argument("--no_inst_mlp_fill", action="store_false", dest="inst_mlp_fill",
                        help="Disable the default final instance MLP fill.")
    parser.add_argument("--inst_mlp_fill_conf", type=float, default=0.0,
                        help="Minimum softmax confidence to assign a positive instance ID. "
                             "0.0 = argmax fill (no threshold).")
    parser.set_defaults(inst_mlp_refine=True)
    parser.add_argument("--no_inst_mlp_refine", action="store_false", dest="inst_mlp_refine",
                        help="Disable MLP refinement of uncertain positive-ID Gaussians; still fill ID-0 foreground Gaussians.")
    parser.add_argument("--inst_mlp_overwrite_conf", type=float, default=0.70,
                        help="Minimum MLP softmax confidence required to overwrite an uncertain positive instance ID.")
    parser.add_argument("--inst_mlp_teacher_min_votes", type=float, default=1.0,
                        help="Minimum total vote mass for a positive-ID Gaussian to be used as a confident MLP teacher.")
    parser.add_argument("--inst_mlp_teacher_margin", type=float, default=0.30,
                        help="Minimum top1-top2 vote probability margin for confident MLP teacher labels.")
    parser.add_argument("--inst_mlp_teacher_entropy", type=float, default=0.60,
                        help="Maximum normalized vote entropy for confident MLP teacher labels.")
    parser.add_argument("--inst_mlp_protect_min_votes", type=float, default=1.0,
                        help="Minimum total vote mass used when deciding whether an existing positive ID is protected from overwrite.")
    parser.add_argument("--inst_mlp_protect_margin", type=float, default=0.50,
                        help="Existing positive IDs with vote margin above this threshold are protected from MLP overwrite.")
    parser.add_argument("--inst_mlp_protect_entropy", type=float, default=0.40,
                        help="Existing positive IDs with vote entropy below this threshold are protected from MLP overwrite.")
    parser.add_argument("--inst_mlp_hidden", type=int, default=256,
                        help="Hidden dimension for the instance MLP.")
    parser.add_argument("--inst_mlp_layers", type=int, default=8,
                        help="Number of hidden layers for the instance MLP.")
    parser.add_argument("--inst_mlp_dropout", type=float, default=0.10,
                        help="Dropout for the instance MLP.")
    parser.add_argument("--inst_mlp_steps", type=int, default=3000,
                        help="Mini-batch optimisation steps for the instance MLP.")
    parser.add_argument("--inst_mlp_batch_size", type=int, default=8192,
                        help="Mini-batch size for the instance MLP.")
    parser.add_argument("--inst_mlp_max_train_points", type=int, default=1300000,
                        help="Class-balanced cap on teacher Gaussians used for MLP training.")
    parser.add_argument("--inst_mlp_posenc_freqs", type=int, default=8,
                        help="Fourier positional-encoding frequencies for XYZ in the instance MLP; colour input is _features_dc only.")
    parser.add_argument("--inst_local_view_uniform", action="store_true", default=False,
                        help="View-balanced staged local instance voting.")
    parser.add_argument("--inst_min_gaussians", type=int, default=0,
                        help="Remove IDs with fewer than this many Gaussians each instance epoch.")
    # File B final separation-veto merge. D11 selected default ON.
    parser.add_argument("--no_inst_final_sep_merge", action="store_true", default=False,
                        help="Disable File B final separation-veto merge. It is enabled by default.")
    parser.add_argument("--inst_final_sep_merge_max_sep_ratio", type=float, default=0.30)
    parser.add_argument("--inst_final_sep_merge_max_diff_cc_ratio", type=float, default=0.25)
    parser.add_argument("--inst_final_sep_merge_containment", type=float, default=0.80)

    # Semantic MLP fill — fills sem==0 Gaussians after semantic voting completes.
    parser.add_argument("--sem_mlp_fill", action="store_true", default=False,
                        help="Train a per-scene semantic MLP after voting and fill unlabeled Gaussians.")
    parser.add_argument("--sem_mlp_fill_conf", type=float, default=0.55,
                        help="Minimum softmax confidence to assign a semantic class (0=argmax).")
    parser.add_argument("--sem_mlp_train_min_conf", type=float, default=0.0,
                        help="Minimum per-Gaussian vote confidence to be used as a teacher.")
    parser.add_argument("--sem_mlp_train_min_votes", type=float, default=1.0,
                        help="Minimum total vote weight to be used as a teacher.")
    parser.add_argument("--sem_mlp_hidden", type=int, default=128,
                        help="Hidden dimension for the semantic MLP.")
    parser.add_argument("--sem_mlp_layers", type=int, default=4,
                        help="Number of hidden layers for the semantic MLP.")
    parser.add_argument("--sem_mlp_dropout", type=float, default=0.10,
                        help="Dropout for the semantic MLP.")
    parser.add_argument("--sem_mlp_steps", type=int, default=1500,
                        help="Mini-batch optimisation steps for the semantic MLP.")
    parser.add_argument("--sem_mlp_batch_size", type=int, default=8192,
                        help="Mini-batch size for the semantic MLP.")
    parser.add_argument("--sem_mlp_max_train_points", type=int, default=200000,
                        help="Class-balanced cap on teacher Gaussians for semantic MLP training.")
    parser.add_argument("--sem_mlp_posenc_freqs", type=int, default=4,
                        help="Fourier positional-encoding frequencies for the semantic MLP.")
    parser.add_argument("--sem_mlp_overwrite", action="store_true", default=False,
                        help="Also overwrite already-labeled Gaussians if MLP confidence >= fill_conf.")

    # File B optional instance→semantic consensus.
    parser.add_argument("--sem_gaussian_inst_consensus", action="store_true", default=False,
                        help="Apply File B Gaussian-level instance→semantic consensus before saving final PLY.")
    parser.add_argument("--sem_gaussian_inst_consensus_mode", type=str, default="count",
                        choices=["count", "opacity", "render_slot", "render_pixel"])
    parser.add_argument("--sem_gaussian_inst_consensus_top_frac", type=float, default=0.0)
    parser.add_argument("--sem_gaussian_inst_consensus_min_gaussians", type=int, default=1)

    # Precomputed instance maps.
    parser.add_argument("--precomputed_instance_maps_dir", type=str, default=None,
                        help="Absolute path to a directory of precomputed instance ID map PNGs. "
                             "Each file is a grayscale PNG (IDs 0–255) named <image_name>.png. "
                             "When set, overrides any instance maps loaded from --instance_path "
                             "and should be combined with --skip_semantic.")
    parser.add_argument("--skip_semantic", action="store_true", default=False,
                        help="Skip the semantic voting / assignment stage entirely and go "
                             "directly to instance voting after warmup. Required when using "
                             "--precomputed_instance_maps_dir (no semantic labels are assigned).")

    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility.")

    # Ablation flags
    parser.add_argument("--no_opacity_gate", action="store_true", default=False,
                        help="Ablation C1: skip per-Gaussian opacity threshold filter during all voting steps.")
    parser.add_argument("--inst_match_mode", type=str, default="median",
                        choices=["median", "contrib"],
                        help="Ablation C1: 2D-3D matching source for vote lifting — "
                             "'median' (top-K Gaussians at the median-depth surface, default) or "
                             "'contrib' (top-K Gaussians by alpha contribution).")
    parser.add_argument("--max_inst_ids", type=int, default=500,
                        help="Cap on distinct instance IDs during voting (OOM safety). When the "
                             "assignment has more IDs, the smallest-by-Gaussian-count IDs are "
                             "zeroed (re-filled by the INST-MLP). 0 disables the cap.")
    parser.add_argument("--prune_probe", action="store_true", default=False,
                        help="RGB probe: after the instance MLP, prune low-confidence foreground "
                             "Gaussians (by vote entropy/margin/total) and log the PSNR/SSIM delta.")
    parser.add_argument("--straddle_analysis", action="store_true", default=False,
                        help="Correlation analysis: per-Gaussian instance entropy vs scale vs RGB "
                             "error (Spearman + decile table + figure). Cheap hypothesis validation.")
    parser.add_argument("--inst_mlp_xyz_only", action="store_true", default=False,
                        help="Ablation C3: use only normalised-XYZ positional encoding for instance MLP (no DC colour).")

    # Instance MLP positional-encoding type (C3 structure ablation)
    parser.add_argument("--inst_mlp_pe_type", type=str, default="fourier",
                        choices=["fourier", "hashgrid"],
                        help="Positional encoding for the instance MLP: 'fourier' (default) or 'hashgrid' (Instant-NGP).")
    parser.add_argument("--inst_mlp_hash_levels", type=int, default=16,
                        help="Hash-grid: number of resolution levels.")
    parser.add_argument("--inst_mlp_hash_features", type=int, default=2,
                        help="Hash-grid: features per level.")
    parser.add_argument("--inst_mlp_hash_log2_size", type=int, default=15,
                        help="Hash-grid: log2 of the per-level hash table size.")
    parser.add_argument("--inst_mlp_hash_base_res", type=int, default=16,
                        help="Hash-grid: coarsest resolution.")
    parser.add_argument("--inst_mlp_hash_finest_res", type=int, default=512,
                        help="Hash-grid: finest resolution.")

    # Instance MLP Tier-1 structure: residual connections + feature expansion (C3 ablation)
    parser.add_argument("--inst_mlp_use_residual", action="store_true", default=False,
                        help="Use pre-norm residual blocks in the instance MLP instead of a plain stack.")
    parser.add_argument("--inst_mlp_feat_scale", action="store_true", default=False,
                        help="Add per-Gaussian log-scale (3 dim) to the instance MLP input.")
    parser.add_argument("--inst_mlp_feat_opacity", action="store_true", default=False,
                        help="Add per-Gaussian opacity (1 dim) to the instance MLP input.")
    parser.add_argument("--inst_mlp_feat_normal", action="store_true", default=False,
                        help="Add per-Gaussian world-space normal (3 dim) to the instance MLP input.")
    parser.add_argument("--inst_mlp_dump_state", action="store_true", default=False,
                        help="Save the inputs of the instance-completion step to instance_mlp_fill/completion_state.pt.")
    # completion backend
    parser.add_argument("--completion_backend", type=str, default="mlp",
                        choices=["none", "forced_evidence", "majority", "nearest_xyz",
                                 "weighted_knn", "graph_label_propagation", "linear", "mlp"],
                        help="Instance-completion backend.")
    parser.add_argument("--completion_knn_k", type=int, default=10,
                        help="k for nearest_xyz / weighted_knn backends.")
    parser.add_argument("--completion_knn_weighting", type=str, default="rbf",
                        choices=["rbf", "uniform"],
                        help="Weighting scheme for weighted_knn backend.")
    parser.add_argument("--completion_knn_bandwidth_mult", type=float, default=1.0,
                        help="Bandwidth multiplier for RBF weighting in weighted_knn backend.")
    parser.add_argument("--completion_graph_k", type=int, default=16,
                        help="k-NN neighbours per node for graph_label_propagation backend.")
    parser.add_argument("--completion_graph_alpha", type=float, default=0.9,
                        help="Diffusion weight alpha for graph_label_propagation backend.")
    parser.add_argument("--completion_graph_bandwidth_mult", type=float, default=1.0,
                        help="Bandwidth multiplier for edge weights in graph_label_propagation.")
    parser.add_argument("--completion_graph_max_iters", type=int, default=100,
                        help="Max propagation iterations for graph_label_propagation backend.")
    parser.add_argument("--completion_graph_tol", type=float, default=1e-4,
                        help="Convergence tolerance for graph_label_propagation backend.")

    args = parser.parse_args(sys.argv[1:])

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    saving_iterations = [10000, 15000, 20000, 30000, 40000]
    if hasattr(args, "iterations"):
        saving_iterations.append(args.iterations)

    print("Optimizing", args.model_path)
    safe_state(False)

    training(
        lp.extract(args),
        op.extract(args),
        pp.extract(args),
        saving_iterations=saving_iterations,
        checkpoint_iterations=[],
        checkpoint=None,
        debug_from=-1,
        ply_dir=args.ply_dir,
        warmup_iters_arg=args.warmup_iters,
        eval_iterations=args.eval_iterations,
        precomputed_instance_dir=args.precomputed_instance_maps_dir,
        skip_semantic=args.skip_semantic,
        inst_final_sep_merge=not args.no_inst_final_sep_merge,
        inst_final_sep_merge_max_sep_ratio=args.inst_final_sep_merge_max_sep_ratio,
        inst_final_sep_merge_max_diff_cc_ratio=args.inst_final_sep_merge_max_diff_cc_ratio,
        inst_final_sep_merge_containment=args.inst_final_sep_merge_containment,
        inst_min_gaussians=args.inst_min_gaussians,
        inst_num_iters=args.inst_num_iters,
        inst_local_view_uniform=args.inst_local_view_uniform,
        local_voting_epochs=args.local_voting_epochs,
        local_voting_order=args.local_voting_order,
        local_gate_min_weight=args.local_gate_min_weight,
        local_gate_min_weight_val=args.local_gate_min_weight_val,
        inst_local_size_norm=args.inst_local_size_norm,
        inst_local_size_norm_alpha=args.inst_local_size_norm_alpha,
        inst_global_size_norm_alpha=args.inst_global_size_norm_alpha,
        depth_of_contrib_ids=args.depth_of_contrib_ids,
        inst_match_mode=args.inst_match_mode,
        max_inst_ids=args.max_inst_ids,
        prune_probe=args.prune_probe,
        straddle_analysis=args.straddle_analysis,
        sem_gaussian_inst_consensus=args.sem_gaussian_inst_consensus,
        sem_gaussian_inst_consensus_mode=args.sem_gaussian_inst_consensus_mode,
        sem_gaussian_inst_consensus_top_frac=args.sem_gaussian_inst_consensus_top_frac,
        sem_gaussian_inst_consensus_min_gaussians=args.sem_gaussian_inst_consensus_min_gaussians,
        warp_conf_k=args.warp_conf_k,
        warp_conf_thr=args.warp_conf_thr,
        sem_contrast_purity_thr=args.sem_contrast_purity_thr,
        sem_contrast_margin_thr=args.sem_contrast_margin_thr,
        sem_contrast_neg_lambda=args.sem_contrast_neg_lambda,
        inst_mlp_fill=args.inst_mlp_fill,
        inst_mlp_fill_conf=args.inst_mlp_fill_conf,
        inst_mlp_hidden=args.inst_mlp_hidden,
        inst_mlp_layers=args.inst_mlp_layers,
        inst_mlp_dropout=args.inst_mlp_dropout,
        inst_mlp_steps=args.inst_mlp_steps,
        inst_mlp_batch_size=args.inst_mlp_batch_size,
        inst_mlp_max_train_points=args.inst_mlp_max_train_points,
        inst_mlp_posenc_freqs=args.inst_mlp_posenc_freqs,
        inst_mlp_refine=args.inst_mlp_refine,
        inst_mlp_teacher_min_votes=args.inst_mlp_teacher_min_votes,
        inst_mlp_teacher_margin=args.inst_mlp_teacher_margin,
        inst_mlp_teacher_entropy=args.inst_mlp_teacher_entropy,
        inst_mlp_protect_min_votes=args.inst_mlp_protect_min_votes,
        inst_mlp_protect_margin=args.inst_mlp_protect_margin,
        inst_mlp_protect_entropy=args.inst_mlp_protect_entropy,
        inst_mlp_overwrite_conf=args.inst_mlp_overwrite_conf,
        sem_mlp_fill=args.sem_mlp_fill,
        sem_mlp_fill_conf=args.sem_mlp_fill_conf,
        sem_mlp_train_min_conf=args.sem_mlp_train_min_conf,
        sem_mlp_train_min_votes=args.sem_mlp_train_min_votes,
        sem_mlp_hidden=args.sem_mlp_hidden,
        sem_mlp_layers=args.sem_mlp_layers,
        sem_mlp_dropout=args.sem_mlp_dropout,
        sem_mlp_steps=args.sem_mlp_steps,
        sem_mlp_batch_size=args.sem_mlp_batch_size,
        sem_mlp_max_train_points=args.sem_mlp_max_train_points,
        sem_mlp_posenc_freqs=args.sem_mlp_posenc_freqs,
        sem_mlp_overwrite=args.sem_mlp_overwrite,
        no_opacity_gate=args.no_opacity_gate,
        inst_mlp_xyz_only=args.inst_mlp_xyz_only,
        inst_mlp_pe_type=args.inst_mlp_pe_type,
        inst_mlp_hash_levels=args.inst_mlp_hash_levels,
        inst_mlp_hash_features=args.inst_mlp_hash_features,
        inst_mlp_hash_log2_size=args.inst_mlp_hash_log2_size,
        inst_mlp_hash_base_res=args.inst_mlp_hash_base_res,
        inst_mlp_hash_finest_res=args.inst_mlp_hash_finest_res,
        inst_mlp_use_residual=args.inst_mlp_use_residual,
        inst_mlp_feat_scale=args.inst_mlp_feat_scale,
        inst_mlp_feat_opacity=args.inst_mlp_feat_opacity,
        inst_mlp_feat_normal=args.inst_mlp_feat_normal,
        completion_backend=args.completion_backend,
        completion_knn_k=args.completion_knn_k,
        completion_knn_weighting=args.completion_knn_weighting,
        completion_knn_bandwidth_mult=args.completion_knn_bandwidth_mult,
        completion_graph_k=args.completion_graph_k,
        completion_graph_alpha=args.completion_graph_alpha,
        completion_graph_bandwidth_mult=args.completion_graph_bandwidth_mult,
        completion_graph_max_iters=args.completion_graph_max_iters,
        completion_graph_tol=args.completion_graph_tol,
        inst_mlp_dump_state=args.inst_mlp_dump_state,
    )