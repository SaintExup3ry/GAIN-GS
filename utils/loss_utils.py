# Copyright (C) 2023, Gaussian-Grouping
# Gaussian-Grouping research group, https://github.com/lkeab/gaussian-grouping
# All rights reserved.
#
# ------------------------------------------------------------------------
# Modified from codes in Gaussian-Splatting 
# GRAPHDECO research group, https://team.inria.fr/graphdeco

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp
from scipy.spatial import cKDTree

def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()


def L1_loss_appearance(image, gt_image, gaussians, view_idx):
    """View-specific photometric correction (RaDe-GS style).

    mode 0 (NO):   plain L1
    mode 1 (GS):   transformed = R @ image + t   (per-view 3x4 affine)
    mode 3 (PGSR): transformed = exp(scale) * image + bias
    """
    mode = getattr(gaussians, 'app_mode', 0)
    emb = getattr(gaussians, '_appearance_embeddings', None)
    if mode == 0 or emb is None:
        return l1_loss(image, gt_image)
    e = gaussians.get_appearance_embedding(view_idx)
    if mode == 1:  # GS: 3x4 affine
        transformed = torch.addmm(e[:3, 3, None], e[:3, :3], image.reshape(3, -1)).reshape_as(image)
    elif mode == 3:  # PGSR: exp(scale)*image + bias
        scale = e[0].view(3, 1, 1)
        bias = e[1].view(3, 1, 1)
        transformed = torch.exp(scale) * image + bias
    else:
        return l1_loss(image, gt_image)
    return l1_loss(transformed, gt_image)

def masked_l1_loss(network_output, gt, mask):
    mask = mask.float()[None,:,:].repeat(gt.shape[0],1,1)
    loss = torch.abs((network_output - gt)) * mask
    loss = loss.sum() / mask.sum()
    return loss

def weighted_l1_loss(network_output, gt, weight):
    loss = torch.abs((network_output - gt)) * weight
    return loss.mean()

def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


def loss_cls_3d(features, predictions, k=5, lambda_val=2.0, max_points=200000, sample_size=800):
    """
    Compute the neighborhood consistency loss for a 3D point cloud using Top-k neighbors
    and the KL divergence.
    
    :param features: Tensor of shape (N, D), where N is the number of points and D is the dimensionality of the feature.
    :param predictions: Tensor of shape (N, C), where C is the number of classes.
    :param k: Number of neighbors to consider.
    :param lambda_val: Weighting factor for the loss.
    :param max_points: Maximum number of points for downsampling. If the number of points exceeds this, they are randomly downsampled.
    :param sample_size: Number of points to randomly sample for computing the loss.
    
    :return: Computed loss value.
    """
    # Conditionally downsample if points exceed max_points
    if features.size(0) > max_points:
        indices = torch.randperm(features.size(0))[:max_points]
        features = features[indices]
        predictions = predictions[indices]


    # Randomly sample points for which we'll compute the loss
    indices = torch.randperm(features.size(0))[:sample_size]
    sample_features = features[indices]
    sample_preds = predictions[indices]

    # Compute top-k nearest neighbors directly in PyTorch
    dists = torch.cdist(sample_features, features)  # Compute pairwise distances
    _, neighbor_indices_tensor = dists.topk(k, largest=False)  # Get top-k smallest distances

    # Fetch neighbor predictions using indexing
    neighbor_preds = predictions[neighbor_indices_tensor]

    # Compute KL divergence
    kl = sample_preds.unsqueeze(1) * (torch.log(sample_preds.unsqueeze(1) + 1e-10) - torch.log(neighbor_preds + 1e-10))
    loss = kl.sum(dim=-1).mean()

    # Normalize loss into [0, 1]
    num_classes = predictions.size(1)
    normalized_loss = loss / num_classes

    return lambda_val * normalized_loss


def compute_multi_view_geo_loss(viewpoint_cam, nearest_cam, render_pkg, gaussians, pipe, pixel_noise_th=1.0, kernel_size=0.3, use_3d_filter=False):
    """RaDe-GS style multi-view forward-backward reprojection consistency.

    Args:
        viewpoint_cam: current training camera (must have Fx, Fy, Cx, Cy, R, T,
                       world_view_transform, image_height, image_width).
        nearest_cam:   nearest training camera (same attributes).
        render_pkg:    dict from render(), must include "depth" with shape
                       (1, H, W) or (H, W).
        gaussians:     GaussianModel instance.
        pipe:          pipeline params (need .debug, .compute_cov3D_python).
        pixel_noise_th: outlier threshold on reprojection error in pixels.
        kernel_size:   Mip-Splatting kernel size for the sample_depth rasterizer.

    Returns:
        (geo_loss, d_mask)
          geo_loss: scalar tensor
          d_mask:   (H, W) bool tensor of valid pixels
    """
    from gaussian_renderer import sample_depth

    if nearest_cam is None:
        zero = torch.tensor([0.0], dtype=torch.float32, device="cuda")
        return zero, None

    H = int(viewpoint_cam.image_height)
    W = int(viewpoint_cam.image_width)

    # Camera R/T come as numpy from dataset_readers; convert to cuda tensors.
    def _as_cuda(arr):
        if isinstance(arr, torch.Tensor):
            return arr.to(device="cuda", dtype=torch.float32)
        return torch.as_tensor(arr, device="cuda", dtype=torch.float32)

    R_view_t = _as_cuda(viewpoint_cam.R)
    T_view_t = _as_cuda(viewpoint_cam.T)
    R_near_t = _as_cuda(nearest_cam.R)
    T_near_t = _as_cuda(nearest_cam.T)

    # 1) Unproject current-view pixels into 3D using rendered depth.
    with torch.no_grad():
        ix = (torch.arange(W, device="cuda", dtype=torch.float32) - viewpoint_cam.Cx) / viewpoint_cam.Fx
        iy = (torch.arange(H, device="cuda", dtype=torch.float32) - viewpoint_cam.Cy) / viewpoint_cam.Fy
        view_to_nearest_T = (
            -viewpoint_cam.world_view_transform[:3, :3].T @ R_near_t @ T_near_t
            + viewpoint_cam.world_view_transform[3, :3]
        )
        nearest_to_view_R = R_near_t.transpose(1, 0) @ viewpoint_cam.world_view_transform[:3, :3]

    depth_reshape = render_pkg["depth"].squeeze().unsqueeze(-1)  # (H, W, 1)
    pts = torch.cat([
        depth_reshape * ix[None, :, None],
        depth_reshape * iy[:, None, None],
        depth_reshape,
    ], dim=-1)  # (H, W, 3) in current-view camera frame

    # 2) Transform pts into world then into nearest-cam frame, ready as sample_depth input.
    pts_world = (pts - T_view_t) @ R_view_t.transpose(1, 0)
    # sample_depth input must be in nearest_cam's frame
    pts_in_nearest = pts_world @ R_near_t + T_near_t

    # 3) Sample depth along those rays in nearest_cam.
    sampled_pkg = sample_depth(pts_in_nearest, nearest_cam, gaussians, pipe, kernel_size, use_3d_filter=use_3d_filter)
    pts_in_nearest_cam = sampled_pkg["sampled_depth"]  # (H, W, 3)
    d_mask = sampled_pkg["inside"]                     # (H, W)

    # 4) Reproject back into current view.
    pts_in_view_cam = view_to_nearest_T + pts_in_nearest_cam @ nearest_to_view_R
    pts_projections = pts_in_view_cam[..., :2] / torch.clamp_min(pts_in_view_cam[..., 2:], 1e-7)
    pts_projections = torch.addcmul(
        pts_projections.new_tensor([viewpoint_cam.Cx, viewpoint_cam.Cy]),
        pts_projections.new_tensor([viewpoint_cam.Fx, viewpoint_cam.Fy]),
        pts_projections,
    )

    # 5) Compare to original pixel coordinates.
    ix_grid, iy_grid = torch.meshgrid(
        torch.arange(W, device="cuda", dtype=torch.int32),
        torch.arange(H, device="cuda", dtype=torch.int32),
        indexing="xy",
    )
    pixels = torch.stack([ix_grid, iy_grid], dim=-1)
    pixel_f = pixels.to(torch.float32)
    pixel_noise = torch.pairwise_distance(pts_projections, pixel_f)

    with torch.no_grad():
        d_mask = torch.logical_and(d_mask, pixel_noise < pixel_noise_th)
        weights = torch.exp(-pixel_noise)
        weights = torch.where(d_mask, weights, torch.zeros_like(weights))

    if not d_mask.any():
        zero = torch.tensor([0.0], dtype=torch.float32, device="cuda")
        return zero, d_mask, weights, pixels

    geo_loss = ((weights * pixel_noise)[d_mask]).mean()
    return geo_loss, d_mask, weights, pixels


def compute_multi_view_ncc_loss(viewpoint_cam, nearest_cam, render_pkg, d_mask, weights,
                                pixels, patch_size=3):
    """RaDe-GS multi-view NCC loss on warped gray patches.

    Depends on the `warp_patch_ncc` CUDA extension.

    Args:
        viewpoint_cam / nearest_cam: cameras with Fx/Fy/Cx/Cy + gray_image.
        render_pkg: dict with "depth" (1,H,W) and "normal" (3,H,W).
        d_mask: (H,W) bool from compute_multi_view_geo_loss (valid pixels).
        weights: (H,W) float (same source).
        pixels: (H,W,2) int32 pixel coordinate grid (same source).

    Returns:
        ncc_loss: scalar tensor.
    """
    import warp_patch_ncc

    H_full = viewpoint_cam.image_height
    W_full = viewpoint_cam.image_width
    if not d_mask.any():
        zero_map = torch.zeros(H_full, W_full, device=d_mask.device, dtype=torch.float32)
        return torch.tensor([0.0], dtype=torch.float32, device=d_mask.device), zero_map

    d_mask_flat = torch.flatten(d_mask)
    valid_indices = torch.argwhere(d_mask_flat).squeeze(1)
    w_flat = torch.flatten(weights)[valid_indices]
    pix_sel = torch.index_select(pixels.view(-1, 2), dim=0, index=valid_indices)

    ref_to_near_R = (
        nearest_cam.world_view_transform[:3, :3].transpose(-1, -2)
        @ viewpoint_cam.world_view_transform[:3, :3]
    )
    ref_to_near_t = (
        -ref_to_near_R @ viewpoint_cam.world_view_transform[3, :3]
        + nearest_cam.world_view_transform[3, :3]
    )

    depth_sel = torch.index_select(render_pkg["depth"].view(-1), dim=0, index=valid_indices)
    normal_sel = torch.index_select(render_pkg["normal"].view(3, -1), dim=1, index=valid_indices).transpose(1, 0)

    cc, valid_mask = warp_patch_ncc.warp_patch_ncc(
        depth_sel,
        normal_sel,
        pix_sel,
        ref_to_near_R.T,
        ref_to_near_t,
        viewpoint_cam.gray_image.to("cuda").squeeze(),
        nearest_cam.gray_image.to("cuda").squeeze(),
        viewpoint_cam.Fx, viewpoint_cam.Fy, viewpoint_cam.Cx, viewpoint_cam.Cy,
        nearest_cam.Fx, nearest_cam.Fy, nearest_cam.Cx, nearest_cam.Cy,
        False,
    )
    ncc = torch.clamp(1 - cc, 0.0, 2.0)
    ncc_mask = (ncc < 0.9) & valid_mask

    ncc_weighted = ncc.squeeze() * w_flat
    ncc_loss_vals = ncc_weighted[ncc_mask.squeeze()]

    if ncc_mask.any():
        loss = ncc_loss_vals.mean()
    else:
        loss = torch.tensor([0.0], dtype=torch.float32, device="cuda")

    # (H, W) error map for visualization — 0 where not computed
    ncc_map = torch.zeros(H_full * W_full, device=cc.device, dtype=torch.float32)
    flat_idx = pix_sel[:, 1] * W_full + pix_sel[:, 0]
    ncc_map.scatter_(0, flat_idx.long(), ncc.squeeze().float())
    ncc_map = ncc_map.view(H_full, W_full)

    return loss, ncc_map


