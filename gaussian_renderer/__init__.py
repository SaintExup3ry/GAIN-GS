#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None, debug=False, visibility_filter=None, contrib_ids=None, require_coord=False, require_depth=False, num_obj_slots=10, num_median_slots=10, use_3d_filter=False):
    """
    Render the scene.

    Background tensor (bg_color) must be on GPU!
    """

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        kernel_size=0.0,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        require_depth=require_depth,
        require_coord=require_coord,
        num_obj_slots=num_obj_slots,
        num_median_slots=num_median_slots,
        debug=pipe.debug
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if use_3d_filter:
        scales_filt, opacity = pc.get_scaling_n_opacity_with_3D_filter
        if pipe.compute_cov3D_python:
            cov3D_precomp = pc.get_covariance(scaling_modifier)
        else:
            scales = scales_filt
            rotations = pc.get_rotation
    else:
        opacity = pc.get_opacity
        if pipe.compute_cov3D_python:
            cov3D_precomp = pc.get_covariance(scaling_modifier)
        else:
            scales = pc.get_scaling
            rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features
            sh_objs = pc.get_objects.to(dtype=torch.int32).contiguous()
    else:
        colors_precomp = override_color


    # Rasterize visible Gaussians to image, obtain their radii (on screen).
    P = pc.get_xyz.shape[0]
    id2slot_ptr = torch.full((P,), -1, dtype=torch.int32, device='cuda')
    if contrib_ids is not None:
        for i, ids in enumerate(contrib_ids):
            id2slot_ptr[ids] = i

    if visibility_filter is None:
        (rendered_image, radii, coord, mcoord, depth, mdepth, alpha, normal,
         obj_ids, obj_weights, median_ids, median_weights,
         contrib_map, contrib_ids_out, out_top_contributions) = rasterizer(
            means3D = means3D,
            means2D = means2D,
            shs = shs,
            sh_objs = sh_objs,
            colors_precomp = colors_precomp,
            opacities = opacity,
            scales = scales,
            rotations = rotations,
            cov3D_precomp = cov3D_precomp,
            id2slot_ptr = id2slot_ptr)
    else:
        (rendered_image, radii, coord, mcoord, depth, mdepth, alpha, normal,
         obj_ids, obj_weights, median_ids, median_weights,
         contrib_map, contrib_ids_out, out_top_contributions) = rasterizer(
            means3D = means3D[visibility_filter],
            means2D = means2D[visibility_filter],
            shs = shs[visibility_filter],
            sh_objs = sh_objs[visibility_filter],
            colors_precomp = colors_precomp if colors_precomp is None else colors_precomp[visibility_filter],
            opacities = opacity[visibility_filter],
            scales = scales[visibility_filter],
            rotations = rotations[visibility_filter],
            cov3D_precomp = cov3D_precomp if cov3D_precomp is None else cov3D_precomp[visibility_filter],
            id2slot_ptr = id2slot_ptr)

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "gaussian_ids": obj_ids,
            "gaussian_weights": obj_weights,
            "median_gaussian_ids": median_ids,
            "median_gaussian_weights": median_weights,
            "contrib_map": contrib_map,
            "contrib_ids": contrib_ids_out,
            "ids_values": out_top_contributions,
            "depth": depth,
            "mdepth": mdepth,
            "alpha": alpha,
            "normal": normal,
            "coord": coord,
            "mcoord": mcoord,}


def sample_depth(points3D, viewpoint_camera, pc: GaussianModel, pipe, kernel_size: float = 0.3, scaling_modifier: float = 1.0, use_3d_filter=False):
    """RaDe-GS sample_depth: for each input 3D point (in camera frame of
    `viewpoint_camera`), re-rasterize along its ray and return the Gaussian-
    rendered 3D position sampled along that ray.

    Returns dict:
      "sampled_depth": (..., 3) tensor — reconstructed 3D pts in camera frame
      "inside":        (...,)  bool   — whether each point got a valid accumulation
    """
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        kernel_size=kernel_size,
        bg=torch.zeros(3, dtype=torch.float32, device="cuda"),
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        require_depth=True,
        require_coord=False,
        num_obj_slots=1,
        num_median_slots=1,
        debug=pipe.debug,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz

    scales = None
    rotations = None
    cov3D_precomp = None
    if use_3d_filter:
        scales_filt, opacity = pc.get_scaling_n_opacity_with_3D_filter
        if pipe.compute_cov3D_python:
            cov3D_precomp = pc.get_covariance(scaling_modifier)
        else:
            scales = scales_filt
            rotations = pc.get_rotation
    else:
        opacity = pc.get_opacity
        if pipe.compute_cov3D_python:
            cov3D_precomp = pc.get_covariance(scaling_modifier)
        else:
            scales = pc.get_scaling
            rotations = pc.get_rotation

    sampled, inside = rasterizer.sample_depth(
        points3D=points3D,
        means3D=means3D,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
    )
    return {"sampled_depth": sampled, "inside": inside}
