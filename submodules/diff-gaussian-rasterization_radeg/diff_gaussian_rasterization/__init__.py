#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# Modified to include object rendering + contribution tracking from Gaussian-Grouping
#

from typing import NamedTuple
import torch.nn as nn
import torch
from . import _C

def cpu_deep_copy_tuple(input_tuple):
    copied_tensors = [item.cpu().clone() if isinstance(item, torch.Tensor) else item for item in input_tuple]
    return tuple(copied_tensors)

def rasterize_gaussians(
    means3D,
    means2D,
    sh,
    sh_objs,
    colors_precomp,
    opacities,
    scales,
    rotations,
    cov3Ds_precomp,
    raster_settings,
    id2slot_ptr,
):
    return _RasterizeGaussians.apply(
        means3D,
        means2D,
        sh,
        sh_objs,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
        id2slot_ptr,
    )

class _RasterizeGaussians(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        sh,
        sh_objs,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
        id2slot_ptr,
    ):

        # Restructure arguments the way that the C++ lib expects them
        args = (
            raster_settings.bg,
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.kernel_size,
            raster_settings.image_height,
            raster_settings.image_width,
            sh,
            sh_objs,
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.require_coord,
            raster_settings.require_depth,
            raster_settings.debug,
            id2slot_ptr,
            raster_settings.num_obj_slots,
            raster_settings.num_median_slots,
        )

        # Invoke C++/CUDA rasterizer
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)
            try:
                (num_rendered, color, coord, mcoord, alpha, normal, depth, mdepth,
                 radii, geomBuffer, binningBuffer, imgBuffer,
                 obj_ids, obj_weights, median_ids, median_weights,
                 contrib_map, contrib_ids, out_top_contributions) = _C.rasterize_gaussians(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            (num_rendered, color, coord, mcoord, alpha, normal, depth, mdepth,
             radii, geomBuffer, binningBuffer, imgBuffer,
             obj_ids, obj_weights, median_ids, median_weights,
             contrib_map, contrib_ids, out_top_contributions) = _C.rasterize_gaussians(*args)

        # Keep relevant tensors for backward
        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.save_for_backward(colors_precomp, means3D, scales, rotations, cov3Ds_precomp,
                              normal, radii, sh, sh_objs, geomBuffer, binningBuffer, imgBuffer, alpha)
        return color, radii, coord, mcoord, depth, mdepth, alpha, normal, obj_ids, obj_weights, median_ids, median_weights, contrib_map, contrib_ids, out_top_contributions

    @staticmethod
    def backward(ctx, grad_color, grad_radii, grad_coord, grad_mcoord, grad_depth, grad_mdepth,
                 grad_alpha, grad_normal, grad_obj_ids, grad_obj_weights, grad_median_ids, grad_median_weights,
                 grad_contrib_map, grad_contrib_ids, grad_top_contributions):

        # Restore necessary values from context
        num_rendered = ctx.num_rendered
        raster_settings = ctx.raster_settings
        (colors_precomp, means3D, scales, rotations, cov3Ds_precomp,
         normal, radii, sh, sh_objs, geomBuffer, binningBuffer, imgBuffer, alpha) = ctx.saved_tensors

        # Restructure args as C++ method expects them
        args = (raster_settings.bg,
                means3D,
                radii,
                colors_precomp,
                scales,
                rotations,
                raster_settings.scale_modifier,
                cov3Ds_precomp,
                raster_settings.viewmatrix,
                raster_settings.projmatrix,
                raster_settings.tanfovx,
                raster_settings.tanfovy,
                raster_settings.kernel_size,
                grad_color,
                grad_obj_weights if grad_obj_weights is not None else torch.zeros(raster_settings.num_obj_slots, raster_settings.image_height, raster_settings.image_width, dtype=means3D.dtype, device=means3D.device),
                raster_settings.num_obj_slots,
                grad_coord,
                grad_mcoord,
                grad_depth,
                grad_mdepth,
                grad_alpha,
                grad_normal,
                normal,
                sh,
                sh_objs,
                raster_settings.sh_degree,
                raster_settings.campos,
                geomBuffer,
                num_rendered,
                binningBuffer,
                imgBuffer,
                alpha,
                raster_settings.require_coord,
                raster_settings.require_depth,
                raster_settings.debug)

        # Compute gradients for relevant tensors by invoking backward method
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)
            try:
                grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_sh, grad_scales, grad_rotations = _C.rasterize_gaussians_backward(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_bw.dump")
                print("\nAn error occured in backward. Writing snapshot_bw.dump for debugging.\n")
                raise ex
        else:
            grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_sh, grad_scales, grad_rotations = _C.rasterize_gaussians_backward(*args)

        grads = (
            grad_means3D,
            grad_means2D,
            grad_sh,
            None,  # sh_objs (not differentiable)
            grad_colors_precomp,
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_cov3Ds_precomp,
            None,  # raster_settings
            None,  # id2slot_ptr
        )

        return grads

class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int
    tanfovx : float
    tanfovy : float
    kernel_size : float
    bg : torch.Tensor
    scale_modifier : float
    viewmatrix : torch.Tensor
    projmatrix : torch.Tensor
    sh_degree : int
    campos : torch.Tensor
    prefiltered : bool
    require_depth : bool
    require_coord : bool
    num_obj_slots : int
    num_median_slots : int
    debug : bool

class GaussianRasterizer(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def markVisible(self, positions):
        with torch.no_grad():
            raster_settings = self.raster_settings
            visible = _C.mark_visible(
                positions,
                raster_settings.viewmatrix,
                raster_settings.projmatrix)
        return visible

    def forward(self, means3D, means2D, opacities, shs=None, sh_objs=None,
                colors_precomp=None, scales=None, rotations=None,
                cov3D_precomp=None, id2slot_ptr=None):

        raster_settings = self.raster_settings

        if (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None):
            raise Exception('Please provide exactly one of either SHs or precomputed colors!')

        if ((scales is None or rotations is None) and cov3D_precomp is None) or ((scales is not None or rotations is not None) and cov3D_precomp is not None):
            raise Exception('Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!')

        if shs is None:
            shs = torch.Tensor([])
        if sh_objs is None:
            sh_objs = torch.Tensor([]).to(dtype=torch.int32)
        if colors_precomp is None:
            colors_precomp = torch.Tensor([])
        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3D_precomp is None:
            cov3D_precomp = torch.Tensor([])
        if id2slot_ptr is None:
            P = means3D.shape[0]
            id2slot_ptr = torch.full((P,), -1, dtype=torch.int32, device='cuda')

        return rasterize_gaussians(
            means3D,
            means2D,
            shs,
            sh_objs,
            colors_precomp,
            opacities,
            scales,
            rotations,
            cov3D_precomp,
            raster_settings,
            id2slot_ptr,
        )

    def integrate(self, points3D, means3D, means2D, opacities, shs=None, colors_precomp=None, scales=None, rotations=None, cov3D_precomp=None, view2gaussian_precomp=None):
        raster_settings = self.raster_settings

        if (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None):
            raise Exception('Please provide exactly one of either SHs or precomputed colors!')

        if ((scales is None or rotations is None) and cov3D_precomp is None) or ((scales is not None or rotations is not None) and cov3D_precomp is not None):
            raise Exception('Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!')

        if shs is None:
            shs = torch.Tensor([])
        if colors_precomp is None:
            colors_precomp = torch.Tensor([])
        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3D_precomp is None:
            cov3D_precomp = torch.Tensor([])
        if view2gaussian_precomp is None:
            view2gaussian_precomp = torch.Tensor([])

        subpixel_offset = torch.zeros((int(raster_settings.image_height), int(raster_settings.image_width), 2), dtype=torch.float32, device="cuda")
        args = (
            raster_settings.bg,
            points3D,
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3D_precomp,
            view2gaussian_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            0.0,
            subpixel_offset,
            raster_settings.image_height,
            raster_settings.image_width,
            shs,
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.debug
        )

        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)
            try:
                num_rendered, color, alpha_integrated, color_integrated, radii, geomBuffer, binningBuffer, imgBuffer = _C.integrate_gaussians_to_points(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            num_rendered, color, alpha_integrated, color_integrated, point_coordinate, point_sdf, radii, geomBuffer, binningBuffer, imgBuffer = _C.integrate_gaussians_to_points(*args)

        return color, alpha_integrated, color_integrated, point_coordinate, point_sdf, radii

    def sample_depth(self, points3D, means3D, opacities, scales=None, rotations=None, cov3D_precomp=None):
        if ((scales is None or rotations is None) and cov3D_precomp is None) or (
            (scales is not None or rotations is not None) and cov3D_precomp is not None
        ):
            raise Exception("Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!")

        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3D_precomp is None:
            cov3D_precomp = torch.Tensor([])
        raster_settings = self.raster_settings
        return _SampleDepth.apply(points3D, means3D, opacities, scales, rotations, cov3D_precomp, raster_settings)


class _SampleDepth(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points3D, means3D, opacities, scales, rotations, cov3D_precomp, raster_settings):
        args = (
            points3D,
            means3D,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3D_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.kernel_size,
            raster_settings.image_height,
            raster_settings.image_width,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.debug,
        )

        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)
            try:
                num_rendered, num_points, camera_points, inside, geomBuffer, binningBuffer, pointBuffer, pointBinningBuffer, tileBuffer = _C.sample_rasterized_depth(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            num_rendered, num_points, camera_points, inside, geomBuffer, binningBuffer, pointBuffer, pointBinningBuffer, tileBuffer = _C.sample_rasterized_depth(*args)

        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.num_points = num_points
        ctx.save_for_backward(points3D, means3D, opacities, scales, rotations, cov3D_precomp,
                              geomBuffer, binningBuffer, pointBuffer, pointBinningBuffer, tileBuffer)
        return camera_points, inside

    @staticmethod
    def backward(ctx, grad_camera_points, grad_inside):
        num_rendered = ctx.num_rendered
        num_points = ctx.num_points
        raster_settings = ctx.raster_settings
        (points3D, means3D, opacities, scales, rotations, cov3D_precomp,
         geomBuffer, binningBuffer, pointBuffer, pointBinningBuffer, tileBuffer) = ctx.saved_tensors

        args = (
            points3D,
            means3D,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3D_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            grad_camera_points,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.kernel_size,
            raster_settings.image_height,
            raster_settings.image_width,
            raster_settings.campos,
            geomBuffer,
            binningBuffer,
            pointBuffer,
            pointBinningBuffer,
            tileBuffer,
            num_rendered,
            num_points,
            raster_settings.prefiltered,
            raster_settings.debug,
        )

        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)
            try:
                grad_opacities, grad_means3D, grad_cov3D_precomp, grad_scales, grad_rotations, grad_points3D = _C.sample_rasterized_depth_backward(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_bw.dump")
                print("\nAn error occured in backward. Writing snapshot_bw.dump for debugging.\n")
                raise ex
        else:
            grad_opacities, grad_means3D, grad_cov3D_precomp, grad_scales, grad_rotations, grad_points3D = _C.sample_rasterized_depth_backward(*args)

        grads = (
            grad_points3D,
            grad_means3D,
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_cov3D_precomp,
            None,
        )
        return grads
