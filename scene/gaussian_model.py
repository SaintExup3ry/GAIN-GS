# Copyright (C) 2023, Gaussian-Grouping
# Gaussian-Grouping research group, https://github.com/lkeab/gaussian-grouping
# All rights reserved.
#
# ------------------------------------------------------------------------
# Modified from codes in Gaussian-Splatting 
# GRAPHDECO research group, https://team.inria.fr/graphdeco

import math
import torch
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation
from scipy.spatial import KDTree
import torch.nn.functional as F

class GS_Object:
    def __init__(self, object_id=-1, num_gaussians=0, device='cuda'):
        self.confidence_score = 0.0 # Confidence score for this object
        self.object_id = object_id         # Object_id
        self.gaussian_counts = torch.zeros(num_gaussians, dtype=torch.float32, device=device)
        self.class_num =[] # ovelapped class numbers(list)
    
    @property
    def get_gs_ids(self):
        nonzero_indices = torch.nonzero(self.gaussian_counts > 0, as_tuple=False).squeeze(1)
        return set(nonzero_indices.cpu().numpy().tolist())

    def add_gaussian(self, gaussian_id):
        if isinstance(gaussian_id, torch.Tensor):
            gaussian_id = gaussian_id.item()
        self.gaussian_counts[gaussian_id] += 1.0

    def add_multiple(self, gauss_ids):
        if isinstance(gauss_ids, set):
            gauss_ids = list(gauss_ids)
        gauss_ids = torch.tensor(gauss_ids, dtype=torch.long, device=self.gaussian_counts.device)
        values = torch.ones_like(gauss_ids, dtype=torch.float32)
        self.gaussian_counts.scatter_add_(0, gauss_ids, values)


class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self, sh_degree : int):
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)

        self._semantic_dc = torch.empty(0, dtype=torch.uint16)  # semantic_feature
        self._instance_dc = torch.empty(0, dtype=torch.uint16)  # instance_feature

        self.num_semantics = 256
        self.num_semantic_classes = 256
        self.num_instances = 65536

        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.object_confidence = torch.empty(0)
        self.app_mode = 0
        self._appearance_embeddings = None
        self.setup_functions()

    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self._semantic_dc,
            self._instance_dc,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.object_confidence,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )
    
    def restore(self, model_args, training_args):
        (self.active_sh_degree, 
        self._xyz, 
        self._features_dc, 
        self._features_rest,
        self._scaling, 
        self._rotation, 
        self._opacity,
        self._semantic_dc,
        self._instance_dc,
        self.max_radii2D, 
        xyz_gradient_accum, 
        denom,
        self.object_confidence, 
        opt_dict, 
        self.spatial_lr_scale) = model_args
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_objects(self):
        # return {
        #     "semantic": self._semantic_dc,
        #     "instance": self._instance_dc,
        # }
        return self._instance_dc
    @property
    def get_semantic(self):
        return self._semantic_dc
    
    @property
    def get_instance(self):
        return self._instance_dc

    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    @property
    def get_opacity_with_3D_filter(self):
        opacity = self.opacity_activation(self._opacity)
        scales = self.get_scaling
        scales_square = torch.square(scales)
        det1 = scales_square.prod(dim=1)
        scales_after_square = scales_square + torch.square(self.filter_3D)
        det2 = scales_after_square.prod(dim=1)
        coef = torch.sqrt(det1 / det2)
        return opacity * coef[..., None]

    @property
    def get_scaling_n_opacity_with_3D_filter(self):
        opacity = self.opacity_activation(self._opacity)
        scales = self.get_scaling
        scales_square = torch.square(scales)
        det1 = scales_square.prod(dim=1)
        scales_after_square = scales_square + torch.square(self.filter_3D)
        det2 = scales_after_square.prod(dim=1)
        coef = torch.sqrt(det1 / det2)
        scales = torch.sqrt(scales_after_square)
        return scales, opacity * coef[..., None]

    @torch.no_grad()
    def compute_3D_filter(self, cameras):
        xyz = self.get_xyz
        distance = torch.ones((xyz.shape[0]), device=xyz.device) * 100000.0
        valid_points = torch.zeros((xyz.shape[0]), device=xyz.device, dtype=torch.bool)

        focal_length = 0.
        for camera in cameras:
            W, H = camera.image_width, camera.image_height
            focal_x = W / (2 * math.tan(camera.FoVx / 2.))
            focal_y = H / (2 * math.tan(camera.FoVy / 2.))

            R = torch.tensor(camera.R, device=xyz.device, dtype=torch.float32)
            T = torch.tensor(camera.T, device=xyz.device, dtype=torch.float32)
            xyz_cam = xyz @ R + T[None, :]

            valid_depth = xyz_cam[:, 2] > 0.2

            x, y, z = xyz_cam[:, 0], xyz_cam[:, 1], xyz_cam[:, 2]
            z = torch.clamp(z, min=0.001)

            x = x / z * focal_x + W / 2.0
            y = y / z * focal_y + H / 2.0

            in_screen = torch.logical_and(
                torch.logical_and(x >= -0.15 * W, x <= W * 1.15),
                torch.logical_and(y >= -0.15 * H, y <= 1.15 * H))

            valid = torch.logical_and(valid_depth, in_screen)
            distance[valid] = torch.min(distance[valid], z[valid])
            valid_points = torch.logical_or(valid_points, valid)
            if focal_length < focal_x:
                focal_length = focal_x

        distance[~valid_points] = distance[valid_points].max()
        filter_3D = distance / focal_length * (0.2 ** 0.5)
        self.filter_3D = filter_3D[..., None]

    @torch.no_grad()
    def reset_3D_filter(self):
        xyz = self.get_xyz
        self.filter_3D = torch.zeros([xyz.shape[0], 1], device=xyz.device)

    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd: BasicPointCloud, spatial_lr_scale: float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0] = fused_color
        features[:, 3:, 1:] = 0.0

        num_pts = fused_point_cloud.shape[0]

        fused_semantics = torch.zeros(
            (num_pts, 1),
            dtype=torch.int16,
            device="cuda"
        ).contiguous()

        fused_instances = torch.zeros(
            (num_pts, 1),
            dtype=torch.int32,
            device="cuda"
        ).contiguous()


        object_confidence = torch.zeros(fused_point_cloud.shape[0], device="cuda")

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = inverse_sigmoid(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))

        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        self.filter_3D = torch.zeros([self.get_xyz.shape[0], 1], device="cuda")

        self._semantic_dc = fused_semantics
        self._instance_dc = fused_instances
        self.object_confidence = object_confidence

    # ---- Decoupled appearance correction (RaDe-GS) ----
    # mode 0=NO, 1=GS (3x4 affine), 3=PGSR (3-dim scale + 3-dim bias)
    def create_app_model(self, num_cameras: int, app_mode: int) -> None:
        self.app_mode = int(app_mode)
        if self.app_mode == 0:
            self._appearance_embeddings = None
            return
        if self.app_mode == 1:  # GS: per-view 3x4 affine, init = identity
            init = torch.zeros(num_cameras, 3, 4, device="cuda")
            init[:, 0, 0] = 1.0; init[:, 1, 1] = 1.0; init[:, 2, 2] = 1.0
            self._appearance_embeddings = nn.Parameter(init.requires_grad_(True))
        elif self.app_mode == 3:  # PGSR: per-view (scale, bias), each (3,); init scale=0(→exp=1), bias=0
            init = torch.zeros(num_cameras, 2, 3, device="cuda")
            self._appearance_embeddings = nn.Parameter(init.requires_grad_(True))
        else:
            raise ValueError(f"Unsupported use_decoupled_appearance mode: {app_mode}")

    def get_appearance_embedding(self, idx: int):
        return self._appearance_embeddings[idx]

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"},
            # {'params': [self._objects_dc], 'lr': training_args.feature_lr, "name": "obj_dc"},
        ]

        self.appearance_scheduler_args = None
        if self._appearance_embeddings is not None:
            if self.app_mode == 1:  # GS: exponential decay schedule
                init_lr = getattr(training_args, 'gs_appearance_lr_init', 1e-2)
                final_lr = getattr(training_args, 'gs_appearance_lr_final', 1e-3)
                self.appearance_scheduler_args = get_expon_lr_func(
                    lr_init=init_lr,
                    lr_final=final_lr,
                    lr_delay_steps=getattr(training_args, 'gs_appearance_lr_delay_steps', 0),
                    lr_delay_mult=getattr(training_args, 'gs_appearance_lr_delay_mult', 0.0),
                    max_steps=training_args.position_lr_max_steps,
                )
                app_lr = init_lr
            else:  # PGSR: const LR
                app_lr = getattr(training_args, 'pgsr_appearance_lr', 1e-3)
            l.append({
                'params': [self._appearance_embeddings],
                'lr': app_lr,
                'name': 'appearance',
            })

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)
        
    
    def finetune_setup(self, training_args, mask3d):
        # Define a function that applies the mask to the gradients
        def mask_hook(grad):
            return grad * mask3d
        def mask_hook2(grad):
            return grad * mask3d.squeeze(-1)


        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        
        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"},
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

    def removal_setup(self, training_args, mask3d):
        mask3d = ~mask3d.bool().squeeze()

        xyz_sub = self._xyz[mask3d].detach()
        features_dc_sub = self._features_dc[mask3d].detach()
        features_rest_sub = self._features_rest[mask3d].detach()
        opacity_sub = self._opacity[mask3d].detach()
        scaling_sub = self._scaling[mask3d].detach()
        rotation_sub = self._rotation[mask3d].detach()
        semantic_dc_sub = self._semantic_dc[mask3d]
        instance_dc_sub = self._instance_dc[mask3d]
        conf_sub = self.object_confidence[mask3d]

        def set_requires_grad(tensor, requires_grad):
            return tensor.detach().clone().requires_grad_(requires_grad)

        self._xyz = nn.Parameter(set_requires_grad(xyz_sub, False))
        self._features_dc = nn.Parameter(set_requires_grad(features_dc_sub, False))
        self._features_rest = nn.Parameter(set_requires_grad(features_rest_sub, False))
        self._opacity = nn.Parameter(set_requires_grad(opacity_sub, False))
        self._scaling = nn.Parameter(set_requires_grad(scaling_sub, False))
        self._rotation = nn.Parameter(set_requires_grad(rotation_sub, False))

        self._semantic_dc = semantic_dc_sub.clone()
        self._instance_dc = instance_dc_sub.clone()
        self.object_confidence = conf_sub.clone()

    def inpaint_setup(self, training_args, mask3d):
        def initialize_new_features(features, num_new_points, mask_xyz_values, distance_threshold=0.25, max_distance_threshold=1, k=5):
            new_features = {}

            if num_new_points == 0:
                for key in features:
                    new_features[key] = torch.empty((0, *features[key].shape[1:]), device=features[key].device)
                return new_features

            remaining_xyz_values = features["xyz"]
            remaining_xyz_values_np = remaining_xyz_values.cpu().numpy()
            kdtree = KDTree(remaining_xyz_values_np)

            mask_xyz_values_np = mask_xyz_values.cpu().numpy()
            query_points = mask_xyz_values_np

            distances, indices = kdtree.query(query_points, k=k)
            selected_indices = indices

            for key, feature in features.items():
                feature_np = feature.cpu().numpy()
                if feature_np.ndim == 2:
                    neighbor_points = feature_np[selected_indices]
                elif feature_np.ndim == 3:
                    neighbor_points = feature_np[selected_indices, :, :]
                else:
                    raise ValueError(f"Unsupported feature dimension: {feature_np.ndim}")
                new_points_np = np.mean(neighbor_points, axis=1)
                new_features[key] = torch.tensor(new_points_np, device=feature.device, dtype=feature.dtype)

            return (
                new_features['xyz'],
                new_features['features_dc'],
                new_features['scaling'],
                new_features['semantic_dc'],
                new_features['instance_dc'],
                new_features['features_rest'],
                new_features['opacity'],
                new_features['rotation'],
            )

        mask3d = ~mask3d.bool().squeeze()
        mask_xyz_values = self._xyz[~mask3d]

        xyz_sub = self._xyz[mask3d].detach()
        features_dc_sub = self._features_dc[mask3d].detach()
        features_rest_sub = self._features_rest[mask3d].detach()
        opacity_sub = self._opacity[mask3d].detach()
        scaling_sub = self._scaling[mask3d].detach()
        rotation_sub = self._rotation[mask3d].detach()
        semantic_dc_sub = self._semantic_dc[mask3d]
        instance_dc_sub = self._instance_dc[mask3d]
        conf_sub = self.object_confidence[mask3d]

        sub_features = {
            'xyz': xyz_sub,
            'features_dc': features_dc_sub,
            'scaling': scaling_sub,
            'semantic_dc': semantic_dc_sub,
            'instance_dc': instance_dc_sub,
            'features_rest': features_rest_sub,
            'opacity': opacity_sub,
            'rotation': rotation_sub,
        }

        num_new_points = len(mask_xyz_values)
        with torch.no_grad():
            (
                new_xyz,
                new_features_dc,
                new_scaling,
                new_semantic_dc,
                new_instance_dc,
                new_features_rest,
                new_opacity,
                new_rotation
            ) = initialize_new_features(sub_features, num_new_points, mask_xyz_values)

        def set_requires_grad(tensor, requires_grad):
            return tensor.detach().clone().requires_grad_(requires_grad)

        self._xyz = nn.Parameter(torch.cat([set_requires_grad(xyz_sub, False), set_requires_grad(new_xyz, True)]))
        self._features_dc = nn.Parameter(torch.cat([set_requires_grad(features_dc_sub, False), set_requires_grad(new_features_dc, True)]))
        self._features_rest = nn.Parameter(torch.cat([set_requires_grad(features_rest_sub, False), set_requires_grad(new_features_rest, True)]))
        self._opacity = nn.Parameter(torch.cat([set_requires_grad(opacity_sub, False), set_requires_grad(new_opacity, True)]))
        self._scaling = nn.Parameter(torch.cat([set_requires_grad(scaling_sub, False), set_requires_grad(new_scaling, True)]))
        self._rotation = nn.Parameter(torch.cat([set_requires_grad(rotation_sub, False), set_requires_grad(new_rotation, True)]))

        self._semantic_dc = torch.cat([semantic_dc_sub.clone(), new_semantic_dc], dim=0)
        self._instance_dc = torch.cat([instance_dc_sub.clone(), new_instance_dc], dim=0)

        new_conf = torch.zeros(num_new_points, device=self._xyz.device, dtype=torch.float32)
        self.object_confidence = torch.cat([conf_sub.clone(), new_conf], dim=0)

        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"},
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        lr = None
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
            elif param_group["name"] == "appearance" and self.appearance_scheduler_args is not None:
                param_group['lr'] = self.appearance_scheduler_args(iteration)
        return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'semantic_id', 'instance_id', 'confidence']
        for i in range(self._features_dc.shape[1] * self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1] * self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        semantic_dc = self._semantic_dc.detach().cpu().numpy().reshape(-1, 1).astype(np.float32)
        instance_dc = self._instance_dc.detach().cpu().numpy().reshape(-1, 1).astype(np.float32)
        confidences = self.object_confidence.detach().cpu().numpy().reshape(-1, 1).astype(np.float32)

        dtype_full = []
        for attr in self.construct_list_of_attributes():
            dtype_full.append((attr, 'f4'))

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate(
            (xyz, normals, semantic_dc, instance_dc, confidences, f_dc, f_rest, opacities, scale, rotation),
            axis=1
        )
        for i, name in enumerate(self.construct_list_of_attributes()):
            elements[name] = attributes[:, i]
        el = PlyElement.describe(elements, 'vertex')
        ply = PlyData([el], text=False)
        ply.comments.append(f'num_semantic_classes {self.num_semantic_classes}')
        ply.comments.append(f'num_instances {self.num_instances}')
        ply.write(path)

    def reset_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def load_ply(self, path):
        plydata = PlyData.read(path)

        num_semantic_classes_from_comment = None
        num_instances_from_comment = None
        for c in getattr(plydata, "comments", []):
            if c.startswith("num_semantic_classes "):
                try:
                    num_semantic_classes_from_comment = int(c.split()[1])
                except Exception:
                    pass
            if c.startswith("num_instances "):
                try:
                    num_instances_from_comment = int(c.split()[1])
                except Exception:
                    pass

        if num_semantic_classes_from_comment is not None:
            self.num_semantic_classes = num_semantic_classes_from_comment
        if num_instances_from_comment is not None:
            self.num_instances = num_instances_from_comment

        xyz = np.stack((
            np.asarray(plydata.elements[0]["x"]),
            np.asarray(plydata.elements[0]["y"]),
            np.asarray(plydata.elements[0]["z"])
        ), axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names) == 3 * (self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key=lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key=lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        semantic_ids = np.asarray(plydata.elements[0]["semantic_id"]).astype(np.int16).reshape(-1, 1)
        instance_ids = np.asarray(plydata.elements[0]["instance_id"]).astype(np.int32).reshape(-1, 1)

        if "confidence" in [p.name for p in plydata.elements[0].properties]:
            conf = np.asarray(plydata.elements[0]["confidence"]).astype(np.float32).reshape(-1)
        else:
            conf = np.zeros((xyz.shape[0],), dtype=np.float32)
            print("Warning: confidence attribute not found in PLY. Initializing to zeros.")

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

        self._semantic_dc = torch.tensor(np.ascontiguousarray(semantic_ids), dtype=torch.int16, device="cuda").contiguous()
        self._instance_dc = torch.tensor(np.ascontiguousarray(instance_ids), dtype=torch.int32, device="cuda").contiguous()
        self.object_confidence = torch.tensor(conf, dtype=torch.float32, device="cuda")
        self.filter_3D = torch.zeros([self.get_xyz.shape[0], 1], device="cuda")
        self.active_sh_degree = self.max_sh_degree

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == "appearance":
                continue  # per-view, not per-gaussian
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self._semantic_dc = self._semantic_dc[valid_points_mask]
        self._instance_dc = self._instance_dc[valid_points_mask]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]
        self.object_confidence = self.object_confidence[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == "appearance":
                continue  # per-view, not per-gaussian
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(
        self,
        new_xyz,
        new_features_dc,
        new_features_rest,
        new_opacities,
        new_scaling,
        new_rotation,
        new_semantic_dc,
        new_instance_dc,
        new_confidence
    ):
        d = {
            "xyz": new_xyz,
            "f_dc": new_features_dc,
            "f_rest": new_features_rest,
            "opacity": new_opacities,
            "scaling": new_scaling,
            "rotation": new_rotation
        }

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self._semantic_dc = torch.cat((self._semantic_dc.clone(), new_semantic_dc), dim=0).contiguous()
        self._instance_dc = torch.cat((self._instance_dc.clone(), new_instance_dc), dim=0).contiguous()
        self.object_confidence = torch.cat((self.object_confidence.clone(), new_confidence.view(-1)), dim=0).contiguous()

        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2, extra_mask=None):
        n_init_points = self.get_xyz.shape[0]
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values > self.percent_dense * scene_extent
        )
        if extra_mask is not None:
            selected_pts_mask &= extra_mask

        stds = self.get_scaling[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N, 1, 1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N, 1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N, 1, 1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N, 1)

        new_semantic_dc = self._semantic_dc[selected_pts_mask].repeat(N, 1)
        new_instance_dc = self._instance_dc[selected_pts_mask].repeat(N, 1)
        new_confidence = self.object_confidence[selected_pts_mask].repeat(N, 1)

        self.densification_postfix(
            new_xyz,
            new_features_dc,
            new_features_rest,
            new_opacity,
            new_scaling,
            new_rotation,
            new_semantic_dc,
            new_instance_dc,
            new_confidence
        )

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=torch.bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent, extra_mask=None):
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values <= self.percent_dense * scene_extent
        )
        if extra_mask is not None:
            selected_pts_mask &= extra_mask

        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rs = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]

        new_semantic_dc = self._semantic_dc[selected_pts_mask]
        new_instance_dc = self._instance_dc[selected_pts_mask]
        new_confidence = self.object_confidence[selected_pts_mask]

        self.densification_postfix(
            new_xyz,
            new_features_dc,
            new_features_rs,
            new_opacities,
            new_scaling,
            new_rotation,
            new_semantic_dc,
            new_instance_dc,
            new_confidence
        )

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size, need_extra=False, opacity_threshold_high=1.0, opacity_threshold_low=0.0):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        semantic_ids = self._semantic_dc.squeeze(1)
        fg_mask = (semantic_ids != 0)

        if need_extra:
            self.densify_and_clone(grads, max_grad, extent, extra_mask=fg_mask)
        else:
            self.densify_and_clone(grads, max_grad, extent)

        semantic_ids = self._semantic_dc.squeeze(1)
        fg_mask = (semantic_ids != 0)

        if need_extra:
            self.densify_and_split(grads, max_grad, extent, extra_mask=fg_mask)
        else:
            self.densify_and_split(grads, max_grad, extent)

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)

        semantic_ids = self._semantic_dc.squeeze(1)
        bg_mask = (semantic_ids == 0)
        fg_mask = (semantic_ids != 0)

        if need_extra:
            opacity_vals = self.opacity_activation(self._opacity).squeeze()
            opacity_mask = opacity_vals > opacity_threshold_low
            opacity_mask &= opacity_vals < opacity_threshold_high
            prune_mask = bg_mask & (prune_mask | opacity_mask)

        assert prune_mask.dtype == torch.bool
        assert prune_mask.shape[0] == self._xyz.shape[0]
        assert prune_mask.device == self._xyz.device

        self.prune_points(prune_mask)
        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter,:2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1

    def make_subset(self, mask):
        sub = GaussianModel(sh_degree=self.max_sh_degree)

        def V(t):
            if t is None or t.numel() == 0:
                return t
            return t[mask].contiguous().to(dtype=torch.float32, device=t.device)

        sub._xyz = V(self._xyz)
        sub._features_dc = V(self._features_dc)
        sub._features_rest = V(self._features_rest)
        sub._scaling = V(self._scaling)
        sub._rotation = V(self._rotation)
        sub._opacity = V(self._opacity)

        sub._semantic_dc = self._semantic_dc[mask].contiguous().to(device=self._xyz.device)
        sub._instance_dc = self._instance_dc[mask].contiguous().to(device=self._xyz.device)

        sub.max_radii2D = V(self.max_radii2D)
        sub.xyz_gradient_accum = V(self.xyz_gradient_accum)
        sub.denom = V(self.denom)
        sub.object_confidence = self.object_confidence[mask].contiguous().to(device=self._xyz.device)

        sub.active_sh_degree = self.active_sh_degree
        sub.max_sh_degree = self.max_sh_degree
        sub.scaling_activation = self.scaling_activation
        sub.rotation_activation = self.rotation_activation
        sub.opacity_activation = self.opacity_activation
        sub.covariance_activation = self.covariance_activation
        sub.num_semantic_classes = self.num_semantic_classes
        sub.num_instances = self.num_instances
        sub.optimizer = None
        return sub


    @torch.no_grad()
    def adjust_id(self, ids_map, instance_map, confidence: int = 0):
        N = self._xyz.shape[0]
        K = int(self.num_instances) if getattr(self, "num_instances", 0) > 0 else 65536

        ids = ids_map.to(torch.long).reshape(-1)
        labels = instance_map.to(torch.long).reshape(-1)

        valid = (ids >= 0) & (ids < N) & (labels >= 0) & (labels < K)
        if not valid.any():
            return

        ids = ids[valid]
        labels = labels[valid]

        uniq_ids, inv = ids.unique(return_inverse=True)
        counts = torch.zeros((uniq_ids.numel(), K), dtype=torch.int32, device=ids.device)
        counts.index_add_(0, inv, F.one_hot(labels, num_classes=K).to(torch.int32))

        winners = counts.argmax(dim=1).to(torch.int32)
        self.allocate_instance(uniq_ids, winners, confidence)


    @torch.no_grad()
    def adjust_id_masked(self, logit: torch.Tensor, ids_map: torch.Tensor, obj_mask: torch.Tensor, confidence: int = 0):
        """
        Assign the most dominant predicted object ID (within a binary mask)
        to the Gaussians corresponding to that region.

        Args:
            logit: (256, H, W) tensor, segmentation logits
            ids_map: (H, W) tensor, Gaussian IDs for each pixel
            obj_mask: (H, W) binary tensor (0 or 1), region of interest
        """
        if obj_mask.sum() == 0:
            return  # nothing to do

        N = self._xyz.shape[0]
        K = int(self.num_objects) if getattr(self, "num_objects", 0) > 0 else 256

        # Get predicted segmentation map
        pred = logit.argmax(dim=0)  # (H, W)

        # Extract IDs inside the mask
        ids_masked = ids_map[obj_mask.bool()]
        pred_masked = pred[obj_mask.bool()]

        # Filter valid Gaussian IDs
        valid = (ids_masked >= 0) & (ids_masked < N)
        if not valid.any():
            return

        ids_masked = ids_masked[valid]
        pred_masked = pred_masked[valid]

        # Find the most frequent predicted object ID inside the mask
        unique_objs, counts = pred_masked.unique(return_counts=True)
        dominant_obj = unique_objs[counts.argmax()]  # single integer tensor

        # Update Gaussian object assignments for corresponding IDs
        uniq_ids = ids_masked.unique()
        self.allocate_instance(uniq_ids, dominant_obj, confidence)

        obj_ids_now = self._instance_dc[uniq_ids, 0]
        conf_now = self.object_confidence[uniq_ids]
        reset_mask = (obj_ids_now == dominant_obj.to(torch.uint8)) & (conf_now < confidence)
        if reset_mask.any():
            ids_to_reset = uniq_ids[reset_mask]
            self._instance_dc[ids_to_reset, 0] = 0  # obj_id = 0
            self.object_confidence[ids_to_reset] = 0.0

    @torch.no_grad()
    def allocate_instance(self, ids_map: torch.Tensor, instance_map: torch.Tensor, confidence: int = 0):
        new_instance_dc = self._instance_dc.clone()

        if instance_map.ndim == 0 or instance_map.numel() == 1:
            instance_map = torch.full_like(ids_map, int(instance_map.item()), dtype=torch.long)
        else:
            instance_map = instance_map.to(torch.long).reshape(-1)

        mask = self.object_confidence[ids_map] < confidence
        new_instance_dc[ids_map[mask], 0] = instance_map[mask].to(torch.int32)
        self.object_confidence[ids_map[mask]] = confidence

        self._instance_dc = new_instance_dc

    @torch.no_grad()
    def assign_object_to_gaussians(self, object_id: int, gaussian_id_tensor, confidence: int = 0, merge_threshold: float = 0.3):
        """
        Assign a single object_id (b) to all Gaussians in gaussian_id_set.

        - If many Gaussians in gaussian_id_set already share a non-zero existing object_id (a),
        treat it as a merge case: assign those Gaussians (and the rest) to 'a' instead of 'b'.
        Return that dominant object_id (a).

        - Otherwise, assign the new object_id (b) normally and return b.

        Args:
            object_id (int): proposed object ID (b)
            gaussian_id_set: Iterable[int] or 1D tensor with global Gaussian IDs
            confidence (float/int): confidence score to write
        Returns:
            int: final assigned object_id (either the dominant one a, or b)
        """

        ids = gaussian_id_tensor.to(device=self._xyz.device, dtype=torch.long).reshape(-1)
        if ids.numel() == 0:
            return object_id

        # Clamp to valid range and drop invalids
        N = self._xyz.shape[0]
        valid = (ids >= 0) & (ids < N)
        if not valid.any():
            return object_id
        ids = ids[valid]

        # ------------------------------------------------------------
        # 1. Check what object IDs are already assigned to these Gaussians
        # ------------------------------------------------------------
        existing_obj_ids = self._instance_dc[ids, 0]  # uint8 tensor
        unique_ids, counts = existing_obj_ids.unique(return_counts=True)
        # Ignore background(0)
        nonzero_mask = unique_ids != 0
        unique_ids = unique_ids[nonzero_mask]
        counts = counts[nonzero_mask]

        # ------------------------------------------------------------
        # 2. Decide whether to merge or assign new
        # ------------------------------------------------------------
        if len(unique_ids) > 0:
            # Find the dominant object (a)
            dominant_id = unique_ids[counts.argmax()].item()
            # If dominant object covers significant portion (>30%)
            ratio = counts.max().item() / len(ids)
            if ratio > merge_threshold:
                # merge to existing dominant object a
                final_object_id = dominant_id
            else:
                # still treat as new object b
                final_object_id = object_id
        else:
            # all zero (background) → assign as new object
            final_object_id = object_id

        # ------------------------------------------------------------
        # 3. Perform assignment using the final object_id
        # ------------------------------------------------------------
        obj_t = torch.tensor([final_object_id], device=ids.device, dtype=torch.long)
        self.allocate_instance(ids, obj_t, confidence=confidence)

        # return the final object_id used for assignment
        return final_object_id


    @torch.no_grad()
    def finalize_object_assignments(self, objects_list,
                                    threshold_fn=None, remove_empty: bool = True, view_dependent: bool = True, quantile: float = 0.9, merge_threshold: float = 0.3):
        """
        For each GS_Object in objects_list (tensor version):
        1) Optionally reduce gaussian_counts using threshold_fn(len(count_tensor)) → thr,
        keeping IDs with count/max_count >= thr.
        2) Assign object_id to surviving Gaussian IDs (via confidence-gated overwrite).
        3) Optionally remove objects with empty sets.
        Returns: (kept_objects, removed_objects)
        """

        def compute_mean_confidence(count_tensor, normalize_by=None):
            if count_tensor.numel() == 0 or not torch.any(count_tensor > 0):
                return 0.0
            mean_val = torch.mean(count_tensor[count_tensor > 0]).item()
            if normalize_by:
                mean_val /= max(normalize_by, 1e-6)
            return float(mean_val)

        kept, removed = [], []

        for gs_object in list(objects_list):
            count_tensor = gs_object.gaussian_counts  # torch.Tensor [num_gaussians]
            if count_tensor.numel() == 0 or not torch.any(count_tensor > 0):
                if remove_empty:
                    removed.append(gs_object)
                else:
                    kept.append(gs_object)
                continue

            max_count = torch.quantile(count_tensor[count_tensor > 0].float(), quantile).item()  # was np.percentile(...,99)
            num_gaussians = torch.count_nonzero(count_tensor).item()

            if threshold_fn is None:
                mask = count_tensor > 0
            else:
                if view_dependent:
                    # Same nonlinear scaling as before
                    k = 0.2
                    mean_class = sum(gs_object.class_num) / len(gs_object.class_num)
                    thr = min(
                        0.2 + (0.35 - 0.2) *
                        ((np.exp(k * (mean_class / 2)) - 1) / (np.exp(k) - 1)),
                        0.9
                    )
                else:
                    thr = float(threshold_fn(num_gaussians))

                mask = (count_tensor / max_count) >= thr

            gaussian_id_tensor = torch.nonzero(mask, as_tuple=True)[0]
            if gaussian_id_tensor.numel() == 0:
                if remove_empty:
                    removed.append(gs_object)
                else:
                    kept.append(gs_object)
                continue
            # === Changed line: use masked count_tensor ===
            masked_counts = count_tensor[mask]
            confidence = compute_mean_confidence(masked_counts, normalize_by=max_count)
            ret = self.assign_object_to_gaussians(gs_object.object_id, gaussian_id_tensor, confidence=confidence, merge_threshold=merge_threshold)

            if ret != gs_object.object_id:
                print(f"GS_Object ID {gs_object.object_id} merged to existing object ID {ret}.")
                gs_object.object_id = ret
                if remove_empty:
                    removed.append(gs_object)
                else:
                    kept.append(gs_object)
            else:
                kept.append(gs_object)

        if remove_empty:
            objects_list[:] = kept

        return kept, removed

    @torch.no_grad()
    def reset_instance_ids(self):
        """Set all instance_ids and object_confidence to 0."""
        self._instance_dc.zero_()
        self.object_confidence.zero_()
        print(f"[INSTANCE] Reset {self._instance_dc.shape[0]} instance_ids to 0.")

    @torch.no_grad()
    def assign_semantic_to_gaussians(self, semantic_id, gaussian_id_tensor, confidence=0, merge_threshold=0.3):
        """Assign semantic_id to Gaussians (writes to _semantic_dc instead of _instance_dc)."""
        ids_map = gaussian_id_tensor.long()
        instance_map = torch.tensor(semantic_id, device=ids_map.device)

        new_semantic_dc = self._semantic_dc.clone()
        if instance_map.ndim == 0 or instance_map.numel() == 1:
            instance_map = torch.full_like(ids_map, int(instance_map.item()), dtype=torch.long)
        else:
            instance_map = instance_map.to(torch.long).reshape(-1)

        mask = self.object_confidence[ids_map] < confidence
        new_semantic_dc[ids_map[mask], 0] = instance_map[mask].to(torch.int16)
        self._semantic_dc = new_semantic_dc
        return semantic_id

    @torch.no_grad()
    def finalize_semantic_assignments(self, objects_list,
                                     threshold_fn=None, remove_empty=True, view_dependent=False, quantile=0.9, merge_threshold=0.3):
        """Same as finalize_object_assignments but writes to _semantic_dc."""
        def compute_mean_confidence(count_tensor, normalize_by=None):
            if count_tensor.numel() == 0 or not torch.any(count_tensor > 0):
                return 0.0
            mean_val = torch.mean(count_tensor[count_tensor > 0]).item()
            if normalize_by:
                mean_val /= max(normalize_by, 1e-6)
            return float(mean_val)

        kept, removed = [], []
        for gs_object in list(objects_list):
            count_tensor = gs_object.gaussian_counts
            if count_tensor.numel() == 0 or not torch.any(count_tensor > 0):
                if remove_empty:
                    removed.append(gs_object)
                else:
                    kept.append(gs_object)
                continue

            max_count = torch.quantile(count_tensor[count_tensor > 0].float(), quantile).item()
            num_gaussians = torch.count_nonzero(count_tensor).item()

            if threshold_fn is None:
                mask = count_tensor > 0
            else:
                thr = float(threshold_fn(num_gaussians))
                mask = (count_tensor / max_count) >= thr

            gaussian_id_tensor = torch.nonzero(mask, as_tuple=True)[0]
            if gaussian_id_tensor.numel() == 0:
                if remove_empty:
                    removed.append(gs_object)
                else:
                    kept.append(gs_object)
                continue

            masked_counts = count_tensor[mask]
            confidence = compute_mean_confidence(masked_counts, normalize_by=max_count)
            self.assign_semantic_to_gaussians(gs_object.object_id, gaussian_id_tensor, confidence=confidence)
            kept.append(gs_object)

        if remove_empty:
            objects_list[:] = kept
        return kept, removed
