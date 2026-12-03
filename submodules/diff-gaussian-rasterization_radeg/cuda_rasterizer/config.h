/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#ifndef CUDA_RASTERIZER_CONFIG_H_INCLUDED
#define CUDA_RASTERIZER_CONFIG_H_INCLUDED

#define NUM_CHANNELS 3 // Default 3, RGB
#define NUM_OBJECTS 1 // Default 1, identity encoding
#define BLOCK_X 16
#define BLOCK_Y 16

// Added for RaDe-GS sample_depth kernels (sample_forward.cu / sample_backward.cu).
#ifndef BLOCK_SIZE
#define BLOCK_SIZE (BLOCK_X * BLOCK_Y)
#endif
#ifndef NUM_WARPS
#define NUM_WARPS (BLOCK_SIZE / 32)
#endif
#ifndef SAMPLE_BATCH_SIZE
#define SAMPLE_BATCH_SIZE 2
#endif
#ifndef NEAR_PLANE
#define NEAR_PLANE 0.2f
#endif
#ifndef FAR_PLANE
#define FAR_PLANE 100.f
#endif
#ifndef NORMALIZE_EPS
#define NORMALIZE_EPS 1.0E-12F
#endif

#endif