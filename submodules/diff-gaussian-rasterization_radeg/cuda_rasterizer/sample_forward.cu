#include "auxiliary.h"
#include "sample_forward.h"
#include <cmath>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// Perform initial steps for each Gaussian prior to rasterization.
// adopted from https://github.com/autonomousvision/gaussian-opacity-fields/blob/5245b20e5d11acd6d1ff5af4b890dc2bedd99693/submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu
__global__ void preprocessPointsSampleCUDA(
    int P,
    const float* points3D,
    const float* viewmatrix,
    const float* projmatrix,
    const glm::vec3* cam_pos,
    const int W, int H,
    const float tan_fovx, float tan_fovy,
    const float focal_x, float focal_y,
    float2* points2D,
    float* depths,
    const dim3 grid,
    uint32_t* tiles_touched,
    bool prefiltered) {
    auto idx = cg::this_grid().thread_rank();
    if (idx >= P)
        return;

    // Initialize radius and touched tiles to 0. If this isn't changed,
    // this Gaussian will not be processed further.
    tiles_touched[idx] = 0;

    // Perform near culling, quit if outside.
    const float3 p_orig = {points3D[3 * idx], points3D[3 * idx + 1], points3D[3 * idx + 2]};
    float3 p_view;
    if (!in_frustum(p_orig, viewmatrix, projmatrix, prefiltered, p_view))
        return;

    // Transform point by projecting
    float4 p_hom  = transformPoint4x4(p_orig, projmatrix);
    float p_w     = 1.0f / (p_hom.w + 0.0000001f);
    float3 p_proj = {p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w};

    float2 point_image = {ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H)};

    // If the point is outside the image, quit.
    if (point_image.x < 0 || point_image.x > W - 1 || point_image.y < 0 || point_image.y > H - 1)
        return;

    // Store some useful helper data for the next steps.
    depths[idx]        = norm3df(p_view.x, p_view.y, p_view.z);
    points2D[idx]      = point_image;
    tiles_touched[idx] = 1;
}

// Main rasterization method. Collaboratively works on one tile per
// block, each thread treats one pixel. Alternates between fetching
// and rasterizing data.
template <uint32_t CHANNELS, int SAMPLES_PRE_ROUND>
__global__ void __launch_bounds__(BLOCK_X* BLOCK_Y)
    integrateSampleCUDA(
        const uint2* __restrict__ gaussian_ranges,
        const uint2* __restrict__ point_ranges,
        const uint32_t* __restrict__ gaussian_list,
        const uint32_t* __restrict__ point_list,
        int W, int H,
        float focal_x, float focal_y,
        const float2* __restrict__ points2D,
        const float2* __restrict__ gaussians2D,
        const float* __restrict__ features,
        const float4* __restrict__ ray_planes,
        const float* __restrict__ point_depths,
        const float4* __restrict__ conic_opacity,
        const float* __restrict__ bg_color,
        float* __restrict__ out_color,
        float* __restrict__ out_alpha,
        bool* __restrict__ inside) {
    auto block                 = cg::this_thread_block();
    uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;

    // Load start/end range of IDs to process in bit sorted list.
    const uint2 range = gaussian_ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
    const int rounds  = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);

    constexpr int BLOCK_SAMPLES_PRE_ROUND = BLOCK_SIZE * SAMPLES_PRE_ROUND;
    uint2 p_range                         = point_ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
    const int p_rounds                    = ((p_range.y - p_range.x + BLOCK_SAMPLES_PRE_ROUND - 1) / BLOCK_SAMPLES_PRE_ROUND);
    int p_toDo                            = p_range.y - p_range.x;

    // Allocate storage for batches of collectively fetched data.
    __shared__ float2 collected_xy[BLOCK_SIZE];
    __shared__ float4 collected_conic_opacity[BLOCK_SIZE];
    __shared__ float4 collected_ray_planes[BLOCK_SIZE];
    for (int p_round = 0; p_round < p_rounds; p_round++, p_toDo -= BLOCK_SAMPLES_PRE_ROUND) {
        bool done[SAMPLES_PRE_ROUND]    = {false};
        float weight[SAMPLES_PRE_ROUND] = {0.f};
        float T[SAMPLES_PRE_ROUND];
        uint32_t point_idx[SAMPLES_PRE_ROUND];
        float2 point_xy[SAMPLES_PRE_ROUND];
        float point_depth[SAMPLES_PRE_ROUND];
        int point_done      = 0;
        int point_num_round = 0;
#pragma unroll
        for (int i = 0; i < SAMPLES_PRE_ROUND; i++) {
            int progress = (p_round * SAMPLES_PRE_ROUND + i) * BLOCK_SIZE + block.thread_rank();
            if (p_range.x + progress < p_range.y) {
                T[i]           = 1.f;
                int pid        = point_list[p_range.x + progress];
                point_idx[i]   = pid;
                point_xy[i]    = points2D[pid];
                point_depth[i] = point_depths[pid];
                point_num_round++;
            }
        }
        bool all_done = point_num_round == 0;
        int toDo      = range.y - range.x;
        for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE) {
            // End if entire block votes that it is done rasterizing
            int num_done = __syncthreads_count(all_done);
            if (num_done == BLOCK_SIZE)
                break;
            // Collectively fetch per-Gaussian data from global to shared
            int progress = i * BLOCK_SIZE + block.thread_rank();
            if (range.x + progress < range.y) {
                int coll_id                                  = gaussian_list[range.x + progress];
                collected_xy[block.thread_rank()]            = gaussians2D[coll_id];
                collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
                collected_ray_planes[block.thread_rank()]    = ray_planes[coll_id];
            }
            block.sync();

            // Iterate over current batch
            for (int j = 0; !all_done && j < min(BLOCK_SIZE, toDo); j++) {
                float2 xy    = collected_xy[j];
                float4 con_o = collected_conic_opacity[j];
                for (int p = 0; p < point_num_round; p++) {
                    if (done[p])
                        continue;
                    float2 d    = {xy.x - point_xy[p].x, xy.y - point_xy[p].y};
                    float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
                    if (power > 0.0f) {
                        continue;
                    }

                    // Eq. (2) from 3D Gaussian splatting paper.
                    // Obtain alpha by multiplying with Gaussian opacity
                    // and its exponential falloff from mean.
                    // Avoid numerical instabilities (see paper appendix).
                    float4 ray_plane = collected_ray_planes[j];
                    float t          = ray_plane.x * d.x + ray_plane.y * d.y + ray_plane.z;
                    float alpha      = fminf(0.99f, con_o.w * expf(power));
                    if (point_depth[p] < t) {
                        float delta_u = (t - point_depth[p]) * ray_plane.w;
                        float power   = -0.5f * (delta_u * delta_u);
                        alpha *= ray_plane.w > 0 ? expf(power) : 0.f;
                    }
                    if (alpha < 1.0f / 255.0f)
                        continue;
                    float test_T = T[p] * (1.f - alpha);
                    if (test_T < 0.0001f) {
                        done[p] = true;
                        point_done++;
                        all_done = point_done == point_num_round;
                        continue;
                    }

                    const float aT = alpha * T[p];
                    weight[p] += aT;
                    T[p] = test_T;
                }
            }
        }
        for (int i = 0; i < point_num_round; i++) {
            out_alpha[point_idx[i]] = weight[i];
            inside[point_idx[i]]    = true;
        }
    }
}

template <int SAMPLES_PRE_ROUND>
__global__ void __launch_bounds__(BLOCK_X* BLOCK_Y)
    sampleDepthSampleCUDA(
        const uint2* __restrict__ gaussian_ranges,
        const uint2* __restrict__ point_ranges,
        const uint32_t* __restrict__ gaussian_list,
        const uint32_t* __restrict__ point_list,
        int W, int H,
        float focal_x, float focal_y,
        const float2* __restrict__ points2D,
        const float2* __restrict__ gaussians2D,
        const float4* __restrict__ ray_planes,
        const float4* __restrict__ conic_opacity,
        uint32_t* __restrict__ n_contrib,
        float* __restrict__ accum_depth,
        float* __restrict__ final_T,
        float3* __restrict__ output,
        bool* __restrict__ inside_output) {
    auto block                 = cg::this_thread_block();
    uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;

    // Load start/end range of IDs to process in bit sorted list.
    const uint2 range = gaussian_ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
    const int rounds  = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);

    constexpr int BLOCK_SAMPLES_PRE_ROUND = BLOCK_SIZE * SAMPLES_PRE_ROUND;
    uint2 p_range                         = point_ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
    const int p_rounds                    = ((p_range.y - p_range.x + BLOCK_SAMPLES_PRE_ROUND - 1) / BLOCK_SAMPLES_PRE_ROUND);
    int p_toDo                            = p_range.y - p_range.x;

    __shared__ float2 collected_xy[BLOCK_SIZE];
    __shared__ float4 collected_conic_opacity[BLOCK_SIZE];
    __shared__ float3 collected_ray_planes[BLOCK_SIZE];

    for (int p_round = 0; p_round < p_rounds; p_round++, p_toDo -= BLOCK_SAMPLES_PRE_ROUND) {
        bool done[SAMPLES_PRE_ROUND]   = {false};
        float Depth[SAMPLES_PRE_ROUND] = {0.f};
        float T[SAMPLES_PRE_ROUND];
        uint32_t point_idx[SAMPLES_PRE_ROUND];
        float2 point_xy[SAMPLES_PRE_ROUND];
        uint32_t last_contributor[SAMPLES_PRE_ROUND] = {0};
        uint32_t contributor                         = 0;
        int point_done                               = 0;
        int point_num_round                          = 0;
#pragma unroll
        for (int p = 0; p < SAMPLES_PRE_ROUND; p++) {
            int progress = (p_round * SAMPLES_PRE_ROUND + p) * BLOCK_SIZE + block.thread_rank();
            if (p_range.x + progress < p_range.y) {
                T[p]         = 1.f;
                int pid      = point_list[p_range.x + progress];
                point_idx[p] = pid;
                point_xy[p]  = points2D[pid];
                point_num_round++;
            }
        }
        bool all_done = point_num_round == 0;
        int toDo      = range.y - range.x;
        for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE) {
            // End if entire block votes that it is done rasterizing
            int num_done = __syncthreads_count(all_done);
            if (num_done == BLOCK_SIZE)
                break;
            // Collectively fetch per-Gaussian data from global to shared
            int progress = i * BLOCK_SIZE + block.thread_rank();
            if (range.x + progress < range.y) {
                int coll_id                                  = gaussian_list[range.x + progress];
                collected_xy[block.thread_rank()]            = gaussians2D[coll_id];
                collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
                float4 ray_plane                             = ray_planes[coll_id];
                collected_ray_planes[block.thread_rank()]    = {ray_plane.x, ray_plane.y, ray_plane.z};
            }
            block.sync();

            // Iterate over current batch
            for (int j = 0; !all_done && j < min(BLOCK_SIZE, toDo); j++) {
                contributor++;
                float2 xy        = collected_xy[j];
                float4 con_o     = collected_conic_opacity[j];
                float3 ray_plane = collected_ray_planes[j];
                for (int p = 0; p < point_num_round; p++) {
                    if (done[p])
                        continue;
                    float2 d    = {xy.x - point_xy[p].x, xy.y - point_xy[p].y};
                    float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
                    if (power > 0.0f) {
                        continue;
                    }

                    // Eq. (2) from 3D Gaussian splatting paper.
                    // Obtain alpha by multiplying with Gaussian opacity
                    // and its exponential falloff from mean.
                    // Avoid numerical instabilities (see paper appendix).
                    float alpha = fminf(0.99f, con_o.w * expf(power));
                    if (alpha < 1.0f / 255.0f)
                        continue;
                    float test_T = T[p] * (1.f - alpha);
                    if (test_T < 0.0001f) {
                        done[p] = true;
                        point_done++;
                        all_done = point_done == point_num_round;
                        continue;
                    }

                    const float aT = alpha * T[p];
                    float t        = ray_plane.x * d.x + ray_plane.y * d.y + ray_plane.z;
                    Depth[p] += t * aT;
                    T[p]                = test_T;
                    last_contributor[p] = contributor;
                }
            }
        }
        for (int p = 0; p < point_num_round; p++) {
            float2 pixnf                = {(point_xy[p].x - static_cast<float>(W - 1) / 2.f) / focal_x,
                                           (point_xy[p].y - static_cast<float>(H - 1) / 2.f) / focal_y};
            const float rln             = rnorm3df(pixnf.x, pixnf.y, 1.f);
            float depth                 = Depth[p] * rln / fmaxf(1.f - T[p], 1e-7f);
            output[point_idx[p]]        = {pixnf.x * depth, pixnf.y * depth, depth};
            accum_depth[point_idx[p]]   = Depth[p];
            final_T[point_idx[p]]       = T[p];
            n_contrib[point_idx[p]]     = last_contributor[p];
            inside_output[point_idx[p]] = true;
            // inside_output[point_idx[i]] = T[i] < 1.f;
        }
    }
}

void SAMPLE_FORWARD::preprocess_points(
    int PN,
    const float* points3D,
    const float* viewmatrix,
    const float* projmatrix,
    const glm::vec3* cam_pos,
    const int W, int H,
    const float focal_x, float focal_y,
    const float tan_fovx, float tan_fovy,
    float2* points2D,
    float* depths,
    const dim3 grid,
    uint32_t* tiles_touched,
    bool prefiltered) {
    preprocessPointsSampleCUDA<<<(PN + 255) / 256, 256>>>(
        PN,
        points3D,
        viewmatrix,
        projmatrix,
        cam_pos,
        W, H,
        tan_fovx, tan_fovy,
        focal_x, focal_y,
        points2D,
        depths,
        grid,
        tiles_touched,
        prefiltered);
}

void SAMPLE_FORWARD::integrate(
    const dim3 grid, dim3 block,
    const uint2* gaussian_ranges,
    const uint2* point_ranges,
    const uint32_t* gaussian_list,
    const uint32_t* point_list,
    int W, int H,
    float focal_x, float focal_y,
    const float2* points2D,
    const float2* gaussians2D,
    const float* colors,
    const float4* ray_planes,
    const float* point_depths,
    const float4* conic_opacity,
    const float* bg_color,
    float* out_color,
    float* out_alpha,
    bool* inside) {
    integrateSampleCUDA<NUM_CHANNELS, SAMPLE_BATCH_SIZE><<<grid, block>>>(
        gaussian_ranges,
        point_ranges,
        gaussian_list,
        point_list,
        W, H,
        focal_x, focal_y,
        points2D,
        gaussians2D,
        colors,
        ray_planes,
        point_depths,
        conic_opacity,
        bg_color,
        out_color,
        out_alpha,
        inside);
}

void SAMPLE_FORWARD::sampleDepth(
    const dim3 grid, dim3 block,
    const uint2* gaussian_ranges,
    const uint2* point_ranges,
    const uint32_t* gaussian_list,
    const uint32_t* point_list,
    int W, int H,
    float focal_x, float focal_y,
    const float2* points2D,
    const float2* gaussians2D,
    const float4* ray_planes,
    const float4* conic_opacity,
    uint32_t* n_contrib,
    float* accum_depth,
    float* final_T,
    float3* output,
    bool* inside) {
    sampleDepthSampleCUDA<SAMPLE_BATCH_SIZE><<<grid, block>>>(
        gaussian_ranges,
        point_ranges,
        gaussian_list,
        point_list,
        W, H,
        focal_x, focal_y,
        points2D,
        gaussians2D,
        ray_planes,
        conic_opacity,
        n_contrib,
        accum_depth,
        final_T,
        output,
        inside);
}

// ============================================================================
// RaDe-GS style Gaussian preprocess for sampleDepth path.
// Ported from RaDe-GS render_forward.cu: produces float4 ray_planes + float4
// normals (with tc/rsigmat fields) that SAMPLE_FORWARD::sampleDepth expects.
// ============================================================================

__device__ __forceinline__ bool sg_computeCov2D(
    const float3& mean, float focal_x, float focal_y, float tan_fovx, float tan_fovy,
    float kernel_size, const float* cov3D, const float* viewmatrix,
    float* cov2D, float4* normal, float4* ray_plane, float& coef,
    const glm::vec3* scale, const float4* rotation, const float mod)
{
    float3 t = transformPoint4x3(mean, viewmatrix);
    const float tc = norm3df(t.x, t.y, t.z);

    const float limx = 1.3f * tan_fovx;
    const float limy = 1.3f * tan_fovy;
    float txtz = t.x / t.z;
    float tytz = t.y / t.z;
    t.x = fminf(limx, fmaxf(-limx, txtz)) * t.z;
    t.y = fminf(limy, fmaxf(-limy, tytz)) * t.z;
    txtz = t.x / t.z;
    tytz = t.y / t.z;

    glm::mat3 J = glm::mat3(
        focal_x / t.z, 0.f, -(focal_x * t.x) / (t.z * t.z),
        0.f, focal_y / t.z, -(focal_y * t.y) / (t.z * t.z),
        0.f, 0.f, 0.f);
    glm::mat3 W = glm::mat3(
        viewmatrix[0], viewmatrix[4], viewmatrix[8],
        viewmatrix[1], viewmatrix[5], viewmatrix[9],
        viewmatrix[2], viewmatrix[6], viewmatrix[10]);
    glm::mat3 T = W * J;

    glm::mat3 cov;
    glm::mat3 cov_cam_inv;
    bool well_conditioned;

    auto find_min_from_triple = [](auto v_list) -> unsigned int {
        int bigger_id = int(v_list[0] < v_list[1]);
        int idx[2] = {(bigger_id + 1) % 3, (bigger_id + 2) % 3};
        return idx[int(v_list[idx[0]] > v_list[idx[1]])];
    };

    if (scale) {
        glm::mat3 S = glm::mat3(1.0f), S_inv = glm::mat3(1.0f);
        const float sl[3] = {mod * scale->x, mod * scale->y, mod * scale->z};
        S[0][0] = sl[0]; S[1][1] = sl[1]; S[2][2] = sl[2];
        S_inv[0][0] = 1.f / sl[0]; S_inv[1][1] = 1.f / sl[1]; S_inv[2][2] = 1.f / sl[2];
        unsigned int min_id = find_min_from_triple(sl);
        well_conditioned = sl[min_id] > 1E-7;

        float4 rot = *rotation;
        float r = rot.x, x = rot.y, y = rot.z, z = rot.w;
        glm::mat3 R = glm::mat3(
            1.f - 2.f * (y*y + z*z), 2.f * (x*y - r*z), 2.f * (x*z + r*y),
            2.f * (x*y + r*z), 1.f - 2.f * (x*x + z*z), 2.f * (y*z - r*x),
            2.f * (x*z - r*y), 2.f * (y*z + r*x), 1.f - 2.f * (x*x + y*y));
        glm::mat3 M = S * R * T;
        cov = glm::transpose(M) * M;
        if (well_conditioned) {
            glm::mat3 M_inv = S_inv * R * W;
            cov_cam_inv = glm::transpose(M_inv) * M_inv;
        } else {
            glm::vec3 rvec = {R[0][min_id], R[1][min_id], R[2][min_id]};
            glm::vec3 Mi = rvec * W;
            cov_cam_inv = glm::outerProduct(Mi, Mi);
        }
    } else {
        glm::mat3 Vrk = glm::mat3(
            cov3D[0], cov3D[1], cov3D[2],
            cov3D[1], cov3D[3], cov3D[4],
            cov3D[2], cov3D[4], cov3D[5]);
        cov = glm::transpose(T) * glm::transpose(Vrk) * T;

        glm::mat3 Vrk_evec; glm::vec3 Vrk_eval;
        glm_modification::findEigenvaluesSymReal(Vrk, Vrk_eval, Vrk_evec);
        unsigned int min_id = find_min_from_triple(Vrk_eval);
        well_conditioned = Vrk_eval[min_id] > 1E-8;

        glm::mat3 Vrk_inv;
        if (well_conditioned) {
            glm::mat3 diag = glm::mat3(1.f/Vrk_eval[0],0,0, 0,1.f/Vrk_eval[1],0, 0,0,1.f/Vrk_eval[2]);
            Vrk_inv = Vrk_evec * diag * glm::transpose(Vrk_evec);
        } else {
            glm::vec3 ev = Vrk_evec[min_id];
            Vrk_inv = glm::outerProduct(ev, ev);
        }
        cov_cam_inv = glm::transpose(W) * Vrk_inv * W;
    }

    cov2D[0] = float(cov[0][0] + kernel_size);
    cov2D[1] = float(cov[0][1]);
    cov2D[2] = float(cov[1][1] + kernel_size);
    const float det_0 = fmaxf(1e-6f, cov[0][0] * cov[1][1] - cov[0][1] * cov[0][1]);
    const float det_1 = fmaxf(1e-6f, (cov[0][0]+kernel_size) * (cov[1][1]+kernel_size) - cov[0][1]*cov[0][1]);
    coef = sqrtf(det_0 / det_1);

    glm::vec3 uvh = {txtz, tytz, 1};
    glm::vec3 uvh_m = cov_cam_inv * uvh;
    glm::vec3 uvh_mn = glm::normalize(uvh_m);

    if (isnan(uvh_mn.x)) {
        *ray_plane = {0, 0, 0, 0};
        *normal = {0, 0, -1, 0};
    } else {
        float u2 = txtz * txtz, v2 = tytz * tytz, uv = txtz * tytz;
        const float l = norm3df(t.x, t.y, t.z);
        glm::mat3 nJ_inv = glm::mat3(v2+1, -uv, 0, -uv, u2+1, 0, -txtz, -tytz, 0);
        float vbn = glm::dot(uvh_mn, uvh);
        float ray_len2 = u2 + v2 + 1;
        float factor_normal = l / ray_len2;
        glm::vec3 plane = nJ_inv * (uvh_mn / max(vbn, 1e-7f));

        float rsigmat = 0.f;
        if (well_conditioned) {
            float vb = glm::dot(uvh_m, uvh);
            rsigmat = sqrtf(vb / ray_len2);
        }
        *ray_plane = {plane[0] * factor_normal / focal_x, plane[1] * factor_normal / focal_y, tc, rsigmat};

        glm::vec3 ray_normal_vector = {-plane[0]*factor_normal, -plane[1]*factor_normal, -1};
        glm::mat3 nJ = glm::mat3(
            1.f/t.z, 0.0f, -(t.x)/(t.z*t.z),
            0.0f, 1.f/t.z, -(t.y)/(t.z*t.z),
            t.x/l, t.y/l, t.z/l);
        glm::vec3 cam_normal_vector = nJ * ray_normal_vector;
        glm::vec3 nrm = glm::normalize(cam_normal_vector);
        *normal = {nrm.x, nrm.y, nrm.z, 0.f};
    }
    return well_conditioned;
}

__global__ void preprocessGaussiansSampleCUDA(
    int P,
    const float* orig_points,
    const glm::vec3* scales,
    const float scale_modifier,
    const glm::vec4* rotations,
    const float* opacities,
    bool* clamped,
    const float* cov3D_precomp,
    const float* viewmatrix,
    const float* projmatrix,
    const glm::vec3* cam_pos,
    const int W, const int H,
    const float focal_x, const float focal_y,
    const float tan_fovx, const float tan_fovy,
    const float kernel_size,
    int* radii,
    float2* means2D,
    float* depths,
    float4* ray_planes,
    float4* normals,
    float* cov3Ds,
    float* rgb,
    float4* conic_opacity,
    const dim3 grid,
    uint32_t* tiles_touched,
    bool prefiltered)
{
    auto idx = cg::this_grid().thread_rank();
    if (idx >= P) return;

    radii[idx] = 0;
    tiles_touched[idx] = 0;

    const float3 p_orig = {orig_points[3*idx], orig_points[3*idx+1], orig_points[3*idx+2]};
    float3 p_view;
    if (!in_frustum(p_orig, viewmatrix, projmatrix, prefiltered, p_view)) return;

    float4 p_hom = transformPoint4x4(p_orig, projmatrix);
    float p_w = 1.0f / (p_hom.w + 0.0000001f);
    float3 p_proj = {p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w};

    const float* cov3D = (cov3D_precomp != nullptr) ? (cov3D_precomp + idx * 6) : nullptr;

    float cov2D[3];
    float ceof;
    sg_computeCov2D(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, kernel_size,
                    cov3D, viewmatrix, cov2D, normals + idx, ray_planes + idx, ceof,
                    scales ? scales + idx : nullptr,
                    rotations ? (const float4*)(rotations + idx) : nullptr,
                    scale_modifier);
    const float3 cov = {cov2D[0], cov2D[1], cov2D[2]};
    float det = cov.x * cov.z - cov.y * cov.y;
    if (det == 0.0f) return;
    float det_inv = 1.f / det;
    float3 conic = {cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv};

    float mid = 0.5f * (cov.x + cov.z);
    float lambda1 = mid + sqrtf(fmaxf(0.1f, mid*mid - det));
    float lambda2 = mid - sqrtf(fmaxf(0.1f, mid*mid - det));
    float my_radius = ceilf(3.f * sqrtf(fmaxf(lambda1, lambda2)));
    float2 point_image = {ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H)};
    uint2 rect_min, rect_max;
    getRect(point_image, my_radius, rect_min, rect_max, grid);
    if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0) return;

    depths[idx] = norm3df(p_view.x, p_view.y, p_view.z);
    radii[idx] = my_radius;
    means2D[idx] = point_image;
    conic_opacity[idx] = {conic.x, conic.y, conic.z, opacities[idx] * ceof};
    tiles_touched[idx] = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
}

void SAMPLE_FORWARD::preprocess_gaussians(
    int P,
    const float* orig_points,
    const glm::vec3* scales,
    const float scale_modifier,
    const glm::vec4* rotations,
    const float* opacities,
    bool* clamped,
    const float* cov3D_precomp,
    const float* viewmatrix,
    const float* projmatrix,
    const glm::vec3* cam_pos,
    const int W, int H,
    const float focal_x, float focal_y,
    const float tan_fovx, float tan_fovy,
    const float kernel_size,
    int* radii,
    float2* means2D,
    float* depths,
    float4* ray_planes,
    float4* normals,
    float* cov3Ds,
    float* rgb,
    float4* conic_opacity,
    const dim3 grid,
    uint32_t* tiles_touched,
    bool prefiltered)
{
    preprocessGaussiansSampleCUDA<<<(P + 255) / 256, 256>>>(
        P, orig_points, scales, scale_modifier, rotations, opacities,
        clamped, cov3D_precomp, viewmatrix, projmatrix, cam_pos,
        W, H, focal_x, focal_y, tan_fovx, tan_fovy, kernel_size,
        radii, means2D, depths, ray_planes, normals, cov3Ds, rgb,
        conic_opacity, grid, tiles_touched, prefiltered);
}
