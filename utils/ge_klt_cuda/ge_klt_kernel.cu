#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

// Dual-constraint edge matching: one thread per KLT-tracked edge point.
__global__ void match_and_residual_kernel(
    const float* __restrict__ tracked_pts,
    const float* __restrict__ rend_pts,
    const float* __restrict__ gt_pts,
    const float* __restrict__ grad_x,
    const float* __restrict__ grad_y,
    float* __restrict__ residuals,
    bool* __restrict__ inlier_mask,
    int* __restrict__ best_gt_indices,
    int N, int M, int H, int W,
    float outlier_thresh, float grad_angle_thresh
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float tx = tracked_pts[i * 2];
    float ty = tracked_pts[i * 2 + 1];
    float rx = rend_pts[i * 2];
    float ry = rend_pts[i * 2 + 1];

    // Nearest observed edge point to the tracked location.
    float min_dist_sq = 1e9f;
    int best_j = -1;
    float best_gx = 0.0f, best_gy = 0.0f;

    for (int j = 0; j < M; ++j) {
        float gtx = gt_pts[j * 2];
        float gty = gt_pts[j * 2 + 1];
        float dx = tx - gtx;
        float dy = ty - gty;
        float dist_sq = dx * dx + dy * dy;
        if (dist_sq < min_dist_sq) {
            min_dist_sq = dist_sq;
            best_j = j;
            best_gx = gtx;
            best_gy = gty;
        }
    }

    float min_dist = sqrtf(min_dist_sq);

    residuals[i] = 0.0f;
    inlier_mask[i] = false;
    best_gt_indices[i] = best_j;

    // Distance constraint.
    if (min_dist >= outlier_thresh) return;

    auto get_grad = [&](float x, float y, float& gx, float& gy) {
        int ix = max(0, min(W - 1, (int)roundf(x)));
        int iy = max(0, min(H - 1, (int)roundf(y)));
        int idx = iy * W + ix;
        gx = grad_x[idx];
        gy = grad_y[idx];
    };

    float t_gx, t_gy, gt_gx, gt_gy, r_gx, r_gy;
    get_grad(tx, ty, t_gx, t_gy);
    get_grad(best_gx, best_gy, gt_gx, gt_gy);
    get_grad(rx, ry, r_gx, r_gy);

    // Gradient-direction constraint.
    float cos_match = fmaxf(-1.0f, fminf(1.0f, t_gx * gt_gx + t_gy * gt_gy));
    float angle_match = acosf(cos_match) * 180.0f / 3.14159265358979323846f;

    if (angle_match >= grad_angle_thresh) return;

    float cos_loss = fmaxf(-1.0f, fminf(1.0f, r_gx * gt_gx + r_gy * gt_gy));
    float angle_loss = acosf(cos_loss) * 180.0f / 3.14159265358979323846f;

    float rx_dist = rx - best_gx;
    float ry_dist = ry - best_gy;
    float rend_to_gt_dist = sqrtf(rx_dist * rx_dist + ry_dist * ry_dist);

    if (rend_to_gt_dist >= outlier_thresh) return;

    residuals[i] = angle_loss * rend_to_gt_dist;
    inlier_mask[i] = true;
}

void launch_match_and_residual_kernel(
    const float* tracked_pts, const float* rend_pts, const float* gt_pts,
    const float* grad_x, const float* grad_y,
    float* residuals, bool* inlier_mask, int* best_gt_indices,
    int N, int M, int H, int W,
    float outlier_thresh, float grad_angle_thresh
) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    match_and_residual_kernel<<<blocks, threads>>>(
        tracked_pts, rend_pts, gt_pts, grad_x, grad_y,
        residuals, inlier_mask, best_gt_indices,
        N, M, H, W, outlier_thresh, grad_angle_thresh
    );
}