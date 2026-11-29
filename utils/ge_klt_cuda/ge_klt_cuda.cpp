#include <torch/extension.h>
#include <vector>

void launch_match_and_residual_kernel(
    const float* tracked_pts, const float* rend_pts, const float* gt_pts,
    const float* grad_x, const float* grad_y,
    float* residuals, bool* inlier_mask, int* best_gt_indices,
    int N, int M, int H, int W,
    float outlier_thresh, float grad_angle_thresh
);

std::vector<at::Tensor> match_and_compute_residuals(
    at::Tensor tracked_pts, at::Tensor rend_pts, at::Tensor gt_pts,
    at::Tensor grad_x, at::Tensor grad_y,
    float outlier_thresh, float grad_angle_thresh
) {
    int N = tracked_pts.size(0);
    int M = gt_pts.size(0);
    int H = grad_x.size(0);
    int W = grad_x.size(1);

    auto residuals = torch::zeros({N}, tracked_pts.options());
    auto inlier_mask = torch::zeros({N}, torch::TensorOptions().dtype(torch::kBool).device(tracked_pts.device()));
    auto best_gt_indices = torch::zeros({N}, torch::TensorOptions().dtype(torch::kInt32).device(tracked_pts.device()));

    launch_match_and_residual_kernel(
        tracked_pts.data_ptr<float>(),
        rend_pts.data_ptr<float>(),
        gt_pts.data_ptr<float>(),
        grad_x.data_ptr<float>(),
        grad_y.data_ptr<float>(),
        residuals.data_ptr<float>(),
        inlier_mask.data_ptr<bool>(),
        best_gt_indices.data_ptr<int>(),
        N, M, H, W,
        outlier_thresh, grad_angle_thresh
    );

    return {residuals, inlier_mask, best_gt_indices};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("match_and_compute_residuals", &match_and_compute_residuals, "GE-KLT dual-constraint edge matching (CUDA)");
}
