"""Gradient-aware Edge KLT (GE-KLT) tracking residual.

Edge correspondences are found without gradients: CLAHE + bilateral filtering, Canny edges,
pyramidal KLT from the rendered to the observed image, and a dual (distance + gradient
direction) constraint against the observed edges. Each matched rendered edge pixel is lifted
to 3D with the rendered depth and re-projected with the current pose, so the point-to-line
residual to its observed edge is differentiable with respect to the camera pose.
"""
import threading

import cv2
import ge_klt_cuda
import numpy as np
import torch
import torch.nn.functional as F

cv2.setNumThreads(2)

CANNY_LOW, CANNY_HIGH = 20, 40
MIN_EDGE_LENGTH = 10
GRID_SPACING = 10
OUTLIER_THRESH = 25.0  # px
ANGLE_THRESH = 45.0  # deg
LK_PARAMS = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
)

_tls = threading.local()
_sobel_cache = {}
_frame_cache = {}
_anchors = {}


def get_clahe():
    clahe = getattr(_tls, "clahe", None)
    if clahe is None:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        _tls.clahe = clahe
    return clahe


def sobel(gray):
    """gray: [1, 1, H, W] -> (gx, gy) with the same shape."""
    key = (gray.device, gray.dtype)
    if key not in _sobel_cache:
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=gray.dtype, device=gray.device)
        _sobel_cache[key] = (kx.view(1, 1, 3, 3), kx.t().contiguous().view(1, 1, 3, 3))
    kx, ky = _sobel_cache[key]
    return F.conv2d(gray, kx, padding=1), F.conv2d(gray, ky, padding=1)


def sample(field, pts):
    """Nearest-pixel lookup of field [H, W] at pts [K, 2] given as (u, v)."""
    H, W = field.shape
    u = pts[:, 0].round().long().clamp_(0, W - 1)
    v = pts[:, 1].round().long().clamp_(0, H - 1)
    return field[v, u]


def min_pool(x, win):
    return -F.max_pool2d(-x, kernel_size=win, stride=1, padding=win // 2)


def detect_edges(image):
    """image: [C, H, W] in [0, 1]. Returns the CLAHE image and one edge pixel per grid cell."""
    img = (image.permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.shape[2] == 3 else img[..., 0]
    clahe = get_clahe().apply(gray)
    edges = cv2.Canny(cv2.bilateralFilter(clahe, d=9, sigmaColor=75, sigmaSpace=75), CANNY_LOW, CANNY_HIGH)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.arcLength(c, closed=False) > MIN_EDGE_LENGTH]
    if not contours:
        return clahe, np.empty((0, 2), dtype=np.float32)
    mask = np.zeros_like(edges)
    cv2.drawContours(mask, contours, -1, 255, 1)
    pts = cv2.findNonZero(mask)
    if pts is None:
        return clahe, np.empty((0, 2), dtype=np.float32)
    pts = pts.reshape(-1, 2).astype(np.float32)
    cells = (pts // GRID_SPACING).astype(np.int64)
    cell_ids = cells[:, 0] * (gray.shape[0] // GRID_SPACING + 1) + cells[:, 1]
    _, first = np.unique(cell_ids, return_index=True)
    return clahe, pts[first]


def observed_frame(viewpoint):
    """Edge pixels, CLAHE image, edge normals and depth of the observed frame (cached per frame)."""
    key = (viewpoint.uid, id(viewpoint))
    if _frame_cache.get("key") != key:
        image = viewpoint.original_image
        clahe, pts = detect_edges(image)
        gx, gy = sobel(image.mean(dim=0, keepdim=True).unsqueeze(0))
        mag = torch.sqrt(gx * gx + gy * gy) + 1e-8
        depth = torch.from_numpy(viewpoint.depth).float().to(image.device)
        depth = torch.where(depth > 0.01, depth, torch.full_like(depth, float("inf")))
        _frame_cache.clear()
        _frame_cache.update(
            key=key,
            clahe=clahe,
            pts=torch.from_numpy(pts).to(image.device),
            nx=(gx / mag)[0, 0].contiguous(),
            ny=(gy / mag)[0, 0].contiguous(),
            depth=depth,
        )
    return _frame_cache


def match_edges(rendered, viewpoint):
    """Rendered edge pixels and their observed edge matches with observed edge normals."""
    obs = observed_frame(viewpoint)
    if len(obs["pts"]) == 0:
        return None
    rend_clahe, rend_pts = detect_edges(rendered)
    if len(rend_pts) == 0:
        return None
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(rend_clahe, obs["clahe"], rend_pts, None, **LK_PARAMS)
    if tracked is None:
        return None
    valid = status.reshape(-1).astype(bool)
    rend_pts, tracked = rend_pts[valid], tracked[valid]
    flow = tracked - rend_pts
    keep = (flow ** 2).sum(axis=1) < OUTLIER_THRESH ** 2
    if not np.any(keep):
        return None
    device = rendered.device
    tracked = torch.from_numpy(tracked[keep]).to(device).contiguous()
    rend_pts = torch.from_numpy(rend_pts[keep]).to(device).contiguous()
    _, inlier, best = ge_klt_cuda.match_and_compute_residuals(
        tracked, rend_pts, obs["pts"], obs["nx"], obs["ny"], OUTLIER_THRESH, ANGLE_THRESH
    )
    if not bool(inlier.any()):
        return None
    p_obs = obs["pts"][best[inlier].long()]
    n_obs = torch.stack([sample(obs["nx"], p_obs), sample(obs["ny"], p_obs)], dim=1)
    return rend_pts[inlier], p_obs, n_obs


def build_anchors(cfg, rendered, depth, opacity, viewpoint):
    """Lift matched rendered edge pixels to world points. Returns None if too few remain."""
    m = match_edges(rendered, viewpoint)
    if m is None:
        return None
    p_rend, p_obs, n_obs = m
    shape = (1, 1) + depth.shape[-2:]
    d = depth.detach().reshape(shape)
    o = opacity.detach().reshape(shape)
    d = torch.where((d > 0.01) & (o > 0.95), d, torch.full_like(d, float("inf")))
    z = sample(min_pool(d, cfg["ge_klt_anchor_win"])[0, 0], p_rend)
    z_obs = sample(min_pool(observed_frame(viewpoint)["depth"].reshape(shape), cfg["ge_klt_anchor_win"])[0, 0], p_obs)
    o_min = sample(min_pool(o, cfg["ge_klt_opacity_win"])[0, 0], p_rend)
    ok = (
        torch.isfinite(z)
        & torch.isfinite(z_obs)
        & ((z - z_obs).abs() < cfg["ge_klt_depth_check"])
        & (o_min >= cfg["ge_klt_opacity_th"])
    )
    if int(ok.sum()) < cfg["ge_klt_min_inliers"]:
        return None
    p_rend, z = p_rend[ok], z[ok]
    X_cam = torch.stack(
        [(p_rend[:, 0] - viewpoint.cx) / viewpoint.fx * z, (p_rend[:, 1] - viewpoint.cy) / viewpoint.fy * z, z], dim=1
    )
    R, T = viewpoint.R.detach().float(), viewpoint.T.detach().float()
    return dict(X_world=(X_cam - T) @ R, p_obs=p_obs[ok], n_obs=n_obs[ok])


def reprojection_loss(cfg, anchors, viewpoint):
    R, T = viewpoint.R.detach().float(), viewpoint.T.detach().float()
    X = anchors["X_world"] @ R.T + T
    # First-order left perturbation, consistent with utils.pose_utils.update_pose.
    X = X + torch.cross(viewpoint.cam_rot_delta.expand_as(X), X, dim=1) + viewpoint.cam_trans_delta
    z = X[:, 2].clamp(min=1e-3)
    u = viewpoint.fx * X[:, 0] / z + viewpoint.cx
    v = viewpoint.fy * X[:, 1] / z + viewpoint.cy
    p_obs, n_obs = anchors["p_obs"], anchors["n_obs"]
    r = (n_obs[:, 0] * (p_obs[:, 0] - u) + n_obs[:, 1] * (p_obs[:, 1] - v)).abs()
    c = cfg["ge_klt_kernel_scale"]
    return (0.5 * c * c * torch.log1p((r / c) ** 2)).mean()


def ge_klt_loss(cfg, render_image, depth, opacity, viewpoint, tracking_itr):
    """Point-to-line reprojection loss of matched edges (Cauchy kernel).

    Edges are re-matched every `ge_klt_rematch` iterations and only used during the first
    `ge_klt_iters` iterations of each frame. The depth term refines the pose afterwards.
    `render_image()` returns the rendered thermal image and is only called when re-matching.
    """
    if tracking_itr >= cfg["ge_klt_iters"]:
        return None
    if tracking_itr % cfg["ge_klt_rematch"] == 0:
        with torch.no_grad():
            _anchors["value"] = build_anchors(cfg, render_image(), depth, opacity, viewpoint)
    anchors = _anchors.get("value")
    if anchors is None:
        return None
    return reprojection_loss(cfg, anchors, viewpoint)
