import weakref

import torch

from utils.atf_tcm import apply_tcm
from utils.ge_klt import ge_klt_loss, get_clahe, sobel


PIEAT_DEFAULTS = dict(
    lambda_edge=0.003,
    lambda_depth=1.0,
    ge_klt_iters=25,
    ge_klt_rematch=10,
    ge_klt_min_inliers=100,
    ge_klt_kernel_scale=2.0,
    ge_klt_anchor_win=5,
    ge_klt_opacity_win=9,
    ge_klt_opacity_th=0.9,
    ge_klt_depth_check=0.05,
    esmooth_weight=0.1,
    atf_lr=1e-4,
    atf_reg=1.0,
    pose_grad_clip=0.5,
)


def pieat_config(config):
    return {**PIEAT_DEFAULTS, **(config.get("PIEAT") or {})}


_gt_depth_cache = {}


def get_gt_depth(viewpoint, device):
    """Ground-truth depth [1, H, W] of a frame, uploaded to the GPU once and freed with the frame."""
    depth = viewpoint.depth
    key = id(depth)
    if key not in _gt_depth_cache:
        _gt_depth_cache[key] = torch.from_numpy(depth).to(dtype=torch.float32, device=device)[None]
        weakref.finalize(depth, _gt_depth_cache.pop, key, None)
    return _gt_depth_cache[key]


def clahe_gray(image):
    gray = (image.detach().mean(dim=0).clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
    out = get_clahe().apply(gray)
    return torch.from_numpy(out).to(image.device).to(image.dtype)[None] / 255.0


def edge_aware_smoothness_loss(image, edge_weight=8.0, edge_threshold=0.1):
    """Penalizes neighbouring differences of the rendered image away from edges.

    Edges are taken from the CLAHE-enhanced rendering and only gate the penalty.
    """
    C, H, W = image.shape
    gx, gy = sobel(clahe_gray(image)[None])
    mag = torch.sqrt(gx * gx + gy * gy + 1e-8)
    mag_max = mag.amax(dim=(2, 3), keepdim=True)
    mag = torch.where(mag_max > 0, mag / mag_max, mag)[0]
    weight = 1.0 - torch.sigmoid(edge_weight * (mag - edge_threshold))
    loss = 0.0
    for shift in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        loss = loss + (torch.abs(image - torch.roll(image, shifts=shift, dims=(1, 2))) * weight).sum()
    return loss / (C * H * W)


def get_loss_tracking(config, image, depth, opacity, viewpoint, tracking_itr, tcm=None):
    cfg = pieat_config(config)

    def edge_image():
        return apply_tcm(torch.exp(viewpoint.exposure_a) * image + viewpoint.exposure_b, tcm)

    edge = ge_klt_loss(cfg, edge_image, depth, opacity, viewpoint, tracking_itr)
    loss = torch.zeros((), device=image.device) if edge is None else cfg["lambda_edge"] * edge
    if not config["Training"]["monocular"]:
        gt_depth = get_gt_depth(viewpoint, image.device)
        mask = (gt_depth > 0.01).view(*depth.shape) * (opacity > 0.95).view(*depth.shape)
        loss = loss + cfg["lambda_depth"] * torch.abs(depth * mask - gt_depth * mask).mean()
    return loss


def get_loss_mapping(config, image, depth, viewpoint, tcm=None, initialization=False):
    if not initialization:
        image = torch.exp(viewpoint.exposure_a) * image + viewpoint.exposure_b
    image = apply_tcm(image, tcm)
    gt_image = viewpoint.original_image.cuda()
    _, h, w = gt_image.shape
    rgb_pixel_mask = (gt_image.sum(dim=0) > config["Training"]["rgb_boundary_threshold"]).view(1, h, w)
    l1_rgb = torch.abs(image * rgb_pixel_mask - gt_image * rgb_pixel_mask).mean()
    smooth = pieat_config(config)["esmooth_weight"] * edge_aware_smoothness_loss(image)
    if config["Training"]["monocular"]:
        return l1_rgb + smooth

    alpha = config["Training"].get("alpha", 0.95)
    gt_depth = get_gt_depth(viewpoint, image.device)
    depth_pixel_mask = (gt_depth > 0.01).view(*depth.shape)
    l1_depth = torch.abs(depth * depth_pixel_mask - gt_depth * depth_pixel_mask).mean()
    return alpha * l1_rgb + (1 - alpha) * l1_depth + smooth


def get_median_depth(depth, opacity=None, mask=None, return_std=False):
    depth = depth.detach().clone()
    opacity = opacity.detach()
    valid = depth > 0
    if opacity is not None:
        valid = torch.logical_and(valid, opacity > 0.95)
    if mask is not None:
        valid = torch.logical_and(valid, mask)
    valid_depth = depth[valid]
    if return_std:
        return valid_depth.median(), valid_depth.std(), valid
    return valid_depth.median()
