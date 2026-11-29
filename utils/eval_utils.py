import json
import os

import evo
import numpy as np
import torch
from evo.core import metrics, trajectory
from evo.core.trajectory import PosePath3D
from matplotlib import pyplot as plt
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

import wandb
from gaussian_splatting.gaussian_renderer import render
from gaussian_splatting.utils.image_utils import psnr
from gaussian_splatting.utils.loss_utils import ssim
from gaussian_splatting.utils.system_utils import mkdir_p
from utils.atf_tcm import apply_tcm, atf_exponent
from utils.logging_utils import Log


def eval_ate(frames, kf_ids, save_dir, iterations, final=False, monocular=False):
    """ATE RMSE over all tracked frames (SE(3) alignment, Sim(3) for monocular)."""

    def pose_c2w(R, T):
        pose = np.eye(4)
        pose[0:3, 0:3] = R.cpu().numpy()
        pose[0:3, 3] = T.cpu().numpy()
        return np.linalg.inv(pose)

    trj_id = sorted(frames.keys())
    trj_est = np.array([pose_c2w(frames[i].R, frames[i].T) for i in trj_id])
    trj_gt = np.array([pose_c2w(frames[i].R_gt, frames[i].T_gt) for i in trj_id])

    traj_ref = PosePath3D(poses_se3=trj_gt)
    traj_est = trajectory.align_trajectory(PosePath3D(poses_se3=trj_est), traj_ref, correct_scale=monocular)
    ate_metric = metrics.APE(metrics.PoseRelation.translation_part)
    ate_metric.process_data((traj_ref, traj_est))
    ate = ate_metric.get_statistic(metrics.StatisticsType.rmse)
    Log("RMSE ATE \\[m]", ate, tag="Eval")

    plot_dir = os.path.join(save_dir, "plot")
    mkdir_p(plot_dir)
    label = "final" if final else "{:04}".format(iterations)
    stats = ate_metric.get_all_statistics()
    with open(os.path.join(plot_dir, f"stats_{label}.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=4)

    # Trajectory plot with the first estimated pose aligned to the first ground-truth pose.
    T_align = np.linalg.inv(traj_est.poses_se3[0]) @ traj_ref.poses_se3[0]
    traj_plot = PosePath3D(poses_se3=np.array([T_align @ p for p in traj_est.poses_se3]))
    plot_mode = evo.tools.plot.PlotMode.xy
    fig = plt.figure()
    ax = evo.tools.plot.prepare_axis(fig, plot_mode)
    ax.set_title(f"ATE RMSE: {ate:.4f} m")
    evo.tools.plot.traj(ax, plot_mode, traj_ref, "--", "gray", "gt")
    evo.tools.plot.traj_colormap(
        ax, traj_plot, ate_metric.error, plot_mode, min_map=stats["min"], max_map=stats["max"]
    )
    ax.legend()
    plt.savefig(os.path.join(plot_dir, f"evo_2dplot_{label}.png"), dpi=90)
    plt.close(fig)

    trj_data = {
        "trj_id": trj_id,
        "trj_est": [p.tolist() for p in traj_est.poses_se3],
        "trj_gt": trj_gt.tolist(),
    }
    with open(os.path.join(plot_dir, f"trj_{label}.json"), "w", encoding="utf-8") as f:
        json.dump(trj_data, f, indent=4)

    wandb.log({"frame_idx": trj_id[-1], "ate": ate})
    return ate


def eval_rendering(
    frames,
    gaussians,
    dataset,
    save_dir,
    pipe,
    background,
    kf_indices,
    iteration="final",
    atf=None,
    tcm=None,
):
    interval = 5
    psnr_array, ssim_array, lpips_array = [], [], []
    cal_lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to("cuda")
    for idx in range(0, len(frames), interval):
        if idx in kf_indices:
            continue
        frame = frames[idx]
        gt_image, _, _ = dataset[idx]

        with torch.no_grad():
            exp_term = 1.0
            if atf is not None:
                exp_term = torch.exp(atf_exponent(atf, gaussians.get_xyz, frame.fid))
            rendering = render(frame, gaussians, pipe, background, exp_term)["render"]
            image = torch.clamp(apply_tcm(rendering, tcm), 0.0, 1.0)

        mask = gt_image > 0
        psnr_array.append(psnr((image[mask]).unsqueeze(0), (gt_image[mask]).unsqueeze(0)).item())
        ssim_array.append(ssim(image.unsqueeze(0), gt_image.unsqueeze(0)).item())
        lpips_array.append(cal_lpips(image.unsqueeze(0), gt_image.unsqueeze(0)).item())

    output = {
        "mean_psnr": float(np.mean(psnr_array)),
        "mean_ssim": float(np.mean(ssim_array)),
        "mean_lpips": float(np.mean(lpips_array)),
    }
    Log(
        f'mean psnr: {output["mean_psnr"]}, ssim: {output["mean_ssim"]}, lpips: {output["mean_lpips"]}',
        tag="Eval",
    )

    psnr_save_dir = os.path.join(save_dir, "psnr", str(iteration))
    mkdir_p(psnr_save_dir)
    with open(os.path.join(psnr_save_dir, "final_result.json"), "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4)
    return output


def save_gaussians(gaussians, name, iteration, final=False):
    if name is None:
        return
    if final:
        point_cloud_path = os.path.join(name, "point_cloud/final")
    else:
        point_cloud_path = os.path.join(name, "point_cloud/iteration_{}".format(str(iteration)))
    gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))
