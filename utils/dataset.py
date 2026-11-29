import glob
import os

import cv2
import numpy as np
import torch
from PIL import Image

from gaussian_splatting.utils.graphics_utils import focal2fov
from utils.thermal_preprocess import rescale_thermal


class ThermalDataset(torch.utils.data.Dataset):
    """Thermal(-depth) sequence.

    <dataset_path>/
        traj.txt                  camera-to-world pose of every frame, 4x4 row-major (16 values per line)
        results/frame000000.png   raw 16-bit thermal frame
        results/depth000000.png   16-bit depth registered to the thermal camera (RGB-D mode only)
    """

    def __init__(self, config):
        dataset_cfg = config["Dataset"]
        calib = dataset_cfg["Calibration"]
        self.path = dataset_cfg["dataset_path"]
        self.rescale = dataset_cfg.get("thermal_rescale", "stefan")
        self.device = "cuda:0"
        self.dtype = torch.float32

        self.fx, self.fy = calib["fx"], calib["fy"]
        self.cx, self.cy = calib["cx"], calib["cy"]
        self.width, self.height = calib["width"], calib["height"]
        self.fovx = focal2fov(self.fx, self.width)
        self.fovy = focal2fov(self.fy, self.height)
        self.K = np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])
        self.distorted = calib["distorted"]
        dist_coeffs = np.array([calib["k1"], calib["k2"], calib["p1"], calib["p2"], calib["k3"]])
        self.map1x, self.map1y = cv2.initUndistortRectifyMap(
            self.K, dist_coeffs, np.eye(3), self.K, (self.width, self.height), cv2.CV_32FC1
        )

        self.color_paths = sorted(glob.glob(os.path.join(self.path, "results", "frame*.png")))
        self.num_imgs = len(self.color_paths)
        if self.num_imgs == 0:
            raise FileNotFoundError(f"no thermal frames found in {self.path}/results")
        self.has_depth = dataset_cfg["sensor_type"] == "depth"
        if self.has_depth:
            self.depth_scale = calib["depth_scale"]
            self.depth_paths = sorted(glob.glob(os.path.join(self.path, "results", "depth*.png")))
            if len(self.depth_paths) != self.num_imgs:
                raise ValueError(f"{self.num_imgs} thermal frames but {len(self.depth_paths)} depth frames")

        c2w = np.loadtxt(os.path.join(self.path, "traj.txt")).reshape(-1, 4, 4)
        if len(c2w) < self.num_imgs:
            raise ValueError(f"traj.txt has {len(c2w)} poses for {self.num_imgs} frames")
        self.poses = [np.linalg.inv(T) for T in c2w[: self.num_imgs]]

    def __len__(self):
        return self.num_imgs

    def __getitem__(self, idx):
        raw = cv2.imread(self.color_paths[idx], cv2.IMREAD_UNCHANGED)
        image = np.stack([rescale_thermal(raw, self.rescale)] * 3, axis=-1)
        if self.distorted:
            image = cv2.remap(image, self.map1x, self.map1y, cv2.INTER_LINEAR)

        depth = None
        if self.has_depth:
            depth = np.array(Image.open(self.depth_paths[idx])) / self.depth_scale

        image = (
            torch.from_numpy(image / 255.0)
            .clamp(0.0, 1.0)
            .permute(2, 0, 1)
            .to(device=self.device, dtype=self.dtype)
        )
        pose = torch.from_numpy(self.poses[idx]).to(device=self.device)
        return image, depth, pose


def load_dataset(config):
    return ThermalDataset(config)
