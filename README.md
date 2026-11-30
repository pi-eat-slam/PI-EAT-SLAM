# <div align="center">PI-EAT-SLAM: Physics-Informed Edge-Aware Thermal Gaussian Splatting SLAM</div>

### <div align="center">IROS 2026</div>

<p align="center">
  Junpyo Kim<sup>1</sup>, Seonwook Yeom<sup>1</sup>, Seonmo Yang<sup>1</sup>, Jungil Ham<sup>1</sup>,
  Hyeonji Shin<sup>1</sup>, Changhyeon Kim<sup>2</sup>, Hyeonbeom Lee<sup>3</sup>, Pyojin Kim<sup>1,&dagger;</sup>
  <br>
  <sup>1</sup>GIST &nbsp;&nbsp; <sup>2</sup>Holiday Robotics &nbsp;&nbsp; <sup>3</sup>Ajou University &nbsp;&nbsp; <sup>&dagger;</sup>Corresponding author
</p>

<p align="center">
  <a href="https://pi-eat-slam.github.io/"><img src="https://img.shields.io/badge/Project-Page-4385f4?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://pi-eat-slam.github.io/paper.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b?style=for-the-badge&logo=adobeacrobatreader&logoColor=white" alt="Paper"></a>
  <a href="https://youtu.be/yB82EfjLMZ4"><img src="https://img.shields.io/badge/Video-YouTube-ff0000?style=for-the-badge&logo=youtube&logoColor=white" alt="Video"></a>
</p>

<p align="center">
  <img src="media/teaser.gif" alt="PI-EAT-SLAM vs. MonoGS vs. HI-SLAM2 on desk2-xyz" width="720">
  <br>
  <sub><b>desk2-xyz</b> (Multi-Spectral dataset): rendered views and trajectories of
  <b>PI-EAT-SLAM</b> (red), MonoGS (blue), HI-SLAM2 (yellow) and ground truth (green).</sub>
</p>

> [!NOTE]
> PI-EAT-SLAM is a thermal-depth 3D Gaussian Splatting SLAM system. It tracks **edges** instead of raw intensities,
> so it keeps working on low-contrast, texture-sparse thermal images where photometric SLAM loses track.

## 🔥 Updates

* [Nov 2026] Code and [project page](https://pi-eat-slam.github.io/) are released.
* [Jun 2026] PI-EAT-SLAM is accepted to **IROS 2026**.

## 💡 Overview

<p align="center">
  <img src="media/pipeline.png" alt="PI-EAT-SLAM pipeline" width="860">
</p>

| | Module | What it does |
|---|---|---|
| 🌡️ | **Stefan-Boltzmann rescaling** | Converts raw thermal counts to emitted radiance ($T^4$) before normalization, so image intensity follows the radiometric signal. |
| 🎯 | **GE-KLT tracking** | Tracks rendered edges to the observed thermal image with KLT, keeps matches that satisfy distance and gradient-direction constraints, and aligns them together with a depth loss. |
| 🧱 | **Edge-aware smoothness** | Regularizes the thermal map in flat regions while keeping edges sharp. |
| 🔥 | **Physics-grounded rendering** | Atmospheric transmission field (ATF) and thermal conduction module (TCM) from [Thermal3D-GS](https://github.com/mzzcdf/Thermal3DGS). |

## 📦 Installation

Tested on Ubuntu 20.04, CUDA 11.6, PyTorch 1.12.1 and an RTX 3060 (12 GB). The setup follows [MonoGS](https://github.com/muskie82/MonoGS).

```bash
git clone --recursive https://github.com/pi-eat-slam/PI-EAT-SLAM.git
cd PI-EAT-SLAM
conda env create -f environment.yml
conda activate pieat-slam
```

The environment builds three CUDA extensions: `diff-gaussian-rasterization`, `simple-knn` and the GE-KLT matcher (`utils/ge_klt_cuda`).

<details>
<summary>🔧 If an extension fails to build</summary>

Make sure `nvcc` matches the CUDA version of PyTorch, set the architecture of your GPU and rebuild inside the environment:

```bash
export TORCH_CUDA_ARCH_LIST="8.6"   # e.g. 8.6 for RTX 30xx, 8.9 for RTX 40xx
pip install --no-build-isolation submodules/simple-knn submodules/diff-gaussian-rasterization utils/ge_klt_cuda
```
</details>

## 📂 Data Preparation

PI-EAT-SLAM reads **raw 16-bit thermal frames** and converts them to 8-bit images on the fly. Each sequence folder looks like this:

```
datasets/multispectral/
└── desk1-xyz/
    ├── traj.txt                  # ground-truth poses
    └── results/
        ├── frame000000.png       # raw 16-bit thermal frame
        ├── frame000001.png
        ├── ...
        ├── depth000000.png       # 16-bit depth registered to the thermal camera
        ├── depth000001.png
        └── ...
```

| File | Format |
|---|---|
| `results/frameXXXXXX.png` | Raw thermal counts, `uint16`, single channel. Temperature is `T[°C] = value / 10 - 100` (Optris PI format). |
| `results/depthXXXXXX.png` | Depth in the thermal camera frame, `uint16`, scaled by `depth_scale` (1000 = millimeters). `0` means no depth. Same index as the thermal frame. |
| `traj.txt` | One line per frame: the 4x4 camera-to-world matrix of the thermal camera, row-major (16 numbers). The first pose defines the map frame and all poses are used for ATE evaluation. |

### Multi-Spectral dataset

1. Download the sequences from the [Multi-Spectral dataset](https://github.com/NGCLAB/multi-spectral-dataset) (Dai et al., ICRA 2021).
2. Export the raw thermal images (`/optris/thermal_image`) as `results/frameXXXXXX.png` without changing the values
   (the dataset's [bag_extractor](https://github.com/weichnn/bag_extractor) saves them in `thermalRaw/`).
3. Register the depth images to the thermal camera and save them as `results/depthXXXXXX.png`.
4. Write the thermal camera poses of the motion-capture ground truth to `traj.txt`.

Ten sequences are configured in `configs/rgbd/multispectral/`:
`desk1-xyz`, `desk1-xyz-person`, `desk1-halfsphere`, `desk2-xyz`, `desk2-halfsphere`,
`desk1-xyz-ic`, `desk1-xyz-ic-person`, `desk1-halfsphere-ic`, `desk2-xyz-ic`, `desk2-halfsphere-ic`.

### Custom data

Use the same layout and create a config that inherits from `configs/rgbd/multispectral/base_config.yaml`
with your `dataset_path` and camera `Calibration` (intrinsics, distortion, `depth_scale`).

> [!IMPORTANT]
> The raw-to-temperature conversion is camera specific. The code uses the Optris PI formula in
> [line 17 of `utils/thermal_preprocess.py`](https://github.com/pi-eat-slam/PI-EAT-SLAM/blob/main/utils/thermal_preprocess.py#L17):
> ```python
> t = raw.astype(np.float32) / 10.0 - 100.0 + 273.15  # Optris PI counts -> Kelvin
> ```
> For another thermal camera, change this line to the raw-to-temperature formula provided by the camera manufacturer
> so that `t` is the absolute temperature in Kelvin. For example, if one raw count is 0.01 K (a raw value of 30015 is 300.15 K),
> use `t = raw.astype(np.float32) * 0.01`.
> Only Stefan-Boltzmann rescaling depends on absolute temperature. `minmax` and `original` use the raw values directly and need no change.

## 🚀 Running

```bash
# with the GUI
python slam.py --config configs/rgbd/multispectral/desk1-xyz/stefan.yaml

# evaluation mode (no GUI): ATE and rendering metrics
python slam.py --config configs/rgbd/multispectral/desk1-xyz/stefan.yaml --eval
```

Each sequence has three configs that differ only in how the raw thermal frames are converted:

| Config | `thermal_rescale` | Conversion |
|---|---|---|
| `stefan.yaml` | `stefan` | Stefan-Boltzmann rescaling (ours) |
| `minmax.yaml` | `minmax` | Per-frame min-max normalization |
| `original.yaml` | `original` | 8-bit thermal images of the dataset ([bag_extractor](https://github.com/weichnn/bag_extractor)) |

Results are saved in `results/<sequence>_<thermal_rescale>/<date-time>/`:

| Output | Content |
|---|---|
| `plot/stats_final.json` | ATE statistics (RMSE in meters) over all frames |
| `plot/trj_final.json`, `plot/evo_2dplot_final.png` | Estimated and ground-truth trajectories |
| `psnr/{before_opt,after_opt}/final_result.json` | PSNR, SSIM and LPIPS of non-keyframe views |
| `point_cloud/final/point_cloud.ply` | Gaussian map |

<details>
<summary>⚙️ PI-EAT-SLAM parameters (<code>PIEAT</code> section of the config)</summary>

| Parameter | Default | Description |
|---|---|---|
| `lambda_edge` | 0.003 | Weight of the GE-KLT loss in tracking |
| `lambda_depth` | 1.0 | Weight of the depth loss in tracking |
| `esmooth_weight` | 0.1 | Weight of the edge-aware smoothness loss in mapping |
| `atf_lr`, `atf_reg` | 1e-4, 1.0 | Learning rate and regularization of the ATF |

The remaining parameters are listed in `configs/rgbd/multispectral/base_config.yaml`.
</details>

## 🙏 Acknowledgements

This code is built on [MonoGS](https://github.com/muskie82/MonoGS) and uses the ATF and TCM of
[Thermal3D-GS](https://github.com/mzzcdf/Thermal3DGS). We thank the authors of the
[Multi-Spectral dataset](https://github.com/NGCLAB/multi-spectral-dataset) for releasing their data.
This work was supported by the National Research Foundation of Korea (NRF) grant funded by the Korea government (MSIT)
(No. RS-2024-00358374) and the Global University Project grant funded by GIST in 2025.

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{kim2026pieatslam,
  title     = {{PI-EAT-SLAM}: Physics-Informed Edge-Aware Thermal Gaussian Splatting {SLAM}},
  author    = {Kim, Junpyo and Yeom, Seonwook and Yang, Seonmo and Ham, Jungil and Shin, Hyeonji and Kim, Changhyeon and Lee, Hyeonbeom and Kim, Pyojin},
  booktitle = {IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  pages     = {6729--6736},
  year      = {2026}
}
```

## 📄 License

This project inherits the license of MonoGS and 3D Gaussian Splatting (non-commercial research use). See [LICENSE.md](LICENSE.md).
