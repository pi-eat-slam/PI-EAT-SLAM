"""Conversion of raw 16-bit thermal frames to 8-bit SLAM input.

Raw frames store temperature as uint16 counts, T[degC] = value / 10 - 100 (Optris PI).
For another camera, replace this conversion in stefan_boltzmann() with the raw-to-temperature
formula of its manufacturer.

  stefan    Stefan-Boltzmann rescaling (ours): temperature is mapped to emitted radiance (T^4)
            before per-frame normalization, so the intensity is proportional to the radiometric signal.
  minmax    Per-frame linear min-max normalization of the raw counts.
  original  8-bit thermal images of the Multi-Spectral dataset (bag_extractor),
            I = alpha * (I_raw - min) with the integer gain alpha = floor(255 / (max - min)).
"""
import numpy as np


def stefan_boltzmann(raw):
    t = raw.astype(np.float32) / 10.0 - 100.0 + 273.15  # Optris PI counts -> Kelvin
    t_min, t_max = t.min(), t.max()
    if t_max == t_min:
        return np.zeros(raw.shape, dtype=np.uint8)
    r_min, r_max = t_min ** 4, t_max ** 4
    radiance = (t ** 4 - r_min) / (r_max - r_min)
    return np.clip(radiance * 255, 0, 255).astype(np.uint8)


def minmax(raw):
    img = raw.astype(np.float32)
    lo, hi = img.min(), img.max()
    if hi == lo:
        return np.zeros(raw.shape, dtype=np.uint8)
    return np.clip((img - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def original(raw):
    lo, hi = int(raw.min()), int(raw.max())
    gain = 255 // max(hi - lo, 1)
    return np.clip((raw.astype(np.int64) - lo) * gain, 0, 255).astype(np.uint8)


RESCALE = {"stefan": stefan_boltzmann, "minmax": minmax, "original": original}


def rescale_thermal(raw, mode="stefan"):
    """uint16 raw thermal frame (H, W) -> uint8 image (H, W)."""
    if raw.dtype != np.uint16:
        raise TypeError("raw thermal frames must be 16-bit")
    return RESCALE[mode](raw)
