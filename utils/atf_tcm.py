"""Thermal rendering modules adopted from Thermal3D-GS.

ATF (atmospheric transmission field): per-Gaussian, time-dependent attenuation of the
emitted radiance, exp((mu_abs + mu_sca) * d).
TCM (thermal conduction module): image-space residual computed from the rendered image and
its second-order gradients, image <- image + TCM(image).
"""
import os
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pretrained_weights")
ATF_WEIGHTS = os.path.join(WEIGHTS_DIR, "ATF", "ATF.pth")
TCM_WEIGHTS = os.path.join(WEIGHTS_DIR, "TCM", "TCM.pth")


def _identity(x):
    return x


def _periodic(x, fn, freq):
    return fn(x * freq)


class Embedder:
    def __init__(self, input_dims, num_freqs):
        freq_bands = 2.0 ** torch.linspace(0.0, num_freqs - 1, steps=num_freqs)
        self.embed_fns = [_identity]
        for freq in freq_bands:
            for fn in (torch.sin, torch.cos):
                self.embed_fns.append(partial(_periodic, fn=fn, freq=freq))
        self.out_dim = input_dims * len(self.embed_fns)

    def __call__(self, x):
        return torch.cat([fn(x) for fn in self.embed_fns], -1)


class ATFNetwork(nn.Module):
    def __init__(self, D=8, W=256, t_multires=6, multires=10):
        super().__init__()
        self.skips = [D // 2]
        self.embed_time_fn = Embedder(1, t_multires)
        self.embed_fn = Embedder(3, multires)
        self.input_ch = self.embed_fn.out_dim + self.embed_time_fn.out_dim
        self.linear = nn.ModuleList(
            [nn.Linear(self.input_ch, W)]
            + [nn.Linear(W + self.input_ch, W) if i in self.skips else nn.Linear(W, W) for i in range(D - 1)]
        )
        self.abs = nn.Linear(W, 1)
        self.d = nn.Linear(W, 1)
        self.sca = nn.Linear(W, 1)

    def forward(self, x, t):
        x_emb = self.embed_fn(x)
        t_emb = self.embed_time_fn(t)
        h = torch.cat([x_emb, t_emb], dim=-1)
        for i, layer in enumerate(self.linear):
            h = F.relu(layer(h))
            if i in self.skips:
                h = torch.cat([x_emb, t_emb, h], -1)
        return self.abs(h), self.sca(h), self.d(h)


class _ConvNorm(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=1)

    def forward(self, x):
        return F.relu(F.normalize(self.conv(x)))


class TCMNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.TCM = _ConvNorm(2)
        self.TCM1 = _ConvNorm(1)
        self.TCM2 = _ConvNorm(1)

    def forward(self, x):
        img = x[0]
        gxx = torch.gradient(torch.gradient(img, dim=1)[0], dim=1)[0]
        gyy = torch.gradient(torch.gradient(img, dim=0)[0], dim=0)[0]
        edge = (gxx.abs() + gyy.abs()).unsqueeze(0)
        out = self.TCM2(self.TCM1(self.TCM(torch.cat((img.unsqueeze(0), edge), dim=0))))
        return torch.cat([out] * 3, dim=0)


def load_atf(path=ATF_WEIGHTS):
    atf = ATFNetwork().cuda()
    atf.load_state_dict(torch.load(path, map_location="cuda"))
    return atf


def load_tcm(path=TCM_WEIGHTS):
    tcm = TCMNetwork().cuda()
    tcm.load_state_dict(torch.load(path, map_location="cuda"))
    for p in tcm.parameters():
        p.requires_grad_(False)
    return tcm


def atf_exponent(atf, xyz, fid):
    """(mu_abs + mu_sca) * d of every Gaussian at normalized time fid; the attenuation is its exp."""
    mu_abs, mu_sca, d = atf(xyz, fid.unsqueeze(0).expand(xyz.shape[0], -1))
    return (mu_abs + mu_sca) * d


def apply_tcm(image, tcm):
    return image if tcm is None else image + tcm(image)
