"""Datasets. Every tensor that leaves this module is in MODEL SPACE:
  * images: (B, 1, 32, 32), dequantized, in [-1, 1]
  * 2D:     (B, 2), raw mixture coordinates (already on the N(0, I) scale)

Do not rescale data anywhere else. The spec's main pitfall is data and noise on different scales.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

DATA_ROOT = Path(os.environ.get("EBM_DATA", "data"))

# ----------------------------------------------------------------------------- 2D mixture
MIX_CENTERS = torch.tensor([[-1.0, 0.0], [1.0, 0.0]])
MIX_WEIGHTS = torch.tensor([0.8, 0.2])  # center 0 = (-1, 0) is the HEAVY mode
MIX_STD = 0.125
HEAVY = 0


def mixture_2d(n: int = 20000, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    comp = torch.multinomial(MIX_WEIGHTS, n, replacement=True, generator=g)
    return MIX_CENTERS[comp] + MIX_STD * torch.randn(n, 2, generator=g)


def mixture_2d_logp(x: torch.Tensor) -> torch.Tensor:
    """Exact log p(x) of the mixture. x: (..., 2)."""
    c = MIX_CENTERS.to(x)
    d2 = ((x.unsqueeze(-2) - c) ** 2).sum(-1)
    log_n = -d2 / (2 * MIX_STD**2) - math.log(2 * math.pi * MIX_STD**2)
    return torch.logsumexp(log_n + MIX_WEIGHTS.to(x).log(), dim=-1)


def heavy_fraction(x: torch.Tensor) -> float:
    """Fraction of samples closer to the 0.8-weight center (truth: 0.8)."""
    d = torch.cdist(x.float(), MIX_CENTERS.to(x.device))
    return (d.argmin(1) == HEAVY).float().mean().item()


# ----------------------------------------------------------------------------- images
def _load_raw(name: str, train: bool):
    import torchvision.datasets as D

    cls = {"mnist": D.MNIST, "fashion": D.FashionMNIST, "kmnist": D.KMNIST}[name]
    ds = cls(str(DATA_ROOT), train=train, download=True)
    x = ds.data.unsqueeze(1).float()  # (N,1,28,28) in [0,255]
    x = F.pad(x, (2, 2, 2, 2))  # zero-pad to 32x32
    return x, ds.targets.clone().long()


def to_model_space(x255: torch.Tensor, dequant: bool = True) -> torch.Tensor:
    """x <- (255x + u)/256, u ~ U[0,1] (or u = 0.5 when dequant=False), then map to [-1, 1]."""
    u = torch.rand_like(x255) if dequant else 0.5
    return 2.0 * (x255 + u) / 256.0 - 1.0


class TensorData:
    """Whole dataset kept on `device`; batches are produced by index shuffling (fast on GPU)."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor | None, image: bool, device="cpu"):
        self.x = x.to(device)
        self.y = None if y is None else y.to(device)
        self.image = image
        self.device = device

    def __len__(self):
        return self.x.shape[0]

    @property
    def shape(self):
        return tuple(self.x.shape[1:])

    def _fmt(self, xb, dequant):
        return to_model_space(xb, dequant) if self.image else xb

    def batches(self, batch_size: int, dequant: bool = True, shuffle: bool = True, drop_last: bool = True):
        n = len(self)
        idx = torch.randperm(n, device=self.device) if shuffle else torch.arange(n, device=self.device)
        stop = n - batch_size + 1 if drop_last else n
        for i in range(0, stop, batch_size):
            j = idx[i : i + batch_size]
            yield self._fmt(self.x[j], dequant), (None if self.y is None else self.y[j])

    def all(self, dequant: bool = False) -> torch.Tensor:
        return self._fmt(self.x, dequant)


def image_data(name="mnist", train=True, device="cpu", classes=None, n=None, seed=0) -> TensorData:
    x, y = _load_raw(name, train)
    if classes is not None:
        m = torch.isin(y, torch.as_tensor(list(classes)))
        x, y = x[m], y[m]
    if n is not None and n < len(x):
        g = torch.Generator().manual_seed(seed)
        j = torch.randperm(len(x), generator=g)[:n]
        x, y = x[j], y[j]
    return TensorData(x, y, image=True, device=device)


def eval_images(name: str, n: int = 5000, device="cpu") -> torch.Tensor:
    """Fixed test subset (seed 0), deterministic dequant. Used for FID reference and OOD."""
    return image_data(name, train=False, device=device, n=n, seed=0).all(dequant=False)


def train_data(cfg: dict, device="cpu") -> TensorData:
    if cfg["data"] == "2d":
        return TensorData(mixture_2d(cfg.get("n_2d", 20000), seed=cfg["data_seed"]), None, image=False, device=device)
    if cfg["data"] == "mnist":
        return image_data("mnist", True, device, classes=cfg.get("classes"))
    raise ValueError(cfg["data"])


def init_noise(n: int, shape, kind: str = "uniform", device="cpu", scale: float = 1.0) -> torch.Tensor:
    """Sampler starting points. uniform -> U[-scale, scale]; gauss -> N(0, I)."""
    if kind == "uniform":
        return (torch.rand(n, *shape, device=device) * 2 - 1) * scale
    if kind == "gauss":
        return torch.randn(n, *shape, device=device)
    raise ValueError(kind)
