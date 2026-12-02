"""FID on the 128-d penultimate features of our own MNIST classifier (spec 2.5 'Sample quality').

The classifier (assets/mnist_classifier.pt) and the reference statistics (assets/fid_ref_mnist_test5000.npz,
5000 fixed MNIST test images) are trained/computed ONCE by scripts/train_classifier.py and committed,
so every teammate's FID numbers are comparable. Do not retrain them after results start coming in.
Absolute values are NOT comparable to published (Inception) FIDs; only method-to-method comparisons are.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy import linalg

ASSETS = Path(__file__).resolve().parents[2] / "assets"
CLS_PATH = ASSETS / "mnist_classifier.pt"
REF_PATH = ASSETS / "fid_ref_mnist_test5000.npz"


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()

        def blk(cin, cout):
            return [nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(), nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(),
                    nn.MaxPool2d(2)]

        self.conv = nn.Sequential(*blk(1, 32), *blk(32, 64), *blk(64, 128))  # 32 -> 4
        self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 16, 128), nn.ReLU())
        self.out = nn.Linear(128, 10)

    def features(self, x):
        return self.fc(self.conv(x))

    def forward(self, x):
        return self.out(self.features(x))


_CACHE = {}


def load_classifier(device) -> Classifier:
    key = str(device)
    if key not in _CACHE:
        m = Classifier()
        m.load_state_dict(torch.load(CLS_PATH, map_location="cpu"))
        _CACHE[key] = m.to(device).eval()
    return _CACHE[key]


@torch.no_grad()
def features(x: torch.Tensor, device, bs: int = 500) -> np.ndarray:
    clf = load_classifier(device)
    out = [clf.features(x[i : i + bs].to(device).clamp(-1, 1)).float().cpu().double() for i in range(0, len(x), bs)]
    return torch.cat(out).numpy()


def stats(f: np.ndarray):
    return f.mean(0), np.cov(f, rowvar=False)


def frechet(mu1, s1, mu2, s2) -> float:
    diff = mu1 - mu2
    covmean = linalg.sqrtm(s1 @ s2)
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((s1 + off) @ (s2 + off))
    covmean = covmean.real
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def reference_stats():
    d = np.load(REF_PATH)
    return d["mu"], d["sigma"]


def fid(samples: torch.Tensor, device) -> float:
    """samples: (N,1,32,32) in [-1,1]. Spec: N = 2000 (500 for the CD sweep)."""
    if not torch.isfinite(samples).all():
        return float("nan")
    mu, s = stats(features(samples, device))
    mu_r, s_r = reference_stats()
    return frechet(mu, s, mu_r, s_r)
