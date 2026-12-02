"""Samplers. Every sampler returns (x, nfe) where nfe is the MEAN number of network evaluations
per sample, so samplers can be compared at equal compute (spec 2.3 'Samplers').

  langevin           x <- x - eta * clip(grad E(x)) + sigma * xi        (CNN energy / 2D MLP energy)
  gradient_descent   x <- x - eta * g(x)  [+ Nesterov momentum] [+ adaptive stop] [+ noise]  (EqM / EqM-E)
  (block Gibbs for the RBM lives in ebm/rbm.py)
"""
from __future__ import annotations

import math
from typing import Callable

import torch


def langevin(energy_fn: Callable, x: torch.Tensor, steps: int, eta: float, sigma: float,
             clip: float | None = None, clamp: tuple | None = (-1.0, 1.0)):
    """energy_fn: x -> (B,) energies. Gradient is clipped per pixel BEFORE the step (IGEBM recipe)."""
    x = x.detach()
    for _ in range(steps):
        x.requires_grad_(True)
        with torch.enable_grad():
            g, = torch.autograd.grad(energy_fn(x).sum(), x)
        if clip is not None:
            g = g.clamp(-clip, clip)
        x = (x - eta * g + sigma * torch.randn_like(x)).detach()
        if clamp is not None:
            x = x.clamp(*clamp)
    return x, float(steps)


def gradient_descent(field_fn: Callable, x: torch.Tensor, steps: int, eta: float,
                     nesterov: bool = False, momentum: float = 0.3,
                     tau: float | None = None, noise: float = 0.0, clamp: tuple | None = None):
    """field_fn: x -> g(x) (same shape as x); f for implicit EqM, grad E for EqM-E.

    nesterov: v <- mu v - eta g(x + mu v); x <- x + v. (Spec: halve eta when using it; the caller does that.)
    tau:      adaptive compute; sample i stops when ||g(x_i)|| / sqrt(d) < tau. `steps` is then the cap.
    noise:    std of Gaussian noise added per step (ablation 5(d), 0.03).
    """
    x = x.detach().clone()
    n = x.shape[0]
    d = x[0].numel()
    v = torch.zeros_like(x)
    active = torch.ones(n, dtype=torch.bool, device=x.device)
    nfe = torch.zeros(n, device=x.device)
    for _ in range(steps):
        idx = active.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            break
        xa = x[idx]
        look = xa + momentum * v[idx] if nesterov else xa
        g = field_fn(look).detach()
        nfe[idx] += 1
        if tau is not None:
            done = g.flatten(1).norm(dim=1) / math.sqrt(d) < tau
            if done.any():
                active[idx[done]] = False
                keep = ~done
                idx, xa, g = idx[keep], xa[keep], g[keep]
                if idx.numel() == 0:
                    break
        if nesterov:
            v[idx] = momentum * v[idx] - eta * g
            xa = xa + v[idx]
        else:
            xa = xa - eta * g
        if noise > 0:
            xa = xa + noise * torch.randn_like(xa)
        if clamp is not None:
            xa = xa.clamp(*clamp)
        x[idx] = xa
    return x, nfe.mean().item()
