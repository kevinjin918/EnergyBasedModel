"""The four models behind ONE interface ("same data, different loss and network head"):

    model.loss(x)            -> (scalar loss, dict of floats to log)
    model.score(x)           -> (B,) OOD score, HIGHER = more out-of-distribution
                                (RBM free energy, CNN energy, EqM-E energy, implicit-EqM ||f||)
    model.sample(n, steps, sampler=..., init=...) -> (x, nfe)
    model.samplers           -> names accepted by sample()

Kinds: 'rbm' (GB-RBM, CD-k), 'cd' (deep energy, persistent CD + Langevin),
       'eqm' (implicit EqM), 'eqme' (explicit EqM-E).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import samplers as S
from .data import init_noise
from .nets import CNNEnergy, MLP2D, UNet


class EBM(nn.Module):
    kind = "base"
    samplers: tuple = ()

    def __init__(self, cfg: dict, shape: tuple):
        super().__init__()
        self.cfg = cfg
        self.shape = tuple(shape)
        self.is_image = len(self.shape) == 3

    @property
    def device(self):
        return next(self.parameters()).device

    def default_steps(self) -> int:
        return self.cfg["sample_steps"]


# ============================================================================ GB-RBM
class RBM(EBM):
    kind = "rbm"
    samplers = ("gibbs",)

    def __init__(self, cfg, shape):
        super().__init__(cfg, shape)
        nv = int(torch.tensor(shape).prod())
        nh = cfg["rbm_hidden"]
        self.sigma = cfg["rbm_sigma"]
        self.W = nn.Parameter(0.01 * torch.randn(nv, nh))
        self.b = nn.Parameter(torch.zeros(nh))  # hidden bias
        self.c = nn.Parameter(torch.zeros(nv))  # visible bias

    def free_energy(self, v):
        v = v.flatten(1)
        s2 = self.sigma**2
        return ((v - self.c) ** 2).sum(1) / (2 * s2) - F.softplus(self.b + v @ self.W / s2).sum(1)

    def gibbs(self, v, k):
        """k block-Gibbs sweeps v -> h -> v. Returns (last sample, last mean of p(v|h))."""
        v = v.flatten(1)
        s2 = self.sigma**2
        mean = v
        for _ in range(k):
            h = torch.bernoulli(torch.sigmoid(self.b + v @ self.W / s2))
            mean = self.c + h @ self.W.t()
            v = mean + self.sigma * torch.randn_like(mean)
        return v, mean

    def loss(self, x):
        with torch.no_grad():
            v_neg, _ = self.gibbs(x, self.cfg["cd_k"])  # CD-k: chain started at the data
        f_pos, f_neg = self.free_energy(x), self.free_energy(v_neg)
        loss = f_pos.mean() - f_neg.mean()
        return loss, {"F_pos": f_pos.mean().item(), "F_neg": f_neg.mean().item()}

    def score(self, x):
        return self.free_energy(x)

    @torch.no_grad()
    def sample(self, n, steps=None, sampler="gibbs", init="uniform", **kw):
        steps = steps or self.default_steps()
        v = init_noise(n, self.shape, init, self.device)
        _, mean = self.gibbs(v, steps)
        return mean.view(n, *self.shape).clamp(-1, 1), float(steps)


# ============================================================================ deep EBM, persistent CD
class CDEnergy(EBM):
    kind = "cd"
    samplers = ("langevin",)

    def __init__(self, cfg, shape):
        super().__init__(cfg, shape)
        self.net = CNNEnergy(cfg["cnn_width"], sn=cfg["spectral_norm"]) if self.is_image else MLP2D(1)
        self.register_buffer("buffer", init_noise(cfg["buffer_size"], shape, "uniform", scale=cfg["init_scale"]))

    def energy(self, x):
        return self.net(x)

    def _clamp(self):
        return (-1.0, 1.0) if self.cfg["clamp"] else None

    def langevin(self, x, steps):
        was = self.training
        self.eval()  # freezes spectral-norm power iteration during the chain
        for p in self.parameters():
            p.requires_grad_(False)
        try:
            x, nfe = S.langevin(self.energy, x, steps, self.cfg["ld_eta"], self.cfg["ld_sigma"],
                                clip=self.cfg["ld_clip"], clamp=self._clamp())
        finally:
            for p in self.parameters():
                p.requires_grad_(True)
            self.train(was)
        return x, nfe

    def loss(self, x):
        B = x.shape[0]
        idx = torch.randint(0, self.buffer.shape[0], (B,), device=x.device)
        x0 = self.buffer[idx].clone()
        reinit = torch.rand(B, device=x.device) < self.cfg["reinit_prob"]
        x0[reinit] = init_noise(int(reinit.sum()), self.shape, "uniform", x.device, self.cfg["init_scale"])
        x_neg, _ = self.langevin(x0, self.cfg["cd_steps"])
        self.buffer[idx] = x_neg.detach()
        e_pos, e_neg = self.energy(x), self.energy(x_neg)  # negatives detached: no grad through the sampler
        reg = self.cfg["cd_alpha"] * (e_pos**2 + e_neg**2).mean()
        loss = e_pos.mean() - e_neg.mean() + reg
        # NB: the gap is NOT a health check (it converges to 1/(2 alpha) regardless). Judge CD by samples.
        return loss, {"E_pos": e_pos.mean().item(), "E_neg": e_neg.mean().item()}

    def score(self, x):
        return self.energy(x)

    def sample(self, n, steps=None, sampler="langevin", init="uniform", **kw):
        steps = steps or self.default_steps()
        if init == "buffer":
            idx = torch.randint(0, self.buffer.shape[0], (n,), device=self.device)
            x0 = self.buffer[idx].clone()
        else:
            x0 = init_noise(n, self.shape, init, self.device, self.cfg["init_scale"])
        return self.langevin(x0, steps)


# ============================================================================ Equilibrium Matching
def c_gamma(gamma, kind="truncated", a=0.8, b=4.0):
    if kind == "linear":
        return 1 - gamma
    tail = (1 - gamma) / (1 - a)
    if kind == "truncated":
        return torch.where(gamma <= a, torch.ones_like(gamma), tail)
    if kind == "piecewise":
        return torch.where(gamma <= a, b - (b - 1) / a * gamma, tail)
    raise ValueError(kind)


class EqM(EBM):
    """Implicit (explicit=False): the net output f(x) IS the gradient field.
    Explicit (EqM-E): E(x) = <x, f(x)>, and grad_x E is regressed onto the same target."""

    kind = "eqm"
    samplers = ("gd", "nesterov", "adaptive")

    def __init__(self, cfg, shape, explicit=False):
        super().__init__(cfg, shape)
        self.explicit = explicit
        self.kind = "eqme" if explicit else "eqm"
        if self.is_image:
            self.net = UNet(shape[0], cfg["unet_width"], tuple(cfg["unet_mults"]), cfg["unet_blocks"])
        else:
            self.net = MLP2D(2)

    def energy(self, x):
        assert self.explicit, "implicit EqM has no scalar energy"
        return (x * self.net(x)).flatten(1).sum(1)

    def field(self, x, create_graph=False):
        if not self.explicit:
            return self.net(x)
        with torch.enable_grad():
            x = x if x.requires_grad else x.detach().requires_grad_(True)
            g, = torch.autograd.grad(self.energy(x).sum(), x, create_graph=create_graph)
        return g

    def loss(self, x):
        cfg = self.cfg
        B = x.shape[0]
        gamma = torch.rand(B, *([1] * (x.dim() - 1)), device=x.device)
        eps = torch.randn_like(x)
        xg = gamma * x + (1 - gamma) * eps
        target = cfg["eqm_lambda"] * (eps - x) * c_gamma(gamma, cfg["eqm_c"], cfg["eqm_a"], cfg["eqm_b"])
        pred = self.field(xg, create_graph=True)
        loss = ((pred - target) ** 2).mean()
        return loss, {}

    def score(self, x):
        if self.explicit:
            return self.energy(x)
        return self.net(x).flatten(1).norm(dim=1)

    def sample(self, n, steps=None, sampler="gd", init="uniform", eta=None, tau=None, noise=None, **kw):
        cfg = self.cfg
        steps = steps or self.default_steps()
        eta = eta or cfg["gd_eta"]
        noise = cfg["gd_noise"] if noise is None else noise
        x0 = init_noise(n, self.shape, init, self.device, cfg["init_scale"])
        field = lambda z: self.field(z).detach()
        with torch.no_grad():
            if sampler == "gd":
                return S.gradient_descent(field, x0, steps, eta, noise=noise)
            if sampler == "nesterov":
                return S.gradient_descent(field, x0, steps, eta / 2, nesterov=True,
                                          momentum=cfg["nesterov_mu"], noise=noise)
            if sampler == "adaptive":
                return S.gradient_descent(field, x0, steps, eta, tau=tau or cfg["adaptive_tau"], noise=noise)
        raise ValueError(sampler)


# ============================================================================ factory
def build_model(cfg: dict, shape: tuple) -> EBM:
    k = cfg["model"]
    if k == "rbm":
        return RBM(cfg, shape)
    if k == "cd":
        return CDEnergy(cfg, shape)
    if k in ("eqm", "eqme"):
        return EqM(cfg, shape, explicit=(k == "eqme"))
    raise ValueError(k)
