"""Networks shared across objectives (spec 2.3 'Architectures').

  MLP2D       3-layer MLP, width 128, SiLU; out_dim=1 (energy) or 2 (vector field)
  CNNEnergy   6 conv layers, SiLU, no batch-norm, scalar output; optional spectral norm on every layer
  UNet        time-UNconditional U-Net, width 64, GroupNorm, output shape = input shape (~3M params)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


class MLP2D(nn.Module):
    def __init__(self, out_dim: int = 1, width: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, out_dim),
        )
        self.out_dim = out_dim

    def forward(self, x):
        y = self.net(x)
        return y.squeeze(-1) if self.out_dim == 1 else y


class CNNEnergy(nn.Module):
    def __init__(self, width: int = 64, sn: bool = True, in_ch: int = 1):
        super().__init__()
        w = width
        chans = [in_ch, w, w, 2 * w, 2 * w, 4 * w, 4 * w]
        strides = [1, 2, 1, 2, 1, 2]  # 32 -> 16 -> 8 -> 4
        wrap = spectral_norm if sn else (lambda m: m)
        layers = []
        for cin, cout, s in zip(chans[:-1], chans[1:], strides):
            layers += [wrap(nn.Conv2d(cin, cout, 3, stride=s, padding=1)), nn.SiLU()]
        self.conv = nn.Sequential(*layers)
        self.head = wrap(nn.Linear(4 * w * 4 * 4, 1))

    def forward(self, x):
        return self.head(self.conv(x).flatten(1)).squeeze(-1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, groups=8):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(groups, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(groups, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class Down(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    """No time / noise-level input: that is what makes EqM an energy-landscape model."""

    def __init__(self, in_ch=1, width=64, mults=(1, 2, 2), nblocks=2, groups=8):
        super().__init__()
        self.inp = nn.Conv2d(in_ch, width, 3, padding=1)
        chs, c = [width], width
        self.down = nn.ModuleList()
        for i, m in enumerate(mults):
            for _ in range(nblocks):
                self.down.append(ResBlock(c, width * m, groups))
                c = width * m
                chs.append(c)
            if i < len(mults) - 1:
                self.down.append(Down(c))
                chs.append(c)
        self.mid = nn.Sequential(ResBlock(c, c, groups), ResBlock(c, c, groups))
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            for _ in range(nblocks + 1):
                self.up.append(ResBlock(c + chs.pop(), width * m, groups))
                c = width * m
            if i > 0:
                self.up.append(Up(c))
        self.out = nn.Sequential(nn.GroupNorm(groups, c), nn.SiLU(), nn.Conv2d(c, in_ch, 3, padding=1))

    def forward(self, x):
        h = self.inp(x)
        hs = [h]
        for m in self.down:
            h = m(h)
            hs.append(h)
        h = self.mid(h)
        for m in self.up:
            h = m(h) if isinstance(m, Up) else m(torch.cat([h, hs.pop()], 1))
        return self.out(h)
