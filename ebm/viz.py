from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402


def save_grid(x: torch.Tensor, path: Path, nrow: int = 8):
    """x in [-1,1], (B,1,H,W)."""
    from torchvision.utils import save_image

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_image((x.clamp(-1, 1) + 1) / 2, str(path), nrow=nrow, padding=1)


def save_scatter(x: torch.Tensor, path: Path, lim: float = 2.0):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    x = x.detach().cpu()
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.scatter(x[:, 0], x[:, 1], s=1, alpha=0.4)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_preview(model, path: Path):
    n = 64 if model.is_image else 2000
    x, _ = model.sample(n)
    (save_grid if model.is_image else save_scatter)(x, path)
