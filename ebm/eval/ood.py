"""OOD: AUROC of model.score (higher = more OOD) for MNIST test (in, label 0) vs X test (out, label 1)."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve


@torch.no_grad()
def scores(model, x: torch.Tensor, bs: int = 500) -> np.ndarray:
    dev = model.device
    return torch.cat([model.score(x[i : i + bs].to(dev)).detach().float().cpu() for i in range(0, len(x), bs)]).numpy()


def auroc(s_in: np.ndarray, s_out: np.ndarray, n_curve: int = 200) -> dict:
    y = np.r_[np.zeros(len(s_in)), np.ones(len(s_out))]
    s = np.r_[s_in, s_out]
    ok = np.isfinite(s)
    if not ok.all():
        s = np.where(ok, s, np.nanmax(s[ok]) if ok.any() else 0.0)
    fpr, tpr, _ = roc_curve(y, s)
    grid = np.linspace(0, 1, n_curve)
    return {"auroc": float(roc_auc_score(y, s)), "fpr": grid.tolist(), "tpr": np.interp(grid, fpr, tpr).tolist()}
