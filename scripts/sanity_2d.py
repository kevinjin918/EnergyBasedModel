"""2D sanity checks (spec 2.4 'Setup' checks (i)-(ii), 2.5 '2D', ablation 5(a)/5(d)). CPU is fine.

  (i)  python scripts/sanity_2d.py --true
       Langevin on the TRUE energy -log p: must recover the 0.8/0.2 heavy-mode fraction with enough steps,
       otherwise the sampler is wrong.  -> results/2d/true_energy_langevin.json
  (ii) python scripts/sanity_2d.py --runs runs/2d_cd_s0 runs/2d_eqm_s0 runs/2d_eqme_s0 [--noise 0.03]
       heavy-mode fraction for each trained 2D model; for EqM/EqM-E also ||f|| at the two centers (must be ~0,
       otherwise data and noise are on different scales).  -> results/2d/<run>.json, figures/2d_sanity.pdf
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from make_figures import plot_landscapes  # noqa: E402
from ebm.data import MIX_CENTERS, MIX_STD, MIX_WEIGHTS, heavy_fraction, init_noise, mixture_2d, mixture_2d_logp  # noqa: E402
from ebm.samplers import langevin  # noqa: E402
from ebm.utils import RESULTS, load_model, save_json, seed_all  # noqa: E402

LIM = 2.0


def true_energy_check():
    """Replica exchange helps cold Langevin chains cross the barrier using the same exact energy."""
    temps = torch.tensor([1., 2., 4., 8., 16., 32.]).view(-1, 1, 1)
    root_t = temps.sqrt()
    eta, rounds, local_steps, n = 0.001, 320, 5, 4000
    # The old large-step control reported a spurious heavy fraction when cdist
    # received nonfinite inputs. Record the count of valid endpoints explicitly.
    seed_all(0)
    initial = init_noise(n, (2,), "uniform", scale=LIM)
    unstable, _ = langevin(lambda z: -mixture_2d_logp(z), initial, 100, .05, math.sqrt(.1), clamp=None)
    large_step = dict(seed=0, eta=.05, steps=100, finite_endpoints=int(torch.isfinite(unstable).all(1).sum()))

    # In coordinates y=x/sqrt(T), a shared step gives drift -eta*grad E(x)
    # and noise variance 2*eta*T in each replica's original coordinates.
    def hot_energy(y):
        return -mixture_2d_logp(y * root_t) / temps.squeeze(-1)

    beta = temps.reciprocal().squeeze(-1)
    trials = []
    for seed in range(3):
        seed_all(seed)
        x = init_noise(n * len(temps), (2,), "uniform", scale=LIM).reshape(-1, n, 2)
        cold, _ = langevin(lambda z: -mixture_2d_logp(z), x[0], rounds * local_steps,
                           eta, math.sqrt(2 * eta), clamp=None)
        for i in range(rounds):
            y, _ = langevin(hot_energy, x / root_t, local_steps, eta, math.sqrt(2 * eta), clamp=None)
            x = y * root_t
            energy = -mixture_2d_logp(x)
            lo = torch.arange(i % 2, len(temps) - 1, 2)
            hi = lo + 1
            log_ratio = (beta[lo] - beta[hi]) * (energy[lo] - energy[hi])
            swap = (torch.rand_like(log_ratio).log() < log_ratio).unsqueeze(-1)
            x[lo], x[hi] = torch.where(swap, x[hi], x[lo]), torch.where(swap, x[lo], x[hi])
        sample = x[0]
        if not torch.isfinite(x).all() or not torch.isfinite(cold).all():
            raise ValueError("Non-finite cold-chain coordinates")
        heavy = sample[:, 0] < 0
        row = dict(seed=seed, cold_only=heavy_fraction(cold), heavy_fraction=heavy_fraction(sample),
                   within_mode_std=[sample[mask].std(0).tolist() for mask in (heavy, ~heavy)])
        trials.append(row)
        print(row, flush=True)
    save_json(dict(init="uniform[-2,2]", n=n, eta=eta, temperatures=temps.flatten().tolist(),
                   rounds=rounds, local_steps=local_steps, trials=trials, large_step=large_step),
              RESULTS / "2d" / "true_energy_langevin.json")
    weight = MIX_WEIGHTS[0].item()
    tolerance = 4 * math.sqrt(weight * (1 - weight) / n)
    for row in trials:
        if abs(row["heavy_fraction"] - weight) > tolerance:
            raise ValueError(f"Seed {row['seed']}: tempered heavy fraction outside four binomial standard errors")
        if not np.allclose(row["within_mode_std"], MIX_STD, rtol=.10):
            raise ValueError(f"Seed {row['seed']}: within-mode spread differs by more than 10%")



def grid(n=81):
    t = torch.linspace(-LIM, LIM, n)
    X, Y = torch.meshgrid(t, t, indexing="xy")
    return X, Y, torch.stack([X.flatten(), Y.flatten()], 1)


def landscape(model, pts):
    """What to contour: energy if one exists, else ||f|| (implicit EqM)."""
    with torch.no_grad():
        if model.kind == "eqm":
            return model.net(pts).norm(dim=1), r"$\|f_\theta\|$"
        return model.energy(pts), r"$E_\theta$"


def save_panel(panel, path):
    """Store the numeric arrays compactly; keep the per-run summary JSON human-readable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(panel, separators=(",", ":"), allow_nan=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--true", action="store_true")
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--noise", type=float, default=None, help="EqM sampler noise (ablation 5(d))")
    ap.add_argument("--out", default="figures/2d_sanity.pdf")
    a = ap.parse_args()
    if a.true:
        true_energy_check()
    if not a.runs:
        return
    X, _, pts = grid()
    # Compact plot inputs let a fresh checkout draw the figure without model checkpoints.
    panel_dir = RESULTS / "landscapes"
    truth = (-mixture_2d_logp(pts)).clamp(max=40).view(X.shape)

    def panel(title, values, samples):
        return dict(title=title, axis=X[0].tolist(), values=np.round(values.detach().double().numpy(), 4).tolist(),
                    samples=np.round(samples[:500].detach().double().numpy(), 4).tolist())

    reference = panel(r"True $-\log p$", truth, mixture_2d(500))
    save_panel(reference, panel_dir / "truth.json")
    panels = [reference]
    for run in a.runs:
        model, cfg, epoch = load_model(Path(run), "final", "cpu")
        seed_all(0)
        kw = {"noise": a.noise} if (a.noise is not None and cfg["model"] in ("eqm", "eqme")) else {}
        x, nfe = model.sample(a.n, **kw)
        if not torch.isfinite(x).all():
            raise ValueError(f"{run}: non-finite samples")
        hf = heavy_fraction(x)
        res = {"run": Path(run).name, "model": cfg["model"], "seed": cfg["seed"], "heavy_fraction": hf, "nfe": nfe,
               "noise": a.noise, "n": len(x), "epoch": epoch,
               "within_mode_std": [x[mask].std(0).tolist() if mask.sum() > 1 else None
                                   for mask in (x[:, 0] < 0, x[:, 0] >= 0)]}
        if cfg["model"] in ("eqm", "eqme"):
            res["f_norm_at_centers"] = model.field(MIX_CENTERS.clone()).norm(dim=1).tolist()
        tag = "" if a.noise is None else f"__noise{a.noise}"
        save_json(res, RESULTS / "2d" / f"{Path(run).name}{tag}.json")
        print(res)
        z, label = landscape(model, pts)
        display_name = {"cd": "CD", "eqm": "EqM", "eqme": "EqM-E"}[cfg["model"]]
        record = panel(f"{display_name} {label}", z.view(X.shape), x)
        record["heavy_fraction"] = hf
        if a.noise is not None:
            record["title"] += f" (noise {a.noise})"
        save_panel(record, panel_dir / f"{Path(run).name}{tag}.json")
        panels.append(record)
    plot_landscapes(panels, Path(a.out))
    print("saved", a.out)


if __name__ == "__main__":
    main()
