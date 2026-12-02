"""2D sanity checks (spec 2.4 'Setup' checks (i)-(ii), 2.5 '2D', ablation 5(a)/5(d)). CPU is fine.

  (i)  python scripts/sanity_2d.py --true
       Langevin on the TRUE energy -log p: must recover the 0.8/0.2 heavy-mode fraction with enough steps,
       otherwise the sampler is wrong.  -> results/2d/true_energy_langevin.json
       NOTE (open question for the team): the two modes are 2 apart with std 0.125, so the barrier at x=0
       is ~32 nats; a small-step ULA started from symmetric noise essentially never crosses it, and the
       fraction you see is the basin-of-attraction split (~0.5) rather than 0.8. Try larger eta / longer
       chains / annealing and REPORT what it takes -- that is itself a finding about Langevin samplers.

  (ii) python scripts/sanity_2d.py --runs runs/2d_cd_s0 runs/2d_eqm_s0 runs/2d_eqme_s0 [--noise 0.03]
       heavy-mode fraction for each trained 2D model; for EqM/EqM-E also ||f|| at the two centers (must be ~0,
       otherwise data and noise are on different scales).  -> results/2d/<run>.json, figures/2d_sanity.pdf
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from ebm.data import MIX_CENTERS, heavy_fraction, init_noise, mixture_2d_logp  # noqa: E402
from ebm.samplers import langevin  # noqa: E402
from ebm.utils import RESULTS, load_model, save_json, seed_all  # noqa: E402

LIM = 2.0


def true_energy_check(seed=0):
    out = {"init": "uniform[-2,2]", "points": []}
    for eta in (0.001, 0.01, 0.05):
        for steps in (100, 1000, 10000):
            seed_all(seed)
            x0 = init_noise(4000, (2,), "uniform", scale=LIM)
            x, _ = langevin(lambda z: -mixture_2d_logp(z), x0, steps, eta, math.sqrt(2 * eta), clip=None, clamp=None)
            hf = heavy_fraction(x)
            out["points"].append({"eta": eta, "steps": steps, "heavy_fraction": hf})
            print(f"true energy | eta={eta:<6} steps={steps:<6} heavy fraction={hf:.3f} (truth 0.8)")
    save_json(out, RESULTS / "2d" / "true_energy_langevin.json")


def grid(n=200):
    t = torch.linspace(-LIM, LIM, n)
    X, Y = torch.meshgrid(t, t, indexing="xy")
    return X, Y, torch.stack([X.flatten(), Y.flatten()], 1)


def landscape(model, pts):
    """What to contour: energy if one exists, else ||f|| (implicit EqM)."""
    with torch.no_grad():
        if model.kind == "eqm":
            return model.net(pts).norm(dim=1), r"$\|f_\theta\|$"
        return model.energy(pts), r"$E_\theta$"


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
    X, Y, pts = grid()
    fig, axes = plt.subplots(1, 1 + len(a.runs), figsize=(3.2 * (1 + len(a.runs)), 3.2), squeeze=False)
    axes = axes[0]
    axes[0].contourf(X, Y, (-mixture_2d_logp(pts)).clamp(max=40).view(X.shape), levels=30, cmap="viridis")
    axes[0].set_title(r"true $-\log p$")
    for ax, run in zip(axes[1:], a.runs):
        model, cfg, epoch = load_model(Path(run), "final", "cpu")
        seed_all(0)
        kw = {"noise": a.noise} if (a.noise is not None and cfg["model"] in ("eqm", "eqme")) else {}
        x, nfe = model.sample(a.n, **kw)
        hf = heavy_fraction(x)
        res = {"run": Path(run).name, "model": cfg["model"], "seed": cfg["seed"], "heavy_fraction": hf, "nfe": nfe,
               "noise": a.noise}
        if cfg["model"] in ("eqm", "eqme"):
            res["f_norm_at_centers"] = model.field(MIX_CENTERS.clone()).norm(dim=1).tolist()
        tag = "" if a.noise is None else f"__noise{a.noise}"
        save_json(res, RESULTS / "2d" / f"{Path(run).name}{tag}.json")
        print(res)
        z, label = landscape(model, pts)
        ax.contourf(X, Y, z.view(X.shape).detach(), levels=30, cmap="viridis")
        ax.scatter(x[:, 0], x[:, 1], s=1, c="w", alpha=0.3)
        ax.set_title(f"{cfg['model']} {label}\nheavy frac {hf:.2f}")
    for ax in axes:
        ax.set_xlim(-LIM, LIM)
        ax.set_ylim(-LIM, LIM)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
