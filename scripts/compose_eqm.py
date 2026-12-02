"""Ablation 5(e): compose two class-conditional EqM models by summing their fields.

    python train.py --config configs/eqm.yaml --set classes=[0] name=eqm_c0
    python train.py --config configs/eqm.yaml --set classes=[1] name=eqm_c1
    python scripts/compose_eqm.py --runs runs/eqm_c0 runs/eqm_c1

-> results/compose/<a>+<b>.png  (rows: model A alone, model B alone, A+B)
TODO(EqM owner): decide what "class-conditional" means for the report (single class vs. class sets),
and whether to weight the fields; [3] Sec. on compositionality is the reference.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from ebm.data import init_noise  # noqa: E402
from ebm.samplers import gradient_descent  # noqa: E402
from ebm.utils import RESULTS, get_device, load_model, seed_all  # noqa: E402
from ebm.viz import save_grid  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs=2, required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--init", default="gauss", help="sampler start: gauss (N(0,I), matches training noise) or uniform")
    a = ap.parse_args()
    dev = get_device()
    (ma, cfg, _), (mb, _, _) = [load_model(Path(r), "final", dev) for r in a.runs]
    x0 = init_noise(a.n, ma.shape, a.init, dev)
    rows = []
    for field in (ma.field, mb.field, lambda z: ma.field(z) + mb.field(z)):
        seed_all(0)
        with torch.no_grad():
            x, _ = gradient_descent(lambda z: field(z).detach(), x0, a.steps, cfg["gd_eta"])
        rows.append(x.cpu())
    name = f"{Path(a.runs[0]).name}+{Path(a.runs[1]).name}"
    save_grid(torch.cat(rows), RESULTS / "compose" / f"{name}.png", nrow=a.n)
    print("saved", RESULTS / "compose" / f"{name}.png")


if __name__ == "__main__":
    main()
