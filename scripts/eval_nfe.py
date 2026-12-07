"""Quality vs compute: FID as a function of NFE (spec 2.5).

    python scripts/eval_nfe.py --run runs/rbm_cd1_s0                    # gibbs  {10..1000}
    python scripts/eval_nfe.py --run runs/cd_s0                         # langevin {10..1000}
    python scripts/eval_nfe.py --run runs/eqm_s0                        # gd {5..200} + nesterov + adaptive points
    python scripts/eval_nfe.py --run runs/eqm_s0 --noise 0.03 --tag noise   # ablation 5(d)

-> results/fid_nfe/<run>[__<tag>].json
   {run, model, seed, points: [{sampler, steps, nfe, fid, sample_sec}]}
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ebm.eval.fid import fid  # noqa: E402
from ebm.utils import RESULTS, Timer, get_device, load_model, save_json, seed_all  # noqa: E402
from eval_fid import sample_many  # noqa: E402

MCMC_BUDGETS = [10, 20, 50, 100, 200, 400, 1000]
GD_BUDGETS = [5, 10, 20, 50, 100, 200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="final")
    ap.add_argument("--budgets", default=None, help="comma list; default per spec")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--init", default=None)
    ap.add_argument("--noise", type=float, default=None, help="EqM only: per-step noise std")
    ap.add_argument("--no-extras", action="store_true", help="EqM: skip nesterov/adaptive single points")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    dev = get_device()
    model, cfg, epoch = load_model(Path(a.run), a.ckpt, dev)
    eqm = cfg["model"] in ("eqm", "eqme")
    budgets = [int(b) for b in a.budgets.split(",")] if a.budgets else (GD_BUDGETS if eqm else MCMC_BUDGETS)
    init = a.init or cfg["init"]
    jobs = [(model.samplers[0], b, {}) for b in budgets]
    if eqm and not a.no_extras:
        jobs += [("nesterov", cfg["sample_steps"], {}), ("adaptive", max(budgets), {})]
    out = {"run": Path(a.run).name, "model": cfg["model"], "seed": cfg["seed"], "epoch": epoch, "init": init,
           "n": a.n,
           "noise": a.noise, "points": []}
    for sampler, steps, kw in jobs:
        if eqm and a.noise is not None:
            kw["noise"] = a.noise
        seed_all(123)
        with Timer(dev) as t:
            x, nfe = sample_many(model, a.n, sampler=sampler, steps=steps, init=init, **kw)
        f = fid(x, dev)
        out["points"].append({"sampler": sampler, "steps": steps, "nfe": nfe, "fid": f, "sample_sec": t.sec})
        print(f"{sampler:9s} steps={steps:5d} nfe={nfe:7.1f} FID={f:.3f}")
    name = Path(a.run).name + (f"__{a.tag}" if a.tag else "")
    save_json(out, RESULTS / "fid_nfe" / f"{name}.json")


if __name__ == "__main__":
    main()
