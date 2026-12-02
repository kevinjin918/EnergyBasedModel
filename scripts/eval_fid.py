"""FID at each checkpoint (stability over training) + sample grids.

    python scripts/eval_fid.py --run runs/eqm_s0                       # all ckpts, 2000 samples, default sampler
    python scripts/eval_fid.py --run runs/cd_s0 --init buffer --steps 50 --tag buffer
    python scripts/eval_fid.py --run runs/sweep_eta1 --ckpts final --n 500   # CD mini-sweep scoring

-> results/fid_epochs/<run>[__<tag>].json
   {run, model, seed, sampler, init, steps, n, points: [{epoch, fid, nfe, sample_sec}]}
-> results/grids/<run>[__<tag>]_e<epoch>.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from ebm.eval.fid import fid  # noqa: E402
from ebm.utils import RESULTS, Timer, get_device, list_ckpts, load_model, save_json, seed_all  # noqa: E402
from ebm.viz import save_grid  # noqa: E402


def sample_many(model, n, bs=500, **kw):
    xs, nfes = [], []
    for i in range(0, n, bs):
        x, nfe = model.sample(min(bs, n - i), **kw)
        xs.append(x.detach().cpu())
        nfes.append(nfe)
    return torch.cat(xs), sum(nfes) / len(nfes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpts", default="all", help="all | final | comma list of epochs")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--sampler", default=None)
    ap.add_argument("--init", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=123)
    a = ap.parse_args()

    dev = get_device()
    run = Path(a.run)
    eps = list_ckpts(run) if a.ckpts == "all" else (["final"] if a.ckpts == "final" else [int(e) for e in a.ckpts.split(",")])
    name = run.name + (f"__{a.tag}" if a.tag else "")
    out = {"run": run.name, "tag": a.tag, "n": a.n, "points": []}
    for ep in eps:
        model, cfg, epoch = load_model(run, ep, dev)
        kw = dict(steps=a.steps or cfg["sample_steps"], init=a.init or cfg["init"])
        if a.sampler:
            kw["sampler"] = a.sampler
        out.update(model=cfg["model"], seed=cfg["seed"], sampler=a.sampler or model.samplers[0], **kw)
        seed_all(a.seed)
        with Timer(dev) as t:
            x, nfe = sample_many(model, a.n, **kw)
        f = fid(x, dev)
        out["points"].append({"epoch": epoch, "fid": f, "nfe": nfe, "sample_sec": t.sec})
        save_grid(x[:64], RESULTS / "grids" / f"{name}_e{epoch:03d}.png")
        print(f"{name} epoch {epoch}: FID {f:.3f} (nfe {nfe:.1f}, {t.sec:.1f}s)")
    save_json(out, RESULTS / "fid_epochs" / f"{name}.json")


if __name__ == "__main__":
    main()
