"""EqM step-size sweep: FID vs GD steps for several eta (ablation 5(c), decay functions).

Why: c(gamma) sets the field's magnitude near the noise. Truncated/linear have c(0)=1, piecewise (b=4) has
c(0)=4, so the paper's eta=0.02 is effectively 4x larger for piecewise. This checks whether a smaller eta
rescues it.

    python scripts/eqm_eta_sweep.py --run runs/eqm_piecewise_s0 --init gauss --etas 0.005,0.01,0.02

(--init gauss matters: runs trained before Dec 2 have init: uniform in their saved config.json.)

Each (eta) runs ONE noiseless GD trajectory per sample and measures FID at every checkpoint step; with no
noise this equals separate runs of each length from the same init. NFE comes from the sampler.
-> results/fid_nfe/<run>__eta<eta>.json, one file per eta so make_figures.py plots each as its own curve
   {run, model, seed, epoch, init, noise, eta, points: [{sampler, steps, nfe, fid, sample_sec}]}
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from ebm import samplers as S  # noqa: E402
from ebm.data import init_noise  # noqa: E402
from ebm.eval.fid import fid  # noqa: E402
from ebm.utils import RESULTS, Timer, get_device, load_model, save_json, seed_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="final")
    ap.add_argument("--etas", default="0.005,0.01,0.02")
    ap.add_argument("--steps", default="25,50,100,200,400")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=500)
    ap.add_argument("--init", default=None)
    a = ap.parse_args()

    dev = get_device()
    model, cfg, epoch = load_model(Path(a.run), a.ckpt, dev)
    assert cfg["model"] in ("eqm", "eqme"), "EqM models only"
    init = a.init or cfg["init"]
    marks = sorted(int(s) for s in a.steps.split(","))
    field = lambda z: model.field(z).detach()  # noqa: E731
    for eta in (float(e) for e in a.etas.split(",")):
        out = {"run": Path(a.run).name, "model": cfg["model"], "seed": cfg["seed"], "epoch": epoch, "init": init,
               "noise": None, "eta": eta, "points": []}
        seed_all(123)
        xs = [init_noise(min(a.bs, a.n - i), model.shape, init, dev, cfg["init_scale"]) for i in range(0, a.n, a.bs)]
        nfe = torch.zeros(len(xs))
        done, sec = 0, 0.0
        for m in marks:
            with Timer(dev) as t, torch.no_grad():
                for j, x in enumerate(xs):
                    xs[j], k = S.gradient_descent(field, x, m - done, eta)
                    nfe[j] += k
            sec += t.sec
            done = m
            f = fid(torch.cat([x.cpu() for x in xs]), dev)
            out["points"].append({"sampler": "gd", "steps": m, "nfe": float(nfe.mean()), "fid": f,
                                  "sample_sec": sec})
            print(f"eta={eta:<6} steps={m:4d} nfe={float(nfe.mean()):6.1f} FID={f:.2f}", flush=True)
        save_json(out, RESULTS / "fid_nfe" / f"{Path(a.run).name}__eta{eta:g}.json")


if __name__ == "__main__":
    main()
