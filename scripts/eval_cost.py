"""Cost: wall-clock training sec/epoch (from meta.json) and sampling sec per 1000 images, same GPU.

    python scripts/eval_cost.py --run runs/cd_s0

-> results/cost/<run>.json {run, model, device, sec_per_epoch, sample_sec_per_1000, steps, nfe}
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ebm.utils import RESULTS, Timer, device_name, get_device, load_json, load_model, save_json  # noqa: E402
from eval_fid import sample_many  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args()
    dev = get_device()
    run = Path(a.run)
    model, cfg, _ = load_model(run, "final", dev)
    steps = a.steps or cfg["sample_steps"]
    sample_many(model, 100, steps=steps)  # warm-up
    with Timer(dev) as t:
        _, nfe = sample_many(model, 1000, steps=steps)
    meta = load_json(run / "meta.json")
    out = {"run": run.name, "model": cfg["model"], "device": device_name(dev), "train_device": meta["device"],
           "sec_per_epoch": meta["sec_per_epoch"], "sample_sec_per_1000": t.sec, "steps": steps, "nfe": nfe,
           "n_params": meta["n_params"]}
    print(out)
    save_json(out, RESULTS / "cost" / f"{run.name}.json")


if __name__ == "__main__":
    main()
