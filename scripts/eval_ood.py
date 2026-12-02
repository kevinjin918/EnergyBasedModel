"""OOD AUROC for MNIST-vs-FashionMNIST and MNIST-vs-KMNIST (5000 test images each).

    python scripts/eval_ood.py --run runs/eqme_s0

-> results/ood/<run>.json  {run, model, seed, epoch, score, pairs: {fashion: {auroc, fpr, tpr}, kmnist: {...}}}
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ebm.data import eval_images  # noqa: E402
from ebm.eval.ood import auroc, scores  # noqa: E402
from ebm.utils import RESULTS, get_device, load_model, save_json  # noqa: E402

SCORE_NAME = {"rbm": "free energy", "cd": "CNN energy", "eqme": "EqM-E energy", "eqm": "||f(x)||"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="final")
    ap.add_argument("--n", type=int, default=5000)
    a = ap.parse_args()
    dev = get_device()
    model, cfg, epoch = load_model(Path(a.run), a.ckpt, dev)
    s_in = scores(model, eval_images("mnist", a.n))
    out = {"run": Path(a.run).name, "model": cfg["model"], "seed": cfg["seed"], "epoch": epoch,
           "score": SCORE_NAME[cfg["model"]], "pairs": {}}
    for name in ("fashion", "kmnist"):
        r = auroc(s_in, scores(model, eval_images(name, a.n)))
        out["pairs"][name] = r
        print(f"MNIST vs {name}: AUROC {r['auroc']:.4f}")
    save_json(out, RESULTS / "ood" / f"{Path(a.run).name}.json")


if __name__ == "__main__":
    main()
