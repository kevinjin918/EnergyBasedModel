"""Train the frozen FID feature classifier (>= 99% MNIST test acc) and cache reference stats.

    python scripts/train_classifier.py          # writes assets/mnist_classifier.pt + assets/fid_ref_mnist_test5000.npz

Run ONCE, commit the assets, never retrain after FID numbers exist.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from ebm.data import eval_images, image_data  # noqa: E402
from ebm.eval import fid as FID  # noqa: E402
from ebm.utils import get_device, seed_all  # noqa: E402


def main(epochs=5):
    seed_all(0)
    dev = get_device()
    tr = image_data("mnist", True, dev)
    te = image_data("mnist", False, dev)
    m = FID.Classifier().to(dev)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * (len(tr) // 128))
    for ep in range(epochs):
        m.train()
        for x, y in tr.batches(128, dequant=True):
            x = torch.roll(x, shifts=tuple(torch.randint(-2, 3, (2,)).tolist()), dims=(2, 3))  # light shift aug
            loss = F.cross_entropy(m(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        m.eval()
        with torch.no_grad():
            acc = np.mean([(m(x).argmax(1) == y).float().mean().item()
                           for x, y in te.batches(1000, dequant=False, shuffle=False)])
        print(f"epoch {ep + 1}: test acc {acc:.4f}")
    assert acc >= 0.99, f"classifier only reached {acc:.4f} (< 0.99 required)"
    FID.ASSETS.mkdir(exist_ok=True)
    torch.save({k: v.cpu() for k, v in m.state_dict().items()}, FID.CLS_PATH)
    FID._CACHE.clear()
    f = FID.features(eval_images("mnist", 5000, dev), dev)
    mu, sigma = FID.stats(f)
    np.savez(FID.REF_PATH, mu=mu, sigma=sigma, test_acc=acc)
    # sanity: FID of 2000 *train* images vs the test reference should be small
    tr2k = image_data("mnist", True, dev, n=2000).all()
    print(f"saved. test acc={acc:.4f}; FID(2000 train imgs vs ref)={FID.fid(tr2k, dev):.3f}")


if __name__ == "__main__":
    main()
