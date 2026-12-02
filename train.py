"""Train any of the four models.

    python train.py --config configs/eqm.yaml --set seed=1
    python train.py --config configs/2d_cd.yaml
    python train.py --config configs/cd.yaml --set ld_eta=1 name=sweep_eta1 epochs=10

Writes runs/<name>/:
    config.json            resolved config
    log.jsonl              one line per epoch: {epoch, loss, sec, ...model logs}
    ckpt_eXXX.pt           every `ckpt_every` epochs (+ final.pt = last epoch)
    preview_eXXX.png       quick sample grid / scatter at each checkpoint
    meta.json              {status: ok|diverged, epochs_done, sec_per_epoch, n_params, device}
"""
from __future__ import annotations

import argparse
import json
import math
import shutil

import torch

from ebm.config import load_config
from ebm.data import train_data
from ebm.models import build_model
from ebm.nets import count_params
from ebm.utils import RUNS, Timer, ckpt_path, device_name, get_device, save_ckpt, save_json, seed_all
from ebm.viz import save_preview


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--set", nargs="*", default=[], help="key=value overrides")
    ap.add_argument("--device")
    ap.add_argument("--max-steps", type=int, default=None, help="debug: stop each epoch after N steps")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    dev = get_device(args.device)
    seed_all(cfg["seed"])
    run_dir = RUNS / cfg["name"]
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    save_json(cfg, run_dir / "config.json")

    data = train_data(cfg, dev)
    model = build_model(cfg, data.shape).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], betas=(cfg["beta1"], 0.999),
                           weight_decay=cfg["weight_decay"])
    steps_per_epoch = len(data) // cfg["batch_size"]
    if args.max_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"] * steps_per_epoch)
    print(f"[{cfg['name']}] {cfg['model']} on {cfg['data']} | {count_params(model):,} params | {device_name(dev)}")

    status, times = "ok", []
    log = open(run_dir / "log.jsonl", "w")
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        tot, n, logs_acc = 0.0, 0, {}
        with Timer(dev) as t:
            for step, (x, _) in enumerate(data.batches(cfg["batch_size"])):
                if step >= steps_per_epoch:
                    break
                loss, logs = model.loss(x)
                if not math.isfinite(loss.item()):
                    status = "diverged"
                    break
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if cfg["grad_clip"]:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                opt.step()
                sched.step()
                tot += loss.item()
                n += 1
                for k, v in logs.items():
                    logs_acc[k] = logs_acc.get(k, 0.0) + v
        times.append(t.sec)
        rec = {"epoch": epoch, "loss": tot / max(n, 1), "sec": t.sec, **{k: v / max(n, 1) for k, v in logs_acc.items()}}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec))
        if status != "ok":
            print(f"[{cfg['name']}] DIVERGED at epoch {epoch}")
            break
        if epoch % cfg["ckpt_every"] == 0 or epoch == cfg["epochs"]:
            save_ckpt(model, cfg, epoch, ckpt_path(run_dir, epoch))
            model.eval()
            save_preview(model, run_dir / f"preview_e{epoch:03d}.png")
    if status == "ok":
        save_ckpt(model, cfg, epoch, ckpt_path(run_dir, "final"))
    save_json({"status": status, "epochs_done": epoch, "sec_per_epoch": sum(times) / len(times),
               "n_params": count_params(model), "device": device_name(dev)}, run_dir / "meta.json")


if __name__ == "__main__":
    main()
