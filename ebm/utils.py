from __future__ import annotations

import json
import os
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

RUNS = Path(os.environ.get("EBM_RUNS", "runs"))
RESULTS = Path(os.environ.get("EBM_RESULTS", "results"))


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(pref: str | None = None) -> torch.device:
    if pref:
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(dev: torch.device) -> str:
    return torch.cuda.get_device_name(dev) if dev.type == "cuda" else dev.type


def sync(dev: torch.device):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()


class Timer:
    def __init__(self, dev):
        self.dev = dev

    def __enter__(self):
        sync(self.dev)
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        sync(self.dev)
        self.sec = time.perf_counter() - self.t


def save_json(obj, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))


def load_json(path: Path):
    return json.loads(Path(path).read_text())


# ----------------------------------------------------------------------------- checkpoints
def ckpt_path(run_dir: Path, epoch: int | str) -> Path:
    return Path(run_dir) / ("final.pt" if epoch == "final" else f"ckpt_e{int(epoch):03d}.pt")


def list_ckpts(run_dir: Path) -> list[int]:
    return sorted(int(p.stem.split("_e")[1]) for p in Path(run_dir).glob("ckpt_e*.pt"))


def save_ckpt(model, cfg, epoch, path):
    sd = {k: (v.half() if k == "buffer" else v) for k, v in model.state_dict().items()}
    torch.save({"cfg": cfg, "epoch": epoch, "shape": model.shape, "state_dict": sd}, path)


def load_model(run_dir: Path, epoch: int | str = "final", device=None):
    """Returns (model in eval mode, cfg, epoch)."""
    from .models import build_model

    device = device or get_device()
    ck = torch.load(ckpt_path(run_dir, epoch), map_location="cpu", weights_only=False)
    model = build_model(ck["cfg"], ck["shape"])
    sd = {k: v.float() if k == "buffer" else v for k, v in ck["state_dict"].items()}
    model.load_state_dict(sd)
    return model.to(device).eval(), ck["cfg"], ck["epoch"]


# ----------------------------------------------------------------------------- job queue
def run_queue(cmds: list[str], jobs: int = 1, gpus: list[str] | None = None, log_dir: Path = Path("runs/_logs")):
    """Run shell commands with `jobs` concurrent processes, round-robin over `gpus` (CUDA_VISIBLE_DEVICES).
    Several small EBM runs fit on one GPU: jobs=3-4 with one GPU is fine."""
    log_dir.mkdir(parents=True, exist_ok=True)
    gpus = gpus or [None]

    def go(i_cmd):
        i, cmd = i_cmd
        env = dict(os.environ)
        if gpus[i % len(gpus)] is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpus[i % len(gpus)])
        with open(log_dir / f"job{i:03d}.log", "w") as f:
            f.write(cmd + "\n")
            f.flush()
            rc = subprocess.call(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, env=env)
        print(f"[{'ok' if rc == 0 else f'FAIL rc={rc}'}] {cmd}", flush=True)
        return rc

    with ThreadPoolExecutor(jobs) as ex:
        return list(ex.map(go, enumerate(cmds)))
