"""Flat config dict. Precedence: DEFAULTS < 2D overrides (if data=2d) < YAML file < --set key=value."""
from __future__ import annotations

import ast
from pathlib import Path

import yaml

DEFAULTS = dict(
    name=None,              # run name; default "<config stem>_s<seed>"
    model="eqm",            # rbm | cd | eqm | eqme
    data="mnist",           # mnist | 2d
    classes=None,           # e.g. [3] for a class-conditional EqM (ablation 5(e))
    seed=0,
    data_seed=0,            # 2D mixture sample seed (keep fixed across methods)
    epochs=40,
    batch_size=128,
    lr=1e-4,
    beta1=0.9,              # CD: 0.0
    weight_decay=0.0,
    grad_clip=None,         # CD: 1.0
    ckpt_every=10,
    sample_steps=100,       # default steps for preview grids / sample()
    init="uniform",         # sampler init: uniform | gauss (| buffer for cd)
    init_scale=1.0,         # uniform init range [-s, s]
    # ---- GB-RBM
    rbm_hidden=512,
    rbm_sigma=0.5,
    cd_k=1,
    # ---- deep EBM (persistent CD, IGEBM recipe)
    cnn_width=64,
    spectral_norm=True,
    cd_steps=60,
    ld_eta=10.0,
    ld_clip=0.01,           # per-pixel grad clip BEFORE the step; null disables
    ld_sigma=0.005,
    cd_alpha=0.1,
    buffer_size=10000,
    reinit_prob=0.05,
    clamp=True,
    # ---- EqM / EqM-E
    unet_width=64,
    unet_mults=[1, 2, 2],
    unet_blocks=1,             # width 64, mults (1,2,2), 1 block/level -> 3.8M params (spec: ~3M)
    eqm_c="truncated",      # linear | truncated | piecewise
    eqm_a=0.8,
    eqm_b=4.0,
    eqm_lambda=4.0,
    gd_eta=0.02,
    gd_noise=0.0,           # 0.03 for ablation 5(d)
    nesterov_mu=0.3,
    adaptive_tau=0.02,
)

# Applied automatically when data=2d (spec: lr 1e-3, lambda 1, eta 0.05 in 2D).
DEFAULTS_2D = dict(
    lr=1e-3,
    epochs=200,
    batch_size=256,
    eqm_lambda=1.0,
    gd_eta=0.05,
    sample_steps=200,
    init_scale=2.0,
    clamp=False,
    ld_eta=0.01,            # proper-ish ULA in 2D: x - eta*grad + sqrt(2*eta)*xi
    ld_sigma=0.1414,
    ld_clip=None,
    cd_steps=60,
    buffer_size=10000,
    spectral_norm=False,
)


def _parse(v: str):
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return {"null": None, "none": None, "true": True, "false": False}.get(v.lower(), v)


def load_config(path: str | None = None, overrides: list[str] | None = None) -> dict:
    user = {}
    if path:
        user = yaml.safe_load(Path(path).read_text()) or {}
    sets = {}
    for kv in overrides or []:
        k, v = kv.split("=", 1)
        sets[k] = _parse(v)
    cfg = dict(DEFAULTS)
    if {**user, **sets}.get("data", cfg["data"]) == "2d":
        cfg.update(DEFAULTS_2D)
    cfg.update(user)
    cfg.update(sets)
    unknown = set(cfg) - set(DEFAULTS) - {"n_2d"}
    if unknown:
        raise KeyError(f"unknown config keys: {sorted(unknown)}")
    for k in ("lr", "weight_decay", "ld_eta", "ld_sigma", "gd_eta", "cd_alpha"):
        if isinstance(cfg[k], str):
            cfg[k] = float(cfg[k])
    if cfg["name"] is None:
        stem = Path(path).stem if path else cfg["model"]
        cfg["name"] = f"{stem}_s{cfg['seed']}"
    return cfg
