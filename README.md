# Energy-Based Models: from Contrastive Divergence to Equilibrium Matching

ECE 685D (Fall 2026), Project 2. We train four energy models on the same data behind one interface:

| kind | model | training signal | sampler |
|---|---|---|---|
| `rbm` | Gaussian–Bernoulli RBM (1024 visible / 512 hidden, σ=0.5) | CD-k (k ∈ {1,5}) | block Gibbs |
| `cd` | 6-layer CNN energy (spectral norm) / 2D MLP | persistent CD, replay buffer, 60 Langevin steps | Langevin |
| `eqm` | time-unconditional U-Net (implicit EqM) | EqM regression, f(x) = ∇E | gradient descent / Nesterov / adaptive |
| `eqme` | same U-Net, E(x) = ⟨x, f(x)⟩ (explicit EqM-E) | EqM regression on ∇ₓE | same |

## Setup
```bash
pip install -r requirements.txt        # MNIST / FashionMNIST / KMNIST download to ./data on first use
```
The FID feature classifier (`assets/mnist_classifier.pt`, 99.54% MNIST test accuracy) and its reference
statistics are committed. `python scripts/train_classifier.py` regenerates them, but don't regenerate them
once results exist.

## Layout
```
ebm/data.py        datasets in model space ([-1,1], 32x32, dequantized); 2D mixture + exact log p
ebm/nets.py        MLP2D, CNNEnergy, UNet
ebm/models.py      RBM, CDEnergy, EqM(explicit=False|True): loss / score / sample
ebm/samplers.py    Langevin, gradient descent (+Nesterov, adaptive stop, noise); all return NFE
ebm/eval/          FID (own MNIST classifier), OOD AUROC
train.py           one entry point for every model
scripts/           eval_fid, eval_nfe, eval_ood, eval_cost, sanity_2d, run_cd_sweep, compose_eqm, make_figures
configs/           one YAML per model / ablation
results/           small JSON per run: the ONLY input to figures (committed)
figures/           generated PDFs + LaTeX tables
report/            ICLR-style report source
```

## Reproducing every figure and table
Every command writes to `runs/` (checkpoints) and `results/` (JSON). After all steps, run
`python scripts/make_figures.py` to rebuild `figures/`.

**1. 2D sanity checks (CPU, minutes)**
```bash
python scripts/sanity_2d.py --true                                  # Langevin on the true energy
for s in 0 1 2; do for m in 2d_cd 2d_eqm 2d_eqme; do
  python train.py --config configs/$m.yaml --set seed=$s; done; done
python scripts/sanity_2d.py --runs runs/2d_cd_s0 runs/2d_eqm_s0 runs/2d_eqme_s0     # figures/2d_sanity.pdf
for s in 1 2; do python scripts/sanity_2d.py --runs runs/2d_cd_s$s runs/2d_eqm_s$s runs/2d_eqme_s$s --out figures/2d_sanity_s$s.pdf; done
python scripts/sanity_2d.py --runs runs/2d_eqm_s0 runs/2d_eqme_s0 --noise 0.03 --out figures/2d_noise.pdf   # 5(d)
```

**2. MNIST models (GPU).** Headline comparison uses 3 seeds.
```bash
for s in 0 1 2; do
  for c in rbm_cd1 cd eqm eqme; do python train.py --config configs/$c.yaml --set seed=$s; done
done
python train.py --config configs/rbm_cd5.yaml                       # CD-5 vs CD-1
python train.py --config configs/eqm_linear.yaml                    # 5(c) decay functions
python train.py --config configs/eqm_piecewise.yaml
```

**3. Evaluation** (for each run `R` in `runs/`)
```bash
python scripts/eval_fid.py  --run runs/R                            # FID every 10 epochs + grids
python scripts/eval_nfe.py  --run runs/R                            # FID vs NFE
python scripts/eval_ood.py  --run runs/R                            # AUROC vs FashionMNIST / KMNIST
python scripts/eval_cost.py --run runs/R                            # sec/epoch, sec per 1000 samples
python scripts/eval_fid.py  --run runs/cd_s0 --ckpts final --init buffer --steps 50 --tag buffer   # CD from replay buffer
python scripts/eval_nfe.py  --run runs/eqm_s0 --noise 0.03 --tag noise                             # 5(d)
```

**4. CD mini-sweep (Step 3(b)), unattended**
```bash
python scripts/run_cd_sweep.py --stage 10 --jobs 4 --gpus 0
python scripts/run_cd_sweep.py --stage 40 --best <best1> <best2> --jobs 2 --gpus 0
```

**5. Composition (5(e))**
```bash
python train.py --config configs/eqm.yaml --set "classes=[0]" name=eqm_c0
python train.py --config configs/eqm.yaml --set "classes=[1]" name=eqm_c1
python scripts/compose_eqm.py --runs runs/eqm_c0 runs/eqm_c1
```

**6. Figures and tables**
```bash
python scripts/make_figures.py
```

| Report item | Produced by | File |
|---|---|---|
| 2D sanity figure | step 1 | `figures/2d_sanity.pdf` |
| Heavy-mode fraction table (5a) | step 1 + 6 | `figures/tables/heavy_mode.tex` |
| MNIST sample grids (incl. RBM) | step 3 `eval_fid` | `results/grids/*.png` |
| CD mini-sweep table | step 4 + 6 | `figures/tables/cd_sweep_stage{10,40}.tex` |
| FID over training epochs | step 3 + 6 | `figures/fid_over_epochs.pdf`, `tables/headline_fid.tex` |
| FID vs NFE | step 3 + 6 | `figures/fid_vs_nfe.pdf` |
| OOD ROC curves, AUROC table | step 3 + 6 | `figures/ood_roc.pdf`, `tables/ood_auroc.tex` |
| Cost table | step 3 + 6 | `figures/tables/cost.tex` |
| Composition grid (5e) | step 5 | `results/compose/*.png` |

Team rules and data formats are in [CLAUDE.md](CLAUDE.md).
