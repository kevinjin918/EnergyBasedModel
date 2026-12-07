# Energy-Based Models: from Contrastive Divergence to Equilibrium Matching

ECE 685D (Fall 2026), Project 2. We train four energy models on the same data behind one interface:

| kind | model | training signal | sampler |
|---|---|---|---|
| `rbm` | Gaussian–Bernoulli RBM (1024 visible / 512 hidden, σ=0.5) | CD-k (k ∈ {1,5}) | block Gibbs |
| `cd` | 6-layer CNN energy (spectral norm) / 2D MLP | persistent CD, replay buffer, 60 Langevin steps | Langevin |
| `eqm` | time-unconditional U-Net (implicit EqM) | EqM regression on a vector field | gradient descent / Nesterov / adaptive |
| `eqme` | same U-Net, E(x) = ⟨x, f(x)⟩ (explicit EqM-E) | EqM regression on ∇ₓE | same |

[Download the course report](report/ECE685D_Project2.pdf).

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
results/           committed metrics, sampled image grids and 2D landscapes
figures/           generated PDFs + LaTeX tables
report/            ICLR-style report source
```

## Rebuild the report from a clean checkout

From the repository root, install the Python requirements and use a TeX distribution with
`latexmk`, pdfLaTeX and BibTeX. The checked-in JSON, landscape data and sample grids rebuild
the report without datasets, checkpoints or a GPU.

```bash
python scripts/make_figures.py
mkdir -p build/report
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error -outdir=../build/report report/main.tex
```

Open `build/report/main.pdf`. The report uses the ICLR 2024 style supplied in the course template archive.
All numeric tables are generated from the recorded measurements. The headline plots group the three training
seeds separately from the sampler and decay ablations. The ROC plots average true-positive rates on a common
false-positive-rate grid. The 2D summary uses the CPU replication paired with its plotted points.
An independent GPU run of the same CD configurations is preserved in `results/2d_gpu/` and gives the same
mean heavy-mode fraction to three decimal places.

## Reproduce the measurements

**1. 2D checks (CPU).** Run training in a fresh checkout or point `EBM_RUNS` at an empty directory.
The training script replaces an existing run with the same name. These commands keep training
data fixed, vary the training seed and use the same sampling seed for the learned models.

```bash
export OMP_NUM_THREADS=1
python scripts/sanity_2d.py --true
for s in 0 1 2; do
  for m in cd eqm eqme; do
    python train.py --device cpu --config "configs/2d_${m}.yaml" --set "seed=$s"
  done
  root=${EBM_RUNS:-runs}
  python scripts/sanity_2d.py --runs "$root/2d_cd_s$s" "$root/2d_eqm_s$s" "$root/2d_eqme_s$s" --out "figures/2d_sanity_s$s.pdf"
  python scripts/sanity_2d.py --runs "$root/2d_eqm_s$s" "$root/2d_eqme_s$s" --noise 0.03 --out "figures/2d_noise_s$s.pdf"
done
python scripts/make_figures.py 2d
```

The true-energy check compares cold-only Langevin with six-temperature replica exchange from
uniform starts. It records the cold heavy fraction, within-mode coordinate spreads, and the
number of finite endpoints for the old large-step control in `results/2d/true_energy_langevin.json`.
The learned-model evaluator exports each contour and 500 plotted points to `results/landscapes/`;
the heavy fraction uses all 2,000 points. The report uses seed 0 for its figures and seeds 0–2
for its table.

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
bash jobs/c_cost.sh                                                # four 1-epoch runs, one CUDA GPU
python scripts/eval_fid.py  --run runs/cd_s0 --ckpts final --init buffer --steps 50 --tag buffer   # CD from replay buffer
python scripts/eval_nfe.py  --run runs/eqm_s0 --noise 0.03 --tag noise                             # 5(d)
```

**4. CD mini-sweep (Step 3(b)), unattended**
```bash
python scripts/run_cd_sweep.py --stage 10 --jobs 4 --gpus 0
python scripts/run_cd_sweep.py --stage 40 --best sweep_lr3e-4 sweep_nosn --jobs 2 --gpus 0
python scripts/eval_nfe.py --run runs/sweep_lr3e-4_e40 --n 2000 --init uniform --tag finalist
```

Each 40-epoch finalist starts from the original initialization and uses a 40-epoch cosine schedule. The seven screening runs use 10-epoch schedules. The screen ran on an A100. The higher-learning-rate finalist ran on an RTX 5000 Ada and the finalist without spectral normalization on an RTX 6000 Ada. Both stages evaluate 500 generated images against the same 5,000-image reference. The higher learning rate retained first place at epoch 40. Its separate seven-budget evaluation uses 2,000 generated images per budget and sampling seed 123, the same protocol as the headline curves.

**5. Composition (5(e))**
```bash
python train.py --config configs/eqm.yaml --set "classes=[0]" name=eqm_c0 epochs=20
python train.py --config configs/eqm.yaml --set "classes=[1]" name=eqm_c1 epochs=20
python scripts/compose_eqm.py --runs runs/eqm_c0 runs/eqm_c1
```

The committed composition grid reproduces the paper exactly. Its three rows share the same initial draws. The original run did not record a seed for those draws. The command above now fixes that seed at 0 for repeatable new grids on the same backend.

For the complete EqM evaluation commands, see `jobs/b_2_eval.txt`. Reproduce the three implicit
uniform-start controls and piecewise step-size ablation from their trained checkpoints with

```bash
for s in 0 1 2; do python scripts/eval_fid.py --run "runs/eqm_s$s" --init uniform --tag uniform; done
python scripts/eqm_eta_sweep.py --run runs/eqm_piecewise_s0 --init gauss --etas 0.005,0.01,0.02,0.04
```

The matched timing table uses `results/cost/cost_matched_*.json`. Run `jobs/c_cost.sh` sequentially
inside one GPU allocation. It measures one complete MNIST training epoch per model and the warmed
sampling time for 1,000 images at the configured step count and initialization. Existing complete
timing checkpoints can be reused to repeat sampling. The separately recorded A100 timings are also preserved in `results/cost/`.

**6. Figures and tables**
```bash
python scripts/make_figures.py
```

| Report item | Produced by | File |
|---|---|---|
| 2D sanity figure | step 1 | `figures/2d_sanity.pdf` |
| Heavy-mode fraction table (5a) | step 1 + 6 | `figures/tables/heavy_mode.tex` |
| MNIST sample grids (incl. RBM) | step 3 `eval_fid` | `results/grids/*.png` |
| CD mini-sweep tables and finalist grids | step 4 + 6 | `figures/tables/cd_sweep_stage{10,40}.tex`, `figures/cd_finalist_grids.pdf` |
| FID vs NFE and FID over training epochs | step 3 + 6 | `figures/mnist_sampling.pdf`, `figures/tables/headline_fid.tex` |
| OOD ROC curves, AUROC table | step 3 + 6 | `figures/ood_roc.pdf`, `tables/ood_auroc.tex` |
| Cost table | step 3 + 6 | `figures/tables/cost.tex` |
| Implicit/explicit and decay tables | step 3 + 6 | `figures/tables/eqm_budgets.tex`, `figures/tables/eqm_decay.tex` |
| Composition grid (5e) | step 5 | `results/compose/*.png` |

Team rules and data formats are in [CLAUDE.md](CLAUDE.md).
