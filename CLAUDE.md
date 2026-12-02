# EBM project: shared rules for humans and AI assistants

ECE 685D Project 2: *Training Energy-Based Models, from Contrastive Divergence to Equilibrium Matching*.
Due **Dec 7, 11:59 pm ET**: report PDF (ICLR template in `report/`, 9-page main text) + this repo with a README
that reproduces every figure and table.

## Ownership (one writer per area, to avoid merge conflicts)
| Area | Owner | Files |
|---|---|---|
| CD family: GB-RBM, deep CNN energy, Langevin, CD mini-sweep, 5(f) | A (Harish) | `ebm/models.py` (RBM, CDEnergy), `scripts/run_cd_sweep.py`, `configs/rbm_*`, `configs/cd.yaml`, `configs/2d_cd.yaml` |
| EqM family: implicit/explicit EqM, GD/Nesterov/adaptive, ablations 5(b)–(e) | B (Kevin) | `ebm/models.py` (EqM, c_gamma), `ebm/nets.py` (UNet), `scripts/compose_eqm.py`, `configs/eqm*`, `configs/2d_eqm*` |
| Eval, 2D, figures, writing | C (partner 3) | `ebm/eval/*`, `scripts/sanity_2d.py`, `scripts/make_figures.py`, `report/`, `README.md` |

Anything else (`ebm/data.py`, `ebm/samplers.py`, `ebm/config.py`, `ebm/utils.py`, `train.py`): change it only in a
small PR that everyone sees, because all results depend on it.

## Contracts (do not break)
1. **Data scale.** All images come out of `ebm/data.py` as (B,1,32,32), dequantized `(255x+u)/256`, in [-1,1].
   2D data are raw mixture coordinates. Never rescale anywhere else.
2. **Model interface** (`ebm/models.py`): `loss(x) -> (loss, logs)`, `score(x) -> (B,)` with higher = more OOD,
   `sample(n, steps, sampler, init) -> (x, nfe)`. A new model must implement all three.
3. **NFE is counted by the sampler** and returned as the mean per sample. Don't count it by hand.
4. **Runs:** `python train.py --config configs/X.yaml --set key=val ...` writes `runs/<name>/` (gitignored):
   `config.json`, `log.jsonl`, `ckpt_eXXX.pt` every 10 epochs, `final.pt`, `meta.json` (status, sec/epoch).
   Run names are `<config>_s<seed>`; seed suffixes are stripped when grouping for mean ± std.
5. **Results are small JSON files in `results/` and ARE committed.** Each eval script writes one file per run:
   - `results/fid_epochs/<run>[__tag].json`: `{run, model, seed, sampler, init, steps, n, points:[{epoch,fid,nfe,sample_sec}]}`
   - `results/fid_nfe/<run>[__tag].json`: `{run, model, seed, epoch, init, noise, points:[{sampler,steps,nfe,fid,sample_sec}]}`
   - `results/ood/<run>.json`: `{run, model, seed, epoch, score, pairs:{fashion:{auroc,fpr,tpr}, kmnist:{...}}}`
   - `results/cost/<run>.json`: `{run, model, device, sec_per_epoch, sample_sec_per_1000, steps, nfe, n_params}`
   - `results/2d/<run>.json`: `{run, model, seed, heavy_fraction, nfe, f_norm_at_centers?}`
   - `results/cd_sweep/stage{10,40}.json`: list of `{variant, overrides, status, failed, fid500, fid500_by_epoch}`
6. **Figures and tables are built ONLY from `results/`** by `scripts/make_figures.py`, never from checkpoints.
   Teammates share results by committing JSON; checkpoints stay local (share via Box/Drive if needed).
7. **The FID classifier is frozen.** `assets/mnist_classifier.pt` (99.54% test acc) and
   `assets/fid_ref_mnist_test5000.npz` are committed. Never retrain them; every FID depends on them.
   FID uses 2000 samples (500 for the CD sweep) against 5000 fixed MNIST test images.
8. **Timing:** report cost only from runs on the same GPU type. `meta.json` and `results/cost` record the device.

## Spec pitfalls to remember
- Don't use the CD loss or the energy gap as a health check: with the alpha regularizer the gap goes to 1/(2 alpha)
  whether or not sampling works. Judge CD only by samples and FID.
- CD can be best at epoch 10 and collapse by epoch 40. Always report the **final-epoch** number as the headline.
- EqM 2D check: after training, ||f|| at the two centers must be about 0. If it isn't, data and noise are on different scales.
- If a method leaves a 2D mode empty, suspect the sampler before the objective.

## Open questions (resolve and write up)
- **True-energy Langevin check (Setup (i)).** `scripts/sanity_2d.py --true` currently gives heavy fraction 0.50
  for eta ≤ 0.01 (chains never cross the ~32-nat barrier, so the result is just the basin split from symmetric
  uniform init) and 1.00 for eta = 0.05 (discretization bias). Find a setting that recovers 0.8
  (intermediate eta, much longer chains, annealing/tempering, init from N(0,I)?) and report what it took.
  Owner: C, with A.
- ~~EqM init~~ RESOLVED (B, Dec 2): EqM samples start from **N(0,I)** (`init: gauss` in configs/eqm*). It trains on
  Gaussian noise; uniform init gives FID ~190 vs 26 and gets worse with training. See notes/b_eqm.md.
- U-Net is 3.8M params (width 64, mults 1-2-2, 1 ResBlock/level); the spec says ≈3M. Fine unless the TA objects.
- 5(e) composition: decide what "class-conditional" means (single digit per model?), see `scripts/compose_eqm.py`.

## Conventions
- Python ≥ 3.10, PyTorch. Run everything from the repo root.
- Long jobs: `scripts/run_queue.py jobs.txt --jobs 3 --gpus 0`. Several small runs fit on one GPU.
- No `Co-Authored-By` trailers in commits.
- Branch per owner (`a/cd`, `b/eqm`, `c/eval`); merge to `main` often; commit `results/*.json` as soon as they exist.
