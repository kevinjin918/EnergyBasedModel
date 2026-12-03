# Role B (EqM family): running notes for the report

## 2D gate: PASSED (Dec 2)
`configs/2d_eqm.yaml`, `configs/2d_eqme.yaml`, seeds 0–2, 200 epochs, CPU (~10 s per run).
GD sampler: 200 steps, eta=0.05, uniform init on [-2,2]^2. Results in `results/2d/2d_eqm*_s*.json`.

| model | heavy-mode fraction (truth 0.80) | ‖f‖ at heavy / light center |
|---|---|---|
| EqM (implicit) | 0.805, 0.803, 0.806 | 0.16 / 0.04, 0.17 / 0.06, 0.15 / 0.05 |
| EqM-E (explicit) | 0.781, 0.784, 0.787 | 0.11 / 0.29, 0.11 / 0.28, 0.10 / 0.29 |

Observations (seed 0):
- ‖f‖ is small at the data but not exactly 0: median ‖f‖ over data points is 0.36 vs 1.82 over uniform noise
  (ratio ≈ 0.2 for both models). The scale check passes: data and noise are on the same scale.
- **Plain gradient descent collapses each mode to one point** (sample std = 0 inside each mode). Samples sit at
  x ≈ −1.06 / +0.98 (EqM) and −1.04 / +0.85 (EqM-E). EqM-E's light-mode fixed point is pulled 0.15 toward the
  other mode, more than the mode's std (0.125). That motivates 5(d): noise during sampling should restore spread.
- The heavy-mode fraction from noiseless GD comes from the **basin split of the uniform init**: the learned
  watershed sits right of x=0, so ~80% of the init box flows to the heavy mode. Implicit EqM's ‖f‖ has a third zero
  between the modes (the saddle on the watershed), visible in the ‖f‖ contour.

## 5(d) sampling noise in 2D (Dec 2): `jobs/b_2d_noise.txt`, results `results/2d/*__noise0.03.json`
GD with per-step noise std 0.03, 200 steps, everything else as above. Figure: `figures/2d_eqm_noise.pdf`.

| model | heavy fraction, noiseless | heavy fraction, noise 0.03 | within-mode std, noise 0.03 (truth 0.125) |
|---|---|---|---|
| EqM | 0.805, 0.803, 0.805 | 0.802, 0.802, 0.803 | 0.06 (heavy), 0.07 (light) |
| EqM-E | 0.781, 0.784, 0.787 | 0.890, 0.902, 0.916 | 0.09 / 0.06 (heavy), 0.17 / 0.07 (light) |

- Noise fixes the point collapse: samples now spread around each mode (std about half the true 0.125; more
  noise or annealing would widen them further).
- EqM keeps the 0.80 split. **EqM-E drifts to about 0.90**: its light-mode minimum is shallow and already pulled
  toward the heavy mode, so noisy chains leak across the barrier and don't come back. This is a concrete 5(b)
  point: the explicit energy gives a less accurate landscape near the small mode.

## Sampler init: N(0,I), not uniform (Dec 2) -- decided
EqM trains on x_gamma = gamma x + (1-gamma) eps with eps ~ N(0,I) (`torch.randn_like`), so at gamma=0 the model
has only seen Gaussian noise. Uniform[-1,1] has std 0.58: the sampler starts off the training distribution.
FID (2000 samples, GD 100 steps, eta 0.02), `results/fid_epochs/eqm_s*__uniform.json`:

| init | epoch 10 | 20 | 30 | 40 |
|---|---|---|---|---|
| uniform, seed 0 / 1 / 2 | 108 / 102 / 107 | 156 / 80 / 79 | 180 / 201 / 140 | 194 / 188 / 172 |
| N(0,I), seed 0 | | | | **26** |

With uniform init FID gets *worse* as training goes on: the field becomes accurate near the Gaussian noise shell
and less useful off it. The uniform-init previews also over-produce 2/3/5/8. All EqM configs now set
`init: gauss`; every eval passes `--init gauss`. Report: the spec's "start from uniform noise" is wrong for EqM.

## MNIST speed on Kevin's M3 Pro (Apple GPU / MPS), batch 128, 468 steps/epoch
| model | s/step | min/epoch | 40 epochs |
|---|---|---|---|
| EqM | 0.44 | 3.4 | ~2.3 h |
| EqM-E | 3.50 | 27 | ~18 h (not feasible: needs CUDA) |

## A100 timing (Dec 2), GCP `nb-a100-2` (A100-SXM4-40GB), 1 epoch each, the two jobs sharing the GPU
| model | s/epoch (2 jobs sharing) | 40 epochs |
|---|---|---|
| EqM | 32 | ~21 min |
| EqM-E | 87 | ~58 min |
EqM-E costs ~2.7x EqM per epoch (double backprop). The GPU was at 98% with 2 jobs, so throughput is
the limit: the full `jobs/b_1_train.txt` is ~17,000 shared-seconds -> ~2.3 h wall, plus ~0.5-1 h of evals.

## MNIST results (Dec 2), A100 run, Gaussian init, 2000 samples vs 5000 test images
All 10 trainings and every eval finished with no failures on the first attempt with the paper defaults
(truncated c, a=0.8, lambda=4, lr 1e-4, 40 epochs); the only change from the spec was the N(0,I) sampler init.
Logs: `log.jsonl`/`meta.json` per run (gitignored `runs/`); results in `results/`.

**Headline (final epoch, GD 100 steps, eta 0.02):** EqM 23.2 +- 2.0 (26.1 / 21.5 / 22.0),
EqM-E 60.4 +- 4.4 (54.5 / 65.1 / 61.5). Final training loss ~1.82 (EqM) and ~1.80 (EqM-E) for every seed.

**FID vs NFE (mean +- std over 3 seeds), `results/fid_nfe/eqm*_s*.json`:**

| sampler, steps | EqM | EqM-E |
|---|---|---|
| GD 10 | ~230 | ~250 |
| GD 20 | 29.5 +- 0.9 | 27.4 +- 1.1 |
| GD 50 | 24.6 +- 1.3 | **27.0 +- 1.1** |
| GD 100 (headline) | 23.2 +- 2.0 | 60.4 +- 4.4 |
| GD 200 | 26.6 +- 5.2 | 182.7 +- 19.8 |
| Nesterov 100 (eta/2, mu 0.3) | **20.1 +- 1.7** | 33.1 +- 1.9 |
| adaptive (tau 0.02, cap 200) | 26.6 (NFE 197) | 182.7 (NFE 199) |

- **EqM-E is as good as EqM at 20-50 steps but degrades with more steps.** At 100 steps its grid over-produces
  thin 1s, and at 200 FID is ~180. The explicit energy keeps descending past the data toward low-energy thin
  strokes, so EqM-E needs early stopping, while implicit EqM is flat from 50 to 200 steps (its field is ~0 at
  the data, so extra steps barely move samples). Report both the 100-step number and the best-budget number.
- Nesterov is the best sampler for EqM (20.1 at 100 NFE).
- Adaptive with tau=0.02 almost never stops early (NFE 197-199 of 200): ||f||/sqrt(d) at the samples stays above
  0.02, so it equals GD 200. A larger tau would be needed for it to save compute.
- 5 GD steps give FID ~1480 for every model: samples are still noise.

**OOD AUROC (MNIST vs Fashion / KMNIST):** EqM with ||f(x)||: 1.000 / 0.980 +- 0.003. EqM-E with E(x):
0.990 / 0.904 +- 0.004. The implicit field norm is the better OOD score, especially on KMNIST.

**Cost, measured alone on the A100 (`results/cost`):** training 14.5 s/epoch (EqM) vs 86.4 (EqM-E) = 6.0x;
sampling 1000 images at 100 steps 13.5 s vs 29.5 s = 2.2x. Same 3,775,233-parameter U-Net. (The 2.7x in the timing
section above was measured with 2 jobs sharing the GPU.)

**5(b) verdict, which to ship:** implicit EqM. Better or equal FID at every budget >= 50 steps, robust to the step
count, better OOD, 6x cheaper to train and 2x cheaper to sample. EqM-E's only advantages are that it has a scalar
energy (useful for composition by adding energies, or for likelihood-style scoring) and that it matches EqM at
20-50 steps if you stop early.

**5(c) decay functions (seed 0, final epoch):**

| c(gamma) | FID GD 20 | 50 | 100 | 200 |
|---|---|---|---|---|
| truncated (default) | 29.9 | 26.3 | 26.1 | 34.0 |
| linear | 186.6 | 31.2 | 25.5 | 26.7 |
| piecewise (b=4) | 177.0 | 169.5 | 181.3 | 224.7 |

Linear matches truncated at >= 100 steps but needs more steps (its field is weaker near the noise: c(0)=1 but
decays immediately). Piecewise samples are recognizable digits with thin broken strokes and too many 8s, yet
FID never goes below ~170 at the default eta.

**5(c) step-size check (Dec 3, `scripts/eqm_eta_sweep.py`, local Apple GPU from final.pt, `results/fid_nfe/
eqm_piecewise_s0__eta*.json`):** piecewise c(0)=b=4, so near the noise its field is 4x larger than truncated's and
eta=0.02 is effectively a 4x larger step. FID, GD from N(0,I):

| eta | 25 steps | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| 0.04 | 746 | 744 | 781 | 857 | 978 |
| 0.02 (paper default) | 172 | 168 | 180 | 224 | 346 |
| 0.01 | 58 | 50 | 48 | 54 | 82 |
| **0.005** | 68 | 28.4 | **22.5** | **21.5** | 25.9 |

With eta scaled by 1/c(0) piecewise reaches 22.5 at 100 NFE, better than truncated (26.1, same seed and NFE) and
linear (25.5). So the decay function does not make the model worse; it changes the field's scale, and the
sampler step must be rescaled with it (eta * c(0) ~ 0.02 works for all three). Too large a step drifts: FID grows
with more steps at every eta >= 0.01. Report: "the paper's eta assumes c(0)=1".
Sanity control for running evals on the Mac: eqm_s0, eta 0.02, 50 steps gives 24.8 locally vs 26.3 on the A100.
Gotcha: runs trained before the init decision have `init: uniform` in their saved config.json, so local evals
must pass `--init gauss` (a first sweep without it gave ~190 everywhere and was discarded).

**5(d) sampling noise 0.03 on MNIST (seed 0):** hurts. EqM GD 100: 26.1 -> 40.4, GD 200: 34.0 -> 62.7;
EqM-E GD 100: 54.5 -> 60.1. In 2D noise restored spread around each mode; on MNIST GD from N(0,I) already gives
diverse samples, and per-step noise that the near-zero field at the data does not remove accumulates as pixel noise.

**5(e) composition, `results/compose/eqm_c0+eqm_c1.png`:** two class-conditional EqM models (digit 0 only,
digit 1 only, 20 epochs each), sampled with f_0 + f_1. Rows: model 0, model 1, composed. Each model alone gives
clean 0s / 1s; the sum gives blobs and fragments. Expected: adding fields is a product of the two densities
(AND), and "is a 0" AND "is a 1" has almost no support. A meaningful composition needs overlapping concepts
(e.g. digit class x stroke thickness); we report the disjoint case as the negative control.

## Still to do
- [x] uniform vs Gaussian sampler init on MNIST: Gaussian (FID 26 vs 194)
- [x] EqM / EqM-E MNIST headline (3 seeds), decay functions 5(c), composition 5(e)
- [x] 5(d) noise 0.03 in 2D and on MNIST
- [x] evals: FID over epochs, FID vs NFE (+Nesterov, adaptive), OOD, cost
- [x] piecewise step-size check: eta 0.005 rescues it (FID 22.5 at 100 steps)
- [x] write-up draft: report/b_eqm_methods.tex, report/b_eqm_ablations.tex (C: \\input them; ~3 pages, needs trimming)
- [ ] for C: fid_vs_nfe needs a log y-axis (5-step FIDs of ~1480 flatten everything else)
