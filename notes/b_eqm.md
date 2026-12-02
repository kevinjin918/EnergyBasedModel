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

## Still to do
- [x] uniform vs Gaussian sampler init on MNIST: Gaussian (FID 26 vs 194)
- [ ] EqM / EqM-E MNIST headline (3 seeds), decay functions 5(c), composition 5(e)
- [x] 5(d) noise 0.03 in 2D
- [ ] evals: FID over epochs, FID vs NFE (+Nesterov, adaptive), OOD, cost; 5(d) on MNIST
- GPU plan: `jobs/b_0_timing.txt` (1 epoch each) -> `jobs/b_1_train.txt` -> `jobs/b_2_eval.txt`
