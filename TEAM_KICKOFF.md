# Team kickoff: who does what, and what to paste into your AI assistant

The shared code is done and smoke-tested (every model and eval script runs). **Nothing is trained at full length
yet.** Rules and data formats are in [CLAUDE.md](CLAUDE.md); Claude Code reads that file automatically.

## Setup (everyone, on a CUDA machine)
```bash
git clone https://github.com/kevinjin918/EnergyBasedModel.git && cd EnergyBasedModel
pip install -r requirements.txt
git switch -c <your branch>          # a/cd, b/eqm or c/eval
python -c "import torch; print(torch.cuda.is_available())"
```
Workflow: work on your branch, commit `results/**/*.json` as soon as each eval finishes, merge into `main` at least
once a day (`git pull origin main` first). Result files have unique names, so merges shouldn't conflict.
Don't edit another owner's files; shared files (`ebm/data.py`, `ebm/samplers.py`, `ebm/config.py`,
`ebm/utils.py`, `train.py`) change only through a small PR everyone sees.

## Roles
| Role | Who | GPU load | Branch |
|---|---|---|---|
| A: CD family (RBM, CNN energy, CD sweep) | Harish | heaviest, start tonight | `a/cd` |
| B: EqM family (EqM, EqM-E, ablations 5b–5e) | Kevin | medium | `b/eqm` |
| C: 2D checks, eval, figures, writing | partner 3 | light (2D runs on CPU) | `c/eval` |

**Scope:** Ximan confirmed a 3-person team is fine for this 4-person project, with reduced expectations.
Do the core items first. If time runs short, cut from the bottom of this list, and say in the report what was
cut and why:
1. Must have: 2D sanity figure; all four models on MNIST with sample grids; FID over epochs; FID vs NFE;
   OOD AUROC on both pairs; the CD mini-sweep at 10 epochs; cost table; literature review; 5(b) implicit vs explicit; 5(g).
2. Should have: 3 seeds for the headline models (otherwise 1 seed, stated clearly); sweep stage 40;
   CD replay-buffer init; 5(a), 5(c), 5(f).
3. Nice to have: 5(d) sampling noise; 5(e) composition; autoencoder OOD baseline.

## Deadlines
| When | Milestone |
|---|---|
| Dec 3 evening | A and B pass their 2D gates; CD sweep + CD headline seeds launched; first EqM MNIST run done |
| Dec 4 evening | all MNIST training launched or done; literature review drafted |
| Dec 5 evening | all `results/*.json` committed to `main`; `make_figures.py` produces every figure |
| Dec 6 evening | figures frozen; full draft written |
| Dec 7 afternoon | clean-clone reproduction check, 9-page check, submit |

---

## Prompt for role A (CD family): paste into Claude Code
```
I own role A (CD family) in this repo; read CLAUDE.md and TEAM_KICKOFF.md first. Work on branch a/cd.
Goals, in order:
1. 2D gate: train configs/2d_cd.yaml for seeds 0,1,2 and run scripts/sanity_2d.py on them. Samples must cover
   BOTH modes; if one is empty, tune the 2D Langevin settings (ld_eta/ld_sigma in configs/2d_cd.yaml) before
   touching the objective. Report the heavy-mode fraction.
2. RBM: train configs/rbm_cd1.yaml and rbm_cd5.yaml (seed 0; rbm_cd1 also seeds 1,2), then run eval_fid, eval_nfe,
   eval_ood, eval_cost on each. Look at the grids and explain why CD-5 samples differ from CD-1.
3. Start the long GPU jobs early as unattended background jobs, using scripts/run_queue.py:
   - headline CD: configs/cd.yaml seeds 0,1,2 (IGEBM recipe unchanged, 40 epochs)
   - mini-sweep: python scripts/run_cd_sweep.py --stage 10 --jobs 4 --gpus 0
   First measure sec/epoch with a 1-epoch run, and tell me the projected wall-clock time before launching.
4. After stage 10: run --stage 40 on the two best variants; report whether the 10-epoch ranking survives to 40.
5. Evaluate every CD run: eval_fid (all ckpts), eval_nfe, eval_ood, eval_cost, plus
   eval_fid --ckpts final --init buffer --steps 50 --tag buffer (replay-buffer init vs uniform noise).
6. Commit results/*.json as they land and merge to main. Then draft report sections: CD methods, the sweep
   table with failed configs marked, and 5(f) (RBM vs deep EBM under the same objective).
Never judge CD by its loss or the energy gap, only by samples/FID. Report final-epoch FID as the headline.
```

## Prompt for role B (EqM family): paste into Claude Code
```
I own role B (EqM family) in this repo; read CLAUDE.md and TEAM_KICKOFF.md first. Work on branch b/eqm.
Goals, in order:
1. 2D gate: train configs/2d_eqm.yaml and configs/2d_eqme.yaml for seeds 0,1,2 and run scripts/sanity_2d.py.
   ||f|| at both centers must be close to 0 and both modes must be populated; if not, find out why before
   moving to MNIST.
2. Decide the EqM sampler init: compare --init uniform vs --init gauss on one MNIST model (FID at 100 steps),
   pick one, set it in configs/eqm*.yaml, and note the choice for the report.
3. MNIST training (background jobs via scripts/run_queue.py; several fit on one GPU):
   - headline: configs/eqm.yaml and configs/eqme.yaml, seeds 0,1,2
   - 5(c) decay functions: configs/eqm_linear.yaml, configs/eqm_piecewise.yaml (seed 0)
   - 5(e) composition: two class-conditional EqM models (e.g. --set "classes=[0]" name=eqm_c0, and classes=[1]),
     then scripts/compose_eqm.py; decide what pair of conditions makes a meaningful composition
   First measure sec/epoch with a 1-epoch run and tell me the projected wall-clock time.
4. Evaluate every run: eval_fid (all ckpts), eval_nfe (GD budgets + Nesterov + adaptive points), eval_ood,
   eval_cost; 5(d): eval_nfe --noise 0.03 --tag noise, and sanity_2d.py --noise 0.03 on the 2D models.
   Record how many attempts EqM needed with the paper defaults.
5. Commit results/*.json as they land and merge to main. Draft report sections: EqM / EqM-E methods,
   5(b) implicit vs explicit (FID per step budget, sensitivity to steps, OOD AUROC, training cost: which would
   you ship and why), 5(c), 5(d), 5(e).
Explicit EqM-E needs double backprop: run it on CUDA (it is very slow on Apple MPS).
```

## Prompt for role C (2D, eval, figures, writing): paste into Claude Code
```
I own role C (2D sanity checks, evaluation, figures, writing) in this repo; read CLAUDE.md and TEAM_KICKOFF.md
first. Work on branch c/eval. Goals, in order:
1. Resolve the open question in CLAUDE.md: scripts/sanity_2d.py --true gives heavy fraction 0.50 (small step)
   or 1.00 (eta=0.05), never 0.8. Find what recovers 0.8 (intermediate eta, longer chains, N(0,I) init,
   annealing) and extend scripts/sanity_2d.py so the result is reproducible. Write one paragraph on it.
2. Literature review (Step 1 of the spec, now, no results needed) in report/main.tex: (i) why ML training of an
   EBM needs MCMC, CD-k vs persistent CD, why CD is biased; (ii) the EqM objective, why c(1)=0 makes data
   stationary, where (eps - x)c(gamma) comes from, why no gamma input; (iii) implicit vs explicit EqM;
   (iv) why gradient-descent sampling works for EqM but not for a CD-trained energy. Cite report/refs.bib.
3. Fill in Methods > data/architectures and the evaluation protocol (FID on our own classifier, 99.54% test
   acc, not comparable to published FIDs).
4. Final 2D figure: once A and B confirm their 2D configs are final, rerun all 2D models for seeds 0,1,2 on CPU,
   produce figures/2d_sanity.pdf and the heavy-mode table (scripts/make_figures.py 2d), plus 5(a) text.
5. Cost table: cost must come from one GPU type. On a single GPU, run a 1-epoch training of each of rbm_cd1,
   cd, eqm, eqme (--set epochs=1 name=cost_<model>) and run eval_cost on each.
6. Keep scripts/make_figures.py producing every figure from whatever is on main; wire each figure/table into
   report/main.tex. Optional: an autoencoder reconstruction-error OOD baseline.
7. Dec 7: clone main fresh, follow README.md, confirm every figure regenerates; check the 9-page limit.
```

---

## Everything left, as a checklist
**A: CD family**
- [ ] 2D CD gate (3 seeds), both modes populated
- [ ] RBM CD-1 (3 seeds) + CD-5; explain the CD-5 vs CD-1 difference
- [ ] CNN-CD headline, 3 seeds × 40 epochs
- [ ] CD mini-sweep stage 10 (7 variants) → stage 40 (best 2)
- [ ] CD evals: FID over epochs, FID vs NFE, OOD, cost, buffer vs noise init
- [ ] Write-up: CD methods, sweep table, 5(f)

**B: EqM family**
- [ ] 2D EqM / EqM-E gate (3 seeds), ||f|| ≈ 0 at centers
- [ ] Decide uniform vs Gaussian init
- [ ] EqM + EqM-E headline, 3 seeds each
- [ ] Ablations: decay functions 5(c), sampling noise 5(d), composition 5(e)
- [ ] EqM evals: FID over epochs, FID vs NFE (+ Nesterov / adaptive), OOD, cost
- [ ] Write-up: EqM methods, 5(b)–(e)

**C: 2D, eval, writing**
- [ ] True-energy Langevin check (open question)
- [ ] Literature review (Step 1)
- [ ] Final 2D figure + heavy-mode table, 5(a)
- [ ] Cost table on one GPU type
- [ ] All figures wired into the report; README reproduction check; 9-page check

**Together (Dec 6)**
- [ ] 5(g): sweep + FID-vs-NFE side by side; who wins at equal compute vs unlimited compute; when MCMC training
      is still preferable; one proposed improvement
- [ ] Abstract, intro, conclusion; submit PDF + repo link on Canvas
