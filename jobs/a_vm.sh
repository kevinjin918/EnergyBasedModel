#!/bin/bash
# Role A (CD family) on ONE GPU VM (Jetstream2 g3.xl A100 / g5.xl H100). Run:
#   nohup bash a_vm.sh > a_vm.log 2>&1 &      then: tail -f a_vm.log
set -eo pipefail
sudo shutdown -h +780 || true   # safety cap: power off after 13 h no matter what
cd ~
[ -d EnergyBasedModel ] || git clone https://github.com/kevinjin918/EnergyBasedModel.git
cd EnergyBasedModel
git switch a/cd 2>/dev/null || git switch -c a/cd
sudo apt-get -qq install -y python3-venv >/dev/null 2>&1 || true
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(), 'NO CUDA'; print('GPU:', torch.cuda.get_device_name(0))"
python -c "from ebm.data import _load_raw as L; [L(n, t) for n in ('mnist','fashion','kmnist') for t in (True, False)]"
mkdir -p figures
export PYTHONWARNINGS=ignore

# 1. cost / timing, alone on the GPU (~5 min)
python train.py --config configs/cd.yaml --set epochs=1 name=cost_cd
python train.py --config configs/rbm_cd1.yaml --set epochs=1 name=cost_rbm_cd1
python scripts/eval_cost.py --run runs/cost_cd
python scripts/eval_cost.py --run runs/cost_rbm_cd1
python - <<'EOF'
import json
s = json.load(open("runs/cost_cd/meta.json"))["sec_per_epoch"]
print(f"== CD: {s:.0f} s/epoch alone -> one 40-epoch run ~{40*s/3600:.1f} h alone")
EOF

# 2. everything else, several jobs sharing the GPU
E() { echo "python scripts/eval_fid.py --run runs/$1 && python scripts/eval_nfe.py --run runs/$1 && python scripts/eval_ood.py --run runs/$1"; }
cat > jobs/a_all.txt <<EOF
for s in 0 1 2; do python train.py --config configs/2d_cd.yaml --set seed=\$s; done && python scripts/sanity_2d.py --runs runs/2d_cd_s0 runs/2d_cd_s1 runs/2d_cd_s2 --out figures/2d_cd.pdf
python train.py --config configs/cd.yaml --set seed=0 && $(E cd_s0) && python scripts/eval_cost.py --run runs/cd_s0 && python scripts/eval_fid.py --run runs/cd_s0 --ckpts final --init buffer --steps 50 --tag buffer
python train.py --config configs/rbm_cd1.yaml --set seed=0 && $(E rbm_cd1_s0) && python scripts/eval_cost.py --run runs/rbm_cd1_s0
python train.py --config configs/rbm_cd5.yaml && $(E rbm_cd5_s0) && python scripts/eval_cost.py --run runs/rbm_cd5_s0
python scripts/run_cd_sweep.py --stage 10 --jobs 3 --gpus 0
python train.py --config configs/cd.yaml --set seed=1 && $(E cd_s1)
python train.py --config configs/cd.yaml --set seed=2 && $(E cd_s2)
python train.py --config configs/rbm_cd1.yaml --set seed=1 && $(E rbm_cd1_s1)
python train.py --config configs/rbm_cd1.yaml --set seed=2 && $(E rbm_cd1_s2)
EOF
python scripts/run_queue.py jobs/a_all.txt --jobs 5 --gpus 0 || echo "== some jobs failed: see runs/_logs/"
echo "== DONE $(date). Results in results/. Commit them: git add results && git commit -m 'A: CD results'"
(git add results figures && git -c user.name=Harish -c user.email=72057623+h-chandran@users.noreply.github.com commit -qm "A: CD family results") || true   # saved locally on the VM
sudo shutdown -h now   # stop burning SUs; then SHELVE it in Exosphere
