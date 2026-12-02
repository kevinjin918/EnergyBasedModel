#!/bin/bash
# Role B on one GPU VM, start to finish. Run from the repo root ON THE VM:
#
#   bash jobs/b_vm.sh timing     # ~5 min: 1 epoch each of eqm / eqme, prints projected hours
#   nohup bash jobs/b_vm.sh all > b_vm.log 2>&1 &    # train + eval everything, survives ssh drops
#
# Then, from the laptop, copy results back and STOP THE VM (spot H100 bills while running):
#   rsync -az <user>@<host>:EnergyBasedModel/results/ results/
#   gcloud compute instances stop tracecxr-h100 --zone=us-central1-a
#
# JOBS = concurrent processes on the one GPU (small U-Nets; 4-5 fit easily on an H100).
set -euo pipefail
JOBS="${JOBS:-5}"
export PYTHONWARNINGS=ignore

setup() {
  # reuse a system PyTorch with CUDA if there is one (saves GBs of disk); else make a venv
  if ! python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    if [ ! -d .venv ]; then python3 -m venv .venv; fi
    . .venv/bin/activate
    pip -q install -r requirements.txt
  fi
  python3 -c "import numpy, scipy, sklearn, matplotlib, yaml, torchvision" 2>/dev/null \
    || pip -q install --user --break-system-packages numpy scipy scikit-learn matplotlib pyyaml torchvision
  python3 -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.cuda.get_device_name(0))"
  # download every dataset once, before parallel jobs race on it
  python3 -c "from ebm.data import _load_raw as L; [L(n, t) for n in ('mnist','fashion','kmnist') for t in (True, False)]"
}

timing() {
  python3 scripts/run_queue.py jobs/b_0_timing.txt --jobs 2 --gpus 0
  python3 - <<'EOF'
import json
for r in ("time_eqm", "time_eqme"):
    m = json.load(open(f"runs/{r}/meta.json"))
    s = m["sec_per_epoch"]
    print(f"{r}: {s:.0f} s/epoch on {m['device']} (2 jobs sharing the GPU) -> 40 epochs ~ {40 * s / 3600:.2f} h")
EOF
}

case "${1:-}" in
  timing) setup; timing ;;
  all)
    setup
    python3 scripts/run_queue.py jobs/b_1_train.txt --jobs "$JOBS" --gpus 0 || echo "some training jobs failed"
    python3 scripts/run_queue.py jobs/b_2_eval.txt --jobs "$JOBS" --gpus 0 || echo "some eval jobs failed"
    python3 scripts/run_queue.py jobs/b_3_cost.txt --jobs 1 --gpus 0 || echo "some cost jobs failed"
    echo "DONE $(date)" ;;
  eval)
    setup
    python3 scripts/run_queue.py jobs/b_2_eval.txt --jobs "$JOBS" --gpus 0 || echo "some eval jobs failed"
    python3 scripts/run_queue.py jobs/b_3_cost.txt --jobs 1 --gpus 0 || echo "some cost jobs failed"
    echo "DONE $(date)" ;;
  *) echo "usage: bash jobs/b_vm.sh timing|all|eval"; exit 1 ;;
esac
