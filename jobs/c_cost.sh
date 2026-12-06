#!/usr/bin/env bash
# Run inside a single GPU allocation, from the repository root.
set -euo pipefail
python -c 'import torch; assert torch.cuda.is_available(), "CUDA required"; print(torch.cuda.get_device_name())'
for config in rbm_cd1 eqm eqme cd; do
    name="cost_matched_${config}"
    run="${EBM_RUNS:-runs}/${name}"
    if [[ -e "$run" && ! -f "$run/final.pt" ]]; then
        echo "Incomplete run at $run. Use a fresh EBM_RUNS directory to retry." >&2
        exit 1
    fi
    if [[ ! -f "$run/final.pt" ]]; then
        python train.py --config "configs/${config}.yaml" --set epochs=1 "name=$name" --device cuda
    fi
    python scripts/eval_cost.py --run "$run"
done
