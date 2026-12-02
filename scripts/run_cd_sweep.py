"""Step 3(b) CD mini-sweep. Unattended batch job -- start it EARLY.

    python scripts/run_cd_sweep.py --stage 10 --jobs 4 --gpus 0          # 7 variants x 10 epochs, FID@500
    python scripts/run_cd_sweep.py --stage 40 --best sweep_base sweep_eta1 --jobs 2

Stage 10 writes results/cd_sweep/stage10.json: [{variant, overrides, status, fid500}] sorted by FID.
Stage 40 retrains the named variants for 40 epochs (ckpt every 10) and scores every ckpt with FID@500,
so you can check whether the 10-epoch ranking survives to 40.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ebm.utils import RESULTS, RUNS, load_json, run_queue, save_json  # noqa: E402

# 7 variations of the IGEBM recipe (spec: eta in {1,10,30}, +/- clip, +/- SN, alpha in {0.1,1}, lr)
VARIANTS = {
    "sweep_base": [],
    "sweep_eta1": ["ld_eta=1"],
    "sweep_eta30": ["ld_eta=30"],
    "sweep_noclip": ["ld_clip=null"],
    "sweep_nosn": ["spectral_norm=false"],
    "sweep_alpha1": ["cd_alpha=1"],
    "sweep_lr3e-4": ["lr=3e-4"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[10, 40], required=True)
    ap.add_argument("--best", nargs="*", default=[])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--gpus", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    gpus = a.gpus.split(",") if a.gpus else None
    py = sys.executable
    names = list(VARIANTS) if a.stage == 10 else a.best
    cmds = []
    for v in names:
        run = f"{v}_e{a.stage}"
        sets = " ".join(VARIANTS[v] + [f"epochs={a.stage}", f"name={run}", f"seed={a.seed}"])
        ckpts = "final" if a.stage == 10 else "all"
        cmds.append(f"{py} train.py --config configs/cd.yaml --set {sets} && "
                    f"{py} scripts/eval_fid.py --run {RUNS / run} --ckpts {ckpts} --n 500")
    run_queue(cmds, a.jobs, gpus)

    rows = []
    for v in names:
        run = f"{v}_e{a.stage}"
        meta_p, fid_p = RUNS / run / "meta.json", RESULTS / "fid_epochs" / f"{run}.json"
        status = load_json(meta_p)["status"] if meta_p.exists() else "crashed"
        pts = load_json(fid_p)["points"] if fid_p.exists() else []
        fid_final = pts[-1]["fid"] if pts else math.nan
        failed = status != "ok" or not math.isfinite(fid_final)
        rows.append({"variant": v, "overrides": VARIANTS[v], "status": status, "failed": failed,
                     "fid500": fid_final, "fid500_by_epoch": {p["epoch"]: p["fid"] for p in pts}})
    rows.sort(key=lambda r: (r["failed"], r["fid500"] if math.isfinite(r["fid500"]) else 1e9))
    save_json(rows, RESULTS / "cd_sweep" / f"stage{a.stage}.json")
    for r in rows:
        print(f"{r['variant']:14s} status={r['status']:8s} FID@500={r['fid500']:.2f}{'  FAILED' if r['failed'] else ''}")


if __name__ == "__main__":
    main()
