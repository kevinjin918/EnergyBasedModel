"""Run a file of shell commands (one per line, '#' comments ok) with N concurrent jobs.

    python scripts/run_queue.py jobs/eqm_seeds.txt --jobs 3 --gpus 0
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ebm.utils import run_queue  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--gpus", default=None, help="comma list, round-robin")
    a = ap.parse_args()
    cmds = [ln.strip() for ln in Path(a.file).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    rcs = run_queue(cmds, a.jobs, a.gpus.split(",") if a.gpus else None)
    sys.exit(int(any(rcs)))
