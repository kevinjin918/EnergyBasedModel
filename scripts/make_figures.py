"""Build every report figure/table from results/*.json ONLY (never from checkpoints).

    python scripts/make_figures.py            # all
    python scripts/make_figures.py nfe ood    # subset

Runs are grouped by name with the seed suffix stripped (eqm_s0, eqm_s1, eqm_s2 -> 'eqm'), and reported as
mean +/- std over seeds. Files with a '__<tag>' suffix (e.g. '__noise', '__buffer') form their own groups.
Outputs: figures/*.pdf and figures/tables/*.tex
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ebm.utils import RESULTS, load_json  # noqa: E402

FIG = Path("figures")
TAB = FIG / "tables"


def group_of(stem: str) -> str:
    base, _, tag = stem.partition("__")
    base = re.sub(r"_s\d+$", "", base)
    return base + (f"__{tag}" if tag else "")


def load_dir(sub: str) -> dict[str, list[dict]]:
    groups = defaultdict(list)
    for p in sorted((RESULTS / sub).glob("*.json")):
        groups[group_of(p.stem)].append(load_json(p))
    return dict(groups)


def ms(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return "--"
    return f"{v.mean():.2f}" if len(v) == 1 else f"{v.mean():.2f} $\\pm$ {v.std():.2f}"


def write_table(name, header, rows):
    TAB.mkdir(parents=True, exist_ok=True)
    lines = [r"\begin{tabular}{" + "l" * len(header) + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(map(str, r)) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print("wrote", TAB / f"{name}.tex")


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print("wrote", FIG / f"{name}.pdf")


# ----------------------------------------------------------------------------- figures
def fig_nfe():
    groups = load_dir("fid_nfe")
    if not groups:
        return
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for g, runs in groups.items():
        main_sampler = runs[0]["points"][0]["sampler"]
        by = defaultdict(list)
        for r in runs:
            for p in r["points"]:
                by[(p["sampler"], p["steps"])].append(p)
        curve = sorted((k for k in by if k[0] == main_sampler), key=lambda k: k[1])
        nfe = [np.mean([p["nfe"] for p in by[k]]) for k in curve]
        f = np.array([[p["fid"] for p in by[k]] for k in curve], dtype=object)
        mu = [np.mean(v) for v in f]
        sd = [np.std(v) for v in f]
        line = ax.errorbar(nfe, mu, yerr=sd, marker="o", ms=3, capsize=2, label=g)
        for k in by:
            if k[0] != main_sampler:
                ax.scatter(np.mean([p["nfe"] for p in by[k]]), np.mean([p["fid"] for p in by[k]]),
                           marker="*" if k[0] == "nesterov" else "^", s=60, color=line[0].get_color(), zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("NFE per sample")
    ax.set_ylabel("FID (MNIST-classifier features)")
    ax.legend(fontsize=7)
    ax.set_title("Quality vs compute (* Nesterov, ^ adaptive)", fontsize=9)
    save(fig, "fid_vs_nfe")


def fig_epochs():
    groups = {g: r for g, r in load_dir("fid_epochs").items() if not g.startswith("sweep_")}
    if not groups:
        return
    fig, ax = plt.subplots(figsize=(5, 3.5))
    rows = []
    for g, runs in groups.items():
        by = defaultdict(list)
        for r in runs:
            for p in r["points"]:
                by[p["epoch"]].append(p["fid"])
        ep = sorted(by)
        ax.errorbar(ep, [np.mean(by[e]) for e in ep], yerr=[np.std(by[e]) for e in ep], marker="o", ms=3,
                    capsize=2, label=g)
        rows.append([g.replace("_", r"\_"), len(runs), ms([r["points"][-1]["fid"] for r in runs])])
    ax.set_xlabel("epoch")
    ax.set_ylabel("FID")
    ax.set_yscale("log")
    ax.legend(fontsize=7)
    save(fig, "fid_over_epochs")
    write_table("headline_fid", ["run group", "seeds", "final-epoch FID"], rows)


def fig_ood():
    groups = load_dir("ood")
    if not groups:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    rows = []
    for g, runs in groups.items():
        for ax, pair in zip(axes, ("fashion", "kmnist")):
            r = runs[0]["pairs"][pair]
            ax.plot(r["fpr"], r["tpr"], label=f"{g} ({runs[0]['score']})")
        rows.append([g.replace("_", r"\_"), runs[0]["score"].replace("||f(x)||", r"$\|f(x)\|$"),
                     ms([r["pairs"]["fashion"]["auroc"] for r in runs]),
                     ms([r["pairs"]["kmnist"]["auroc"] for r in runs])])
    for ax, pair in zip(axes, ("FashionMNIST", "KMNIST")):
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set_title(f"MNIST vs {pair}")
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
    axes[1].legend(fontsize=7)
    save(fig, "ood_roc")
    write_table("ood_auroc", ["model", "score", "AUROC FashionMNIST", "AUROC KMNIST"], rows)


def tab_sweep():
    for stage in (10, 40):
        p = RESULTS / "cd_sweep" / f"stage{stage}.json"
        if not p.exists():
            continue
        rows = [[r["variant"].replace("_", r"\_"), ", ".join(r["overrides"]).replace("_", r"\_") or "IGEBM default",
                 r["status"], ("FAILED" if r["failed"] else f"{r['fid500']:.2f}")] for r in load_json(p)]
        write_table(f"cd_sweep_stage{stage}", ["variant", "change", "status", f"FID@500 ({stage} ep)"], rows)


def tab_cost():
    groups = load_dir("cost")
    if not groups:
        return
    rows = [[g.replace("_", r"\_"), r[0]["device"], f"{r[0]['n_params']:,}", ms([x["sec_per_epoch"] for x in r]),
             ms([x["sample_sec_per_1000"] for x in r]), f"{r[0]['nfe']:.0f}"] for g, r in groups.items()]
    write_table("cost", ["model", "GPU", "params", "s / epoch", "s / 1000 samples", "NFE"], rows)


def tab_2d():
    groups = {g: r for g, r in load_dir("2d").items() if g != "true_energy_langevin"}
    if not groups:
        return
    rows = [[g.replace("_", r"\_"), len(r), ms([x["heavy_fraction"] for x in r])] for g, r in groups.items()]
    write_table("heavy_mode", ["model", "seeds", "heavy-mode fraction (truth 0.80)"], rows)


ALL = {"nfe": fig_nfe, "epochs": fig_epochs, "ood": fig_ood, "sweep": tab_sweep, "cost": tab_cost, "2d": tab_2d}

if __name__ == "__main__":
    for k in sys.argv[1:] or ALL:
        ALL[k]()
