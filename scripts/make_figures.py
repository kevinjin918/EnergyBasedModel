"""Build report figures and tables from recorded metrics and image grids in results/.

    python scripts/make_figures.py            # all
    python scripts/make_figures.py nfe ood    # subset

Runs are grouped by name with the seed suffix stripped (eqm_s0, eqm_s1, eqm_s2 -> 'eqm'), and reported as
mean +/- std over seeds. Headline plots use the named base configurations.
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


def ms(v, digits=2):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return "--"
    return f"{v.mean():.{digits}f}" if len(v) == 1 else f"{v.mean():.{digits}f} $\\pm$ {v.std():.{digits}f}"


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
METHODS = {"cd": "CNN-CD", "rbm_cd1": "RBM (CD-1)", "rbm_cd5": "RBM (CD-5)",
           "eqm": "EqM", "eqme": "EqM-E"}


def headline(sub):
    return {g: r for g, r in load_dir(sub).items() if g in METHODS}


def plot_landscapes(panels, path):
    fig, axes = plt.subplots(1, len(panels), figsize=(2.55 * len(panels), 2.85), squeeze=False)
    for ax, rec in zip(axes[0], panels):
        t = rec["axis"]
        ax.contourf(t, t, rec["values"], levels=24, cmap="viridis")
        pts = np.array(rec["samples"])
        ax.scatter(*pts.T, s=4, c="white", alpha=.6, linewidths=0)
        title = rec["title"]
        if "heavy_fraction" in rec:
            title += f"\nheavy fraction {rec['heavy_fraction']:.3f}"
        ax.set(title=title, xlim=(t[0], t[-1]), ylim=(t[0], t[-1]), aspect="equal",
               xticks=[-2, 0, 2], yticks=[-2, 0, 2])
        ax.title.set_fontsize(10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def fig_landscapes():
    root = RESULTS / "landscapes"
    if not (root / "truth.json").exists():
        return
    for seed in range(3):
        files = [root / f"2d_{m}_s{seed}.json" for m in ("cd", "eqm", "eqme")]
        panels = [load_json(p) for p in files if p.exists()]
        if panels:
            name = "2d_sanity" if seed == 0 else f"2d_sanity_s{seed}"
            plot_landscapes([load_json(root / "truth.json"), *panels], FIG / f"{name}.pdf")
    noise_pair = [root / f"2d_{m}_s0{tag}.json" for m in ("eqm", "eqme") for tag in ("", "__noise0.03")]
    if all(p.exists() for p in noise_pair):
        plot_landscapes([load_json(p) for p in noise_pair], FIG / "2d_noise.pdf")


def fig_nfe():
    groups = headline("fid_nfe")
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
        line = ax.errorbar(nfe, mu, yerr=sd, marker="o", ms=3, capsize=2, label=METHODS[g])
        for k in by:
            if k[0] != main_sampler:
                ax.scatter(np.mean([p["nfe"] for p in by[k]]), np.mean([p["fid"] for p in by[k]]),
                           marker="*" if k[0] == "nesterov" else "^", s=60, color=line[0].get_color(), zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("NFE per sample")
    ax.set_ylabel("FID (MNIST-classifier features)")
    ax.legend(fontsize=7)
    ax.set_title("Quality vs compute (* Nesterov, ^ adaptive)", fontsize=9)
    save(fig, "fid_vs_nfe")


def fig_epochs():
    groups = headline("fid_epochs")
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
                    capsize=2, label=METHODS[g])
        rows.append([METHODS[g], runs[0]["steps"], len(runs), ms([r["points"][-1]["fid"] for r in runs])])
    ax.set_xlabel("epoch")
    ax.set_ylabel("FID")
    ax.set_yscale("log")
    ax.legend(fontsize=7)
    save(fig, "fid_over_epochs")
    write_table("headline_fid", ["Model", "Steps", "Seeds", "Final-epoch FID"], rows)


def fig_ood():
    groups = load_dir("ood")
    if not groups:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    rows = []
    for g, runs in groups.items():
        for ax, pair in zip(axes, ("fashion", "kmnist")):
            grid = np.linspace(0., 1., 200)
            curves = [np.interp(grid, r["pairs"][pair]["fpr"], r["pairs"][pair]["tpr"]) for r in runs]
            ax.plot(grid, np.mean(curves, axis=0), label=METHODS.get(g, g))
        rows.append([METHODS.get(g, g.replace("_", r"\_")), runs[0]["score"].replace("||f(x)||", r"$\|f(x)\|$"),
                     ms([r["pairs"]["fashion"]["auroc"] for r in runs], 4),
                     ms([r["pairs"]["kmnist"]["auroc"] for r in runs], 4)])
    for ax, pair in zip(axes, ("FashionMNIST", "KMNIST")):
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set_title(f"MNIST vs {pair}")
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
    axes[1].legend(fontsize=7)
    save(fig, "ood_roc")
    write_table("ood_auroc", ["model", "score", "AUROC FashionMNIST", "AUROC KMNIST"], rows)


def fig_cd_grids():
    panels = []
    for stem, label in (("rbm_cd1_s0", "RBM (CD-1)"), ("rbm_cd5_s0", "RBM (CD-5)"),
                        ("cd_s0", "CNN-CD, uniform"), ("cd_s0__buffer", "CNN-CD, replay")):
        result = RESULTS / "fid_epochs" / f"{stem}.json"
        if not result.exists():
            continue
        run = load_json(result)
        points = [point for point in run["points"] if point["epoch"] == 40]
        if not points:
            continue
        grid = RESULTS / "grids" / f"{stem}_e040.png"
        if not grid.exists():
            print(f"Waiting for {grid}", file=sys.stderr)
            continue
        panels.append((grid, f"{label}\n{run['steps']} steps, FID {points[0]['fid']:.1f}"))
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(2.4 * len(panels), 2.8), squeeze=False)
        for ax, (grid, label) in zip(axes[0], panels):
            ax.imshow(plt.imread(grid), cmap="gray")
            ax.set_title(label, fontsize=10)
            ax.axis("off")
        save(fig, "cd_grids")


def tab_eqm():
    groups = headline("fid_nfe")
    if not {"eqm", "eqme"}.issubset(groups):
        return
    models = ("eqm", "eqme")
    points = {}
    for model in models:
        by_setting = defaultdict(list)
        for run in groups[model]:
            for point in run["points"]:
                by_setting[point["sampler"], point["steps"]].append(point["fid"])
        points[model] = by_setting
    labels = {"gd": "Descent", "nesterov": "Nesterov", "adaptive": "Adaptive (cap)"}
    rows = [[labels[sampler], steps, *[ms(points[m][sampler, steps], 1) for m in models]]
            for sampler, steps in points["eqm"]]
    write_table("eqm_budgets", ["Sampler", "Steps", "EqM", "EqM-E"], rows)

    rows = []
    for decay, step, stem in (("Truncated", .02, "eqm_s0"), ("Linear", .02, "eqm_linear_s0"),
                              ("Piecewise", .02, "eqm_piecewise_s0"),
                              ("Piecewise", .02, "eqm_piecewise_s0__eta0.02"),
                              ("Piecewise", .005, "eqm_piecewise_s0__eta0.005")):
        path = RESULTS / "fid_nfe" / f"{stem}.json"
        if path.exists():
            record = load_json(path)
            fids = {p["steps"]: p["fid"] for p in record["points"] if p["sampler"] == "gd"}
            rows.append([decay, step, *[f"{fids[n]:.1f}" for n in (50, 100, 200)]])
    write_table("eqm_decay", ["Decay", "Step size", "50 steps", "100 steps", "200 steps"], rows)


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
    matched = {g: runs for g, runs in groups.items() if g.startswith("cost_matched_")}
    groups = matched or groups
    rows = []
    for g, runs in groups.items():
        device_groups = defaultdict(list)
        for run in runs:
            if run.get("train_device", run["device"]) != run["device"]:
                raise ValueError(f"{run['run']}: training and sampling used different devices")
            device_groups[(run["device"], run["steps"])].append(run)
        for (device, steps), measurements in device_groups.items():
            first = measurements[0]
            name = METHODS.get(first["model"], "RBM" if first["model"] == "rbm" else g)
            rows.append([name, device.removeprefix("NVIDIA "), f"{first['n_params']:,}",
                         ms([r["sec_per_epoch"] for r in measurements]),
                         ms([r["sample_sec_per_1000"] for r in measurements]), f"{first['nfe']:.0f}"])
    if matched and len({r["device"] for runs in matched.values() for r in runs}) != 1:
        raise ValueError("Matched cost runs must use the same GPU type")
    write_table("cost", ["model", "GPU", "params", "s / epoch", "s / 1000 samples", "NFE"], rows)


def tab_2d():
    fig_landscapes()
    groups = {g: r for g, r in load_dir("2d").items() if g != "true_energy_langevin"}
    if not groups:
        return
    rows = []
    for g, runs in groups.items():
        model = runs[0]["model"]
        name = {"cd": "CD (MLP)", "eqm": "EqM", "eqme": "EqM-E"}.get(model, model)
        rows.append([name, runs[0].get("noise") or 0, len(runs), ms([x["heavy_fraction"] for x in runs], 3)])
    write_table("heavy_mode", ["Model", "Step noise", "Seeds", "Heavy-mode fraction"], rows)


ALL = {"eqm": tab_eqm, "grids": fig_cd_grids, "nfe": fig_nfe, "epochs": fig_epochs, "ood": fig_ood, "sweep": tab_sweep, "cost": tab_cost, "2d": tab_2d}

if __name__ == "__main__":
    for k in sys.argv[1:] or ALL:
        ALL[k]()
