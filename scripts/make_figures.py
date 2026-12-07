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
           "eqm": "EqM", "eqme": "EqM-E", "cd_finalist": "CD finalist"}


# Keep each model identifiable in grayscale as well as in color across the figures.
MODEL_LINES = {
    "cd": dict(color="#0072B2", linestyle="-", marker="o"),
    "cd_finalist": dict(color="#AE3B70", linestyle="--", marker="v"),
    "eqm": dict(color="#D55E00", linestyle="-", marker="s"),
    "eqme": dict(color="#00805F", linestyle="--", marker="D"),
    "rbm_cd1": dict(color="#744A94", linestyle=":", marker="x"),
    "rbm_cd5": dict(color="#5A514B", linestyle="-.", marker="+"),
}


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


def plot_budgets(ax, groups):
    for g, runs in groups.items():
        main_sampler = runs[0]["points"][0]["sampler"]
        by = defaultdict(list)
        for r in runs:
            for p in r["points"]:
                by[(p["sampler"], p["steps"])].append(p)
        curve = sorted((k for k in by if k[0] == main_sampler), key=lambda k: k[1])
        nfe = [np.mean([p["nfe"] for p in by[k]]) for k in curve]
        fids = [[p["fid"] for p in by[k]] for k in curve]
        mu = [np.mean(v) for v in fids]
        sd = [np.std(v) for v in fids]
        line = ax.errorbar(nfe, mu, yerr=sd, ms=3, lw=1.2, capsize=2,
                           label=METHODS[g], **MODEL_LINES[g])
        for k in by:
            if k[0] != main_sampler:
                ax.scatter(np.mean([p["nfe"] for p in by[k]]), np.mean([p["fid"] for p in by[k]]),
                           marker="*" if k[0] == "nesterov" else "^", s=60, color=line[0].get_color(), zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("NFE per sample")
    ax.set_ylabel("MNIST feature FID")
    ax.tick_params(labelsize=8)


def budget_runs():
    groups = headline("fid_nfe")
    screen = RESULTS / "cd_sweep" / "stage40.json"
    if screen.is_file():
        candidates = [r for r in load_json(screen) if not r["failed"]]
        if candidates:
            winner = min(candidates, key=lambda r: r["fid500"])["variant"]
            path = RESULTS / "fid_nfe" / f"{winner}_e40__finalist.json"
            if path.is_file():
                groups["cd_finalist"] = [load_json(path)]
    return groups


def fig_nfe():
    groups = budget_runs()
    if groups:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        plot_budgets(ax, groups)
        ax.legend(fontsize=8)
        save(fig, "fid_vs_nfe")


def uniform_fid_100(group):
    """Seed-0 control at one initialization and one budget for every model."""
    if group in ("eqm", "eqme"):
        path = RESULTS / "fid_epochs" / f"{group}_s0__uniform.json"
        if path.is_file():
            run = load_json(path)
            if run["steps"] == 100 and run["init"] == "uniform":
                return ms([p["fid"] for p in run["points"] if p["epoch"] == 40])
    else:
        path = RESULTS / "fid_nfe" / f"{group}_s0.json"
        if path.is_file():
            run = load_json(path)
            if run["init"] == "uniform" and run["epoch"] == 40:
                return ms([p["fid"] for p in run["points"] if p["steps"] == 100])
    return "--"


def plot_epochs(ax, groups):
    for g, runs in groups.items():
        by = defaultdict(list)
        for r in runs:
            for p in r["points"]:
                by[p["epoch"]].append(p["fid"])
        ep = sorted(by)
        ax.errorbar(ep, [np.mean(by[e]) for e in ep], yerr=[np.std(by[e]) for e in ep], ms=3, lw=1.2,
                    capsize=2, label=METHODS[g], **MODEL_LINES[g])
    ax.set_xlabel("Training epoch")
    ax.set_xticks([10, 20, 30, 40])
    ax.set_ylabel("MNIST feature FID")
    ax.set_yscale("log")
    ax.tick_params(labelsize=8)


def fig_epochs():
    groups = headline("fid_epochs")
    if not groups:
        return
    fig, ax = plt.subplots(figsize=(5, 3.5))
    plot_epochs(ax, groups)
    ax.legend(fontsize=8)
    save(fig, "fid_over_epochs")
    checkpoints = (10, 20, 30, 40)
    rows = []
    for group, runs in groups.items():
        by_epoch = defaultdict(list)
        for run in runs:
            for point in run["points"]:
                by_epoch[point["epoch"]].append(point["fid"])
        rows.append([METHODS[group], runs[0]["steps"], *[ms(by_epoch[e], 1) for e in checkpoints],
                     uniform_fid_100(group)])
    write_table("headline_fid", ["Model", "Steps", *[f"Epoch {e}" for e in checkpoints], "Uniform at 100"], rows)


def fig_quality():
    budgets, epochs = budget_runs(), headline("fid_epochs")
    if not budgets or not epochs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 3.05))
    plot_budgets(axes[0], budgets)
    plot_epochs(axes[1], epochs)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .81))
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "mnist_sampling.pdf")
    plt.close(fig)


def fig_ood():
    groups = load_dir("ood")
    if not groups:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.6))
    rows = []
    for g, runs in groups.items():
        for ax, pair in zip(axes, ("fashion", "kmnist")):
            grid = np.linspace(0., 1., 200)
            curves = [np.interp(grid, r["pairs"][pair]["fpr"], r["pairs"][pair]["tpr"]) for r in runs]
            style = MODEL_LINES.get(g, {})
            ax.plot(grid, np.mean(curves, axis=0), label=METHODS.get(g, g), lw=1.25,
                    color=style.get("color"), linestyle=style.get("linestyle", "-"))
        rows.append([METHODS.get(g, g.replace("_", r"\_")), runs[0]["score"].replace("||f(x)||", r"$\|f(x)\|$"),
                     ms([r["pairs"]["fashion"]["auroc"] for r in runs], 4),
                     ms([r["pairs"]["kmnist"]["auroc"] for r in runs], 4)])
    for ax, pair in zip(axes, ("FashionMNIST", "KMNIST")):
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set_title(f"MNIST vs {pair}")
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.set(xlim=(-.02, 1.02), ylim=(-.02, 1.02))
        ax.tick_params(labelsize=8)
    axes[1].legend(fontsize=7.5, loc="lower right")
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


def fig_finalists():
    variants = (("sweep_lr3e-4", r"Learning rate $3\times10^{-4}$"),
                ("sweep_nosn", "Without spectral normalization"))
    paths = [(RESULTS / "grids" / f"{variant}_e40_e{epoch:03d}.png", label, epoch)
             for variant, label in variants for epoch in (10, 40)]
    if not all(path.is_file() for path, _, _ in paths):
        return
    fig, axes = plt.subplots(1, len(paths), figsize=(7.2, 2.0))
    for ax, (path, label, epoch) in zip(axes, paths):
        grid = plt.imread(path)
        # Show the same upper-left four rows and columns in each 8-by-8 grid.
        side = (grid.shape[0] - 1) // 2 + 1
        ax.imshow(grid[:side, :side], cmap="gray", interpolation="nearest")
        ax.set_title(f"{label}\nEpoch {epoch}", fontsize=8)
        ax.axis("off")
    save(fig, "cd_finalist_grids")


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
    labels = {
        "sweep_base": "Default CD recipe",
        "sweep_lr3e-4": r"Learning rate $3\times10^{-4}$",
        "sweep_nosn": "Remove spectral normalization",
        "sweep_noclip": "Remove Langevin gradient clipping",
        "sweep_alpha1": r"Energy penalty $\alpha=1$",
        "sweep_eta1": r"Langevin step $\eta=1$",
        "sweep_eta30": r"Langevin step $\eta=30$",
    }
    for stage in (10, 40):
        path = RESULTS / "cd_sweep" / f"stage{stage}.json"
        if not path.exists():
            continue
        epochs = [10] if stage == 10 else [10, 20, 30, 40]
        rows = []
        for run in load_json(path):
            label = labels.get(run["variant"], run["variant"].replace("_", r"\_"))
            fid_by_epoch = run["fid500_by_epoch"]
            values = [fid_by_epoch.get(str(epoch)) for epoch in epochs]
            fids = [f"{v:.1f}" if v is not None and np.isfinite(v) else "--" for v in values]
            rows.append([label, "Failed" if run["failed"] else "Completed", *fids])
        write_table(f"cd_sweep_stage{stage}", ["Training setting", "Status", *[f"Epoch {e}" for e in epochs]], rows)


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
        added_noise = "--" if model == "cd" else (runs[0].get("noise") or 0)
        rows.append([name, added_noise, len(runs), ms([x["heavy_fraction"] for x in runs], 3)])
    write_table("heavy_mode", ["Model", "Added noise", "Seeds", "Heavy-mode fraction"], rows)


ALL = {"eqm": tab_eqm, "grids": fig_cd_grids, "finalists": fig_finalists, "nfe": fig_nfe, "epochs": fig_epochs, "quality": fig_quality, "ood": fig_ood, "sweep": tab_sweep, "cost": tab_cost, "2d": tab_2d}

if __name__ == "__main__":
    for k in sys.argv[1:] or ALL:
        ALL[k]()
