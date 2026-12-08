"""Figures from results/results.csv. Run: python -m src.plots"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Validated categorical palette (slots 1-3), plus a marker per model so identity is never color-alone.
STYLE = {
    "Standard": ("#257de0", "o"),
    "Wong2020Fast": ("#f47230", "s"),
    "Engstrom2019Robustness": ("#00b894", "^"),
    "Ours_ResNet18_Standard": ("#f2a600", "D"),
    "Ours_ResNet18_PGDAT": ("#ee7fac", "v"),
}
SHORT = {"Standard": "Standard", "Wong2020Fast": "Wong2020Fast", "Engstrom2019Robustness": "Engstrom2019",
         "Ours_ResNet18_Standard": "Ours R18 std", "Ours_ResNet18_PGDAT": "Ours R18 PGD-AT"}
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


def _axes(ax, title):
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.set_xlabel("ε (× 1/255)", color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_ylim(-2, 100)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED)


def _curve(df, model, attack, steps):
    g = df[(df.model == model) & (df.attack == attack) & (df.steps == steps)].sort_values("eps_255")
    return g.eps_255, 100 * g.accuracy


def accuracy_vs_eps(df, out, steps=20):
    """Key figure: FGSM and PGD-20 accuracy vs eps for every model."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (attack, st, title) in zip(axes, [("fgsm", 1, "FGSM"), ("pgd", steps, f"PGD-{steps}")]):
        _axes(ax, title)
        for model, (color, marker) in STYLE.items():
            x, y = _curve(df, model, attack, st)
            if len(x) == 0:
                continue
            ax.plot(x, y, color=color, marker=marker, markersize=6, linewidth=2)
        # shortcut: no per-line value labels (they collide when models tie); values live in the README table
        ax.axvline(8, color=MUTED, linewidth=0.8, linestyle=":")
        ax.text(8.3, 97, "ε = 8/255", fontsize=8, color=MUTED)
        ax.set_xticks(sorted(df.eps_255.unique()))
        ax.set_xlim(-0.5, 16.5)
    axes[0].set_ylabel("Accuracy (%)", color=MUTED)
    fig.legend(handles=[plt.Line2D([], [], color=c, marker=m, linewidth=2, label=n) for n, (c, m) in STYLE.items()
                        if n in set(df.model)],
               loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def pgd_steps_sanity(df, out, steps=20, steps_sanity=100):
    """Gradient-masking check: PGD-100 should never be weaker than PGD-20."""
    present = [m for m in STYLE if m in set(df.model)]
    fig, axes = plt.subplots(1, len(present), figsize=(4 * len(present), 3.6), sharey=True)
    for ax, model in zip(axes, present):
        color, marker = STYLE[model]
        _axes(ax, model)
        for st, ls, label in [(steps, "-", f"PGD-{steps}"), (steps_sanity, "--", f"PGD-{steps_sanity}")]:
            x, y = _curve(df, model, "pgd", st)
            ax.plot(x, y, color=color, linestyle=ls, marker=marker, markersize=5, linewidth=2, label=label)
        ax.set_xticks(sorted(df.eps_255.unique()))
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Accuracy (%)", color=MUTED)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def corruption_figure(df, clean, out, severity=5):
    """Left: mean CIFAR-10-C accuracy vs severity (0 = clean). Right: per-corruption accuracy at one severity,
    sorted by how much the PGD-trained model gains over Standard."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw=dict(width_ratios=[1, 1.4]))
    _axes(a1, "Mean over 15 corruptions")
    a1.set_xlabel("Severity (0 = clean)", color=MUTED)
    a1.set_ylabel("Accuracy (%)", color=MUTED)
    present = [m for m in STYLE if m in set(df.model)]
    for model in present:
        color, marker = STYLE[model]
        g = df[df.model == model].groupby("severity").accuracy.mean()
        a1.plot([0, *g.index], [100 * clean[model], *(100 * g.values)], color=color, marker=marker, linewidth=2)
    a1.set_xticks([0, *sorted(df.severity.unique())])

    p = df[df.severity == severity].pivot(index="attack", columns="model", values="accuracy") * 100
    p = p.loc[(p["Engstrom2019Robustness"] - p["Standard"]).sort_values().index]
    a2.set_title(f"Per corruption, severity {severity}", fontsize=11, color=INK, loc="left")
    a2.hlines(range(len(p)), p.min(axis=1), p.max(axis=1), color=GRID, linewidth=2)
    for model in present:
        color, marker = STYLE[model]
        a2.scatter(p[model], range(len(p)), color=color, marker=marker, s=40, zorder=3, edgecolor="white", linewidth=1)
    a2.set_yticks(range(len(p)), [c.replace("_", " ") for c in p.index], color=INK, fontsize=9)
    a2.set_xlabel("Accuracy (%)", color=MUTED)
    a2.set_xlim(0, 100)
    a2.grid(axis="x", color=GRID, linewidth=0.8)
    for s in ("top", "right", "left"):
        a2.spines[s].set_visible(False)
    a2.spines["bottom"].set_color(GRID)
    a2.tick_params(colors=MUTED, length=0)
    fig.legend(handles=[plt.Line2D([], [], color=c, marker=m, linewidth=2, label=n) for n, (c, m) in STYLE.items()
                        if n in set(df.model)],
               loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def transfer_figure(df, clean, out):
    """One 3x3 matrix per eps: rows = target, columns = source of the PGD-20 perturbation (diagonal = white-box)."""
    names = [m for m in STYLE if m in set(df.model)]
    short, k = SHORT, len(names)
    eps_list = sorted(df.eps_255.unique())
    fig, axes = plt.subplots(1, len(eps_list), figsize=((1.5 * k + 1) * len(eps_list) + 1, 1.3 * k + 1.2))
    for ax, e in zip(axes, eps_list):
        m = df[df.eps_255 == e].pivot(index="model", columns="attack", values="accuracy")
        m = 100 * m.loc[names, [f"pgd_from_{n}" for n in names]].values
        ax.imshow(m, cmap="Blues", vmin=0, vmax=100)
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{m[i, j]:.1f}", ha="center", va="center", fontsize=11,
                        color="white" if m[i, j] > 55 else INK, fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(k), [short[n] for n in names], fontsize=9, color=INK, rotation=20, ha="right")
        ax.set_yticks(range(k), [f"{short[n]}\n(clean {100 * clean[n]:.1f})" for n in names], fontsize=9, color=INK)
        ax.set_xlabel("Source (perturbation crafted on)", color=MUTED)
        ax.set_title(f"ε = {e}/255", fontsize=11, color=INK, loc="left")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Target (accuracy %)", color=MUTED)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def training_curves(logs, out):
    """Validation accuracy per epoch (1000 held-out training images). The marker shows the checkpoint kept."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _axes(ax, "Validation accuracy during training (held-out 1000 training images)")
    ax.set_xlabel("Epoch", color=MUTED)
    ax.set_ylabel("Accuracy (%)", color=MUTED)
    for name, log in logs.items():
        color, marker = STYLE[name]
        ax.plot(log.epoch, 100 * log.val_clean, color=color, linewidth=2, label=f"{SHORT[name]}, clean")
        ax.plot(log.epoch, 100 * log.val_pgd10, color=color, linewidth=2, linestyle="--", label=f"{SHORT[name]}, PGD-10")
        col = "val_pgd10" if name.endswith("PGDAT") else "val_clean"
        b = log.loc[log[col].idxmax()]
        ax.plot(b.epoch, 100 * b[col], marker=marker, color=color, markersize=9, markeredgecolor="white")
    for e in sorted(set(log.epoch[log.lr.diff() < 0]) if len(logs) else []):
        ax.axvline(e, color=MUTED, linewidth=0.8, linestyle=":")
    ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.08))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import os

    all_rows = pd.read_csv("results/results.csv")
    df = all_rows[all_rows.experiment == "whitebox"]
    os.makedirs("results/figures", exist_ok=True)
    accuracy_vs_eps(df, "results/figures/accuracy_vs_eps.png")
    pgd_steps_sanity(df, "results/figures/pgd_steps_sanity.png")
    corr = all_rows[all_rows.experiment == "corruption"]
    if len(corr):
        clean = all_rows[all_rows.experiment == "clean"].set_index("model").accuracy
        corruption_figure(corr, clean, "results/figures/corruptions.png")
    tr = all_rows[all_rows.experiment == "transfer"]
    if len(tr):
        transfer_figure(tr, all_rows[all_rows.experiment == "clean"].set_index("model").accuracy,
                        "results/figures/transfer.png")
    logs = {n: pd.read_csv(f"results/training/{n}.csv") for n in STYLE if os.path.exists(f"results/training/{n}.csv")}
    if logs:
        training_curves(logs, "results/figures/training_curves.png")
    print("wrote figures to results/figures/")
