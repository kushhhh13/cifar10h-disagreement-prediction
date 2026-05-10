"""
plot_ablation_summary.py
========================
Generates the ablation summary chart required by the brief (§6.2):
    "one ablation summary chart on your primary metric"

Reads the merged phase5_evaluation.json (which contains every run we've
evaluated) and produces a multi-panel figure organising runs by ablation
type (A: backbone init, B: loss, D: head architecture).

The "primary metric" is Pearson r between predicted and true entropy --
this is the metric most directly answering the project's central question:
"can the model predict which images humans disagree on?"

Outputs:
  outputs/figures/12_ablation_summary.png
  outputs/results/ablation_table.md  (a clean per-ablation comparison)
"""

from __future__ import annotations
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RES_DIR = PROJECT_ROOT / "outputs" / "results"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# Map run names -> (ablation_group, label, color)
RUN_REGISTRY = {
    # Reference: linear head, CIFAR pretrain, KL.
    "ft_kl":           ("Reference",        "Linear head\nCIFAR pretrain\nKL",      "#1f77b4"),
    # Ablation A: backbone initialization
    "ft_kl_random":    ("A: Backbone init",  "Random init",                          "#888888"),
    "ft_kl_imagenet":  ("A: Backbone init",  "ImageNet pretrain",                    "#aa6e30"),
    # Ablation B: loss function (using ft_kl as the KL run)
    "ft_jsd":          ("B: Loss function",  "JSD",                                  "#2ca02c"),
    "ft_ewkl":         ("B: Loss function",  "EWKL (α=1.0)",                         "#d62728"),
    # Ablation D: prediction head
    "ft_kl_mlp":       ("D: Prediction head", "MLP head (256)",                      "#9467bd"),
    "ft_kl_temp":      ("D: Prediction head", "Linear + learnable T",                "#e377c2"),
}


def load_results() -> dict:
    p = RES_DIR / "phase5_evaluation.json"
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found. Run evaluate.py first to produce it."
        )
    return json.loads(p.read_text())


def make_ablation_summary_figure(results: dict, save_path: Path):
    """
    Three-panel figure, one panel per ablation group (A, B, D).
    Each panel shows the reference run plus the variants in that group,
    bar-charted on the primary metric (Pearson r).

    For context, each panel also shows secondary metrics on a separate axis.
    """
    primary_metric = "pearson_r"
    primary_label  = "Pearson r (predicted vs true entropy) ↑"

    # Group runs by ablation
    groups: dict[str, list[str]] = {}
    for run_name, (group, _, _) in RUN_REGISTRY.items():
        groups.setdefault(group, []).append(run_name)

    # Reference run (always include in every comparison panel)
    REF = "ft_kl"
    ref_label = "Reference\n(linear, CIFAR-pretrain, KL)"

    # We'll have 3 ablation panels (A, B, D).
    # Within each panel: bars for [reference, variant1, variant2, ...].
    panels = [
        ("A: Backbone initialization",   ["ft_kl", "ft_kl_random", "ft_kl_imagenet"]),
        ("B: Loss function",             ["ft_kl", "ft_jsd", "ft_ewkl"]),
        ("D: Prediction head",           ["ft_kl", "ft_kl_mlp", "ft_kl_temp"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, (panel_title, run_list) in zip(axes, panels):
        # Get values
        vals, names, colors = [], [], []
        for r in run_list:
            if r not in results:
                print(f"warning: {r} not in results, skipping")
                continue
            vals.append(results[r][primary_metric])
            label = ref_label if r == REF else RUN_REGISTRY[r][1]
            names.append(label)
            color = "#1f77b4" if r == REF else RUN_REGISTRY[r][2]
            colors.append(color)

        bars = ax.bar(range(len(vals)), vals, color=colors,
                      edgecolor="black", linewidth=0.5)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(names, fontsize=8.5)
        ax.set_ylabel(primary_label, fontsize=9.5)
        ax.set_title(panel_title, fontweight="bold", fontsize=11)
        ax.set_ylim(0, max(vals) * 1.20)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        # Annotate bar tops
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        # Reference horizontal line
        ax.axhline(vals[0], color="#1f77b4", linestyle=":", linewidth=1.0,
                   alpha=0.5, zorder=0)

    fig.suptitle(
        "Ablation summary: effect of design choices on disagreement prediction\n"
        f"Primary metric: {primary_label}",
        fontweight="bold", fontsize=12, y=1.04,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {save_path.name}")


def make_ablation_table_md(results: dict, save_path: Path):
    """
    Produce a clean per-ablation comparison table for the report.

    Columns: Pearson r, Spearman ρ, P@200, P@500, Modal top-1.
    Grouped by ablation type with the reference run as a separator.
    """
    panels = [
        ("Reference run",                    [("ft_kl",          "Linear head, CIFAR-pretrain, KL")]),
        ("A: Backbone initialization",       [("ft_kl",          "CIFAR-10 hard-label pretrain (ours)"),
                                              ("ft_kl_random",   "Random init"),
                                              ("ft_kl_imagenet", "ImageNet pretrain (residual stages only)")]),
        ("B: Loss function",                 [("ft_kl",          "KL divergence"),
                                              ("ft_jsd",         "Jensen-Shannon"),
                                              ("ft_ewkl",        "Entropy-weighted KL (α=1.0)")]),
        ("D: Prediction head",               [("ft_kl",          "Linear (single layer)"),
                                              ("ft_kl_mlp",      "MLP (256 hidden, dropout 0.3)"),
                                              ("ft_kl_temp",     "Linear + learnable temperature")]),
    ]

    out = []
    out.append("# Ablation summary — primary metric: Pearson r between predicted and true entropy")
    out.append("")

    for group_title, runs in panels:
        out.append(f"## {group_title}")
        out.append("")
        out.append("| Variant | Pearson r ↑ | Spearman ρ ↑ | P@200 ↑ | P@500 ↑ | Modal top-1 |")
        out.append("|---|---:|---:|---:|---:|---:|")
        for run, label in runs:
            if run not in results:
                continue
            r = results[run]
            out.append(
                f"| {label} | {r['pearson_r']:.4f} | {r['spearman_r']:.4f} | "
                f"{r['p_at_200']:.3f} | {r['p_at_500']:.3f} | {r['modal_top1']:.3f} |"
            )
        out.append("")

    save_path.write_text("\n".join(out))
    print(f"saved {save_path.name}")


def main():
    results = load_results()
    print(f"Loaded {len(results)} run results from phase5_evaluation.json")

    out_fig = FIG_DIR / "12_ablation_summary.png"
    make_ablation_summary_figure(results, out_fig)

    out_md = RES_DIR / "ablation_table.md"
    make_ablation_table_md(results, out_md)

    print()
    print("=== Ablation table preview ===")
    print(out_md.read_text())


if __name__ == "__main__":
    main()
