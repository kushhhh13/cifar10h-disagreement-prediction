"""
plot_training_curves.py
=======================
Reads one or more {run_name}_history.json files saved by train_model and
plots:
  - training and validation loss curves
  - validation top-1 modal-class accuracy
  - validation predicted-entropy vs target-entropy

The brief (section 5.4) requires:
  - training and validation loss curves
  - at least one validation metric curve across epochs

USAGE
-----
    # plot one run:
    python src/plot_training_curves.py --runs ft_kl

    # compare multiple runs:
    python src/plot_training_curves.py --runs ft_kl ft_jsd ft_ewkl
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
FIG_DIR  = PROJECT_ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_history(run_name: str) -> dict:
    path = CKPT_DIR / f"{run_name}_history.json"
    if not path.exists():
        raise FileNotFoundError(f"history not found: {path}")
    return json.loads(path.read_text())


def make_figure(run_names: list[str], out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    colors = plt.cm.tab10(range(len(run_names)))

    for color, run_name in zip(colors, run_names):
        try:
            summary = load_history(run_name)
        except FileNotFoundError as e:
            print(f"warning: {e}")
            continue
        history = summary["history"]
        epochs = [h["epoch"] for h in history]

        # Panel 1: loss curves
        axes[0].plot(epochs, [h["train_loss"] for h in history],
                     label=f"{run_name} (train)", color=color, linestyle="-")
        axes[0].plot(epochs, [h["val_loss"]   for h in history],
                     label=f"{run_name} (val)",   color=color, linestyle="--")
        # Panel 2: top-1 modal accuracy
        axes[1].plot(epochs, [h["val_top1"] for h in history],
                     label=run_name, color=color)
        # Panel 3: predicted vs target entropy
        axes[2].plot(epochs, [h["val_pred_H"] for h in history],
                     label=f"{run_name} (pred)", color=color, linestyle="-")
        axes[2].plot(epochs, [h["val_targ_H"] for h in history],
                     label=f"target H ({run_name})", color=color, linestyle=":",
                     alpha=0.5)
        be = summary.get("best_epoch")
        if be and be > 0:
            axes[0].axvline(be, color=color, linestyle=":", linewidth=0.8, alpha=0.5)

    axes[0].set_title("Training and validation loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss [nats]")
    axes[0].legend(fontsize=8, loc="best", frameon=False)

    axes[1].set_title("Validation top-1 modal-class accuracy", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=8, loc="best", frameon=False)

    axes[2].set_title("Validation predicted vs target entropy", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Entropy [nats]")
    axes[2].legend(fontsize=8, loc="best", frameon=False)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Training curves" + (f" — {', '.join(run_names)}" if len(run_names) <= 3 else ""),
                 fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path.name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=str, nargs="+", required=True,
                        help="Run names matching {run_name}_history.json files")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if args.out is None:
        if len(args.runs) == 1:
            out = FIG_DIR / f"08_training_curves_{args.runs[0]}.png"
        else:
            out = FIG_DIR / "08_training_curves_comparison.png"
    else:
        out = Path(args.out)

    make_figure(args.runs, out)


if __name__ == "__main__":
    main()
