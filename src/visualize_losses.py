"""
visualize_losses.py
===================
Generates a figure comparing the three loss functions across a controlled
sweep of prediction quality, illustrating their different sensitivities.

Run: python src/visualize_losses.py
Outputs: outputs/figures/07_loss_comparison.png
"""

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from losses import (
    kl_divergence_loss,
    jsd_loss,
    entropy_weighted_kl_loss,
    _entropy_from_probs,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def make_figure():
    """
    Two panels:
    Panel A: Loss vs. prediction error
        - Fix a target distribution, sweep predictions from "perfect" to
          "uniform" by linearly interpolating, and plot each loss.
        - Shows: how each loss scales with prediction quality.

    Panel B: Per-image loss vs. target entropy
        - Use the actual CIFAR-10H test labels as targets, predict uniform
          for everything (a controlled "bad" baseline), and plot each loss
          per-image as a function of target entropy.
        - Shows: how each loss WEIGHTS images of different difficulty.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # ------ Panel A: prediction-quality sweep ------
    K = 10
    # A spread-out target with H ≈ 1.5 nats (representative of the high-disagreement tail)
    p = torch.tensor([[0.40, 0.30, 0.10, 0.05, 0.05, 0.04, 0.03, 0.02, 0.005, 0.005]])
    p = p / p.sum(-1, keepdim=True)
    H_p = _entropy_from_probs(p).item()
    perfect_logits = torch.log(p.clamp_min(1e-12))           # softmax → p
    uniform_logits = torch.zeros_like(p)                     # softmax → uniform

    alphas = np.linspace(0.0, 1.0, 50)
    kl_vals, jsd_vals, ewkl_vals = [], [], []
    for a in alphas:
        # Interpolate logits: a=0 perfect, a=1 uniform
        logits = (1 - a) * perfect_logits + a * uniform_logits
        kl_vals.append(kl_divergence_loss(p, logits).item())
        jsd_vals.append(jsd_loss(p, logits).item())
        ewkl_vals.append(entropy_weighted_kl_loss(p, logits, alpha=1.0).item())

    ax = axes[0]
    ax.plot(alphas, kl_vals,   label="KL divergence",          linewidth=2, color="#3b6fb5")
    ax.plot(alphas, jsd_vals,  label="JSD",                    linewidth=2, color="#2e7d32")
    ax.plot(alphas, ewkl_vals, label="Entropy-weighted KL (α=1.0)",
            linewidth=2, color="#d8552c", linestyle="--")
    ax.axhline(np.log(2), color="grey", linestyle=":", linewidth=1,
               label="ln 2 (JSD upper bound)")
    ax.set_xlabel("Prediction degradation factor\n(0 = perfect, 1 = uniform)")
    ax.set_ylabel("Loss value [nats]")
    ax.set_title(f"A: Loss vs. prediction quality\n(target H(p) = {H_p:.2f} nats)",
                 fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ------ Panel B: per-image loss vs. target entropy ------
    soft = np.load(PROJECT_ROOT / "data" / "cifar10h-probs.npy")
    p_all = torch.from_numpy(soft).float()
    # "bad" prediction: uniform for everything
    uniform_logits_all = torch.zeros_like(p_all)

    H_all   = _entropy_from_probs(p_all).numpy()                                          # in nats
    kl_all  = kl_divergence_loss(p_all, uniform_logits_all, reduction="none").numpy()
    jsd_all = jsd_loss(p_all, uniform_logits_all, reduction="none").numpy()
    ewkl_all = entropy_weighted_kl_loss(p_all, uniform_logits_all, alpha=1.0,
                                         reduction="none").numpy()

    ax = axes[1]
    # Subsample for plotting clarity
    rng = np.random.default_rng(0)
    sub = rng.choice(len(H_all), size=2000, replace=False)
    ax.scatter(H_all[sub], kl_all[sub],   s=4, alpha=0.4, color="#3b6fb5", label="KL")
    ax.scatter(H_all[sub], jsd_all[sub],  s=4, alpha=0.4, color="#2e7d32", label="JSD")
    ax.scatter(H_all[sub], ewkl_all[sub], s=4, alpha=0.4, color="#d8552c",
               label="EWKL (α=1.0)")
    ax.set_xlabel("Target entropy H(p)  [nats]")
    ax.set_ylabel("Per-image loss  [nats]")
    ax.set_title("B: Per-image loss when prediction is uniform\n"
                 "(scatter = real CIFAR-10H targets)",
                 fontweight="bold")
    ax.legend(frameon=False, fontsize=9, markerscale=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Comparing the three loss functions used in this project",
        fontsize=12, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    out = FIG_DIR / "07_loss_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out.name}")


if __name__ == "__main__":
    make_figure()
