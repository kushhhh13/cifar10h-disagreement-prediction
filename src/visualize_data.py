"""
visualize_data.py
=================
Generates the four data-stage visualisations REQUIRED by the project brief
(section 4.3 / "Required visualizations at the data stage"):

  1. Histogram of true entropy values across the dataset.
  2. Per-class average entropy plot.
  3. Confusion-style matrix derived from annotator distributions.
  4. Example grid showing very low-entropy and very high-entropy images
     along with their annotator distributions.

Run from the project root:
    python src/visualize_data.py

Outputs land in outputs/figures/.
"""

from __future__ import annotations
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from data_pipeline import (
    shannon_entropy,
    CIFAR10_CLASSES,
    NUM_CLASSES,
    LOG2_10,
)

# ---- paths --------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR     = PROJECT_ROOT / "data"
FIG_DIR      = PROJECT_ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---- styling ------------------------------------------------------------
plt.rcParams.update({
    "figure.dpi":      120,
    "savefig.dpi":     150,
    "font.size":       10,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.titleweight":  "bold",
})


# ---- 1. entropy histogram ----------------------------------------------
def figure_entropy_histogram(soft_labels: np.ndarray, save_path: Path):
    """
    A histogram of entropy values across all 10,000 images.

    Reading guide for the report:
    - The huge spike near 0 reflects that most images had near-unanimous
      annotator agreement (low disagreement).
    - The right tail captures the genuinely ambiguous images -- these are
      the ones we most care about predicting correctly.
    """
    H = np.clip(shannon_entropy(soft_labels), 0, LOG2_10)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts, bins, _ = ax.hist(H, bins=50, color="#3b6fb5",
                               edgecolor="white", linewidth=0.4)
    ax.axvline(H.mean(),  color="#d8552c", lw=1.4, ls="--",
               label=f"mean = {H.mean():.3f}")
    ax.axvline(np.median(H), color="#e8a13b", lw=1.4, ls=":",
               label=f"median = {np.median(H):.3f}")
    ax.axvline(LOG2_10, color="grey", lw=1.0, ls="-", alpha=0.5,
               label=f"max possible = log₂(10) = {LOG2_10:.3f}")
    ax.set_xlabel("Shannon entropy H(p)  [bits]")
    ax.set_ylabel("Number of images")
    ax.set_title("CIFAR-10H: distribution of annotator-disagreement entropy")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {save_path.name}")


# ---- 2. per-class average entropy --------------------------------------
def figure_per_class_entropy(soft_labels: np.ndarray, save_path: Path):
    """
    Mean entropy per class (using the modal-class as the class assignment).

    Reading guide:
    - Some classes are inherently more confusable than others. For CIFAR-10
      we expect 'cat' and 'dog' to have higher mean entropy than e.g.
      'truck' or 'ship'. If your plot shows that pattern, that's a real
      signal -- mention it in the analysis section.
    """
    H = np.clip(shannon_entropy(soft_labels), 0, LOG2_10)
    modal = soft_labels.argmax(axis=1)
    means = np.array([H[modal == c].mean() for c in range(NUM_CLASSES)])
    stds  = np.array([H[modal == c].std()  for c in range(NUM_CLASSES)])
    order = np.argsort(means)  # ascending -- easier to read

    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, NUM_CLASSES))
    bars = ax.bar(range(NUM_CLASSES),
                  means[order], yerr=stds[order],
                  color=colors, capsize=4, edgecolor="white")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_xticklabels([CIFAR10_CLASSES[i] for i in order], rotation=30, ha="right")
    ax.set_ylabel("Mean entropy  [bits]")
    ax.set_title("Per-class average annotator-disagreement entropy "
                 "(sorted ascending)")
    # Annotate bar tops with the mean values
    for b, v in zip(bars, means[order]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {save_path.name}")


# ---- 3. confusion-style matrix from annotator distributions ------------
def figure_confusion_matrix(soft_labels: np.ndarray, save_path: Path):
    """
    Build a class-x-class 'confusion' matrix from annotator distributions.

    Definition we use here:
        M[i, j] = average over images-where-modal-class-is-i of p(y=j | image)
    Diagonal = how confidently a class's images were given that class.
    Off-diagonal = which other classes drew probability mass.

    Reading guide:
    - The diagonal will be high (these are the "correct" choices on average).
    - Look for off-diagonal hot-spots -- e.g. cat<->dog, deer<->horse,
      automobile<->truck. These are class pairs that are intrinsically
      hard, and your model's predicted distribution should mirror this
      structure (a viva point).
    """
    modal = soft_labels.argmax(axis=1)
    M = np.zeros((NUM_CLASSES, NUM_CLASSES))
    for i in range(NUM_CLASSES):
        rows = soft_labels[modal == i]
        if len(rows) > 0:
            M[i] = rows.mean(axis=0)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(M, cmap="magma_r", vmin=0, vmax=M.diagonal().max())
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_xticklabels(CIFAR10_CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_yticklabels(CIFAR10_CLASSES)
    ax.set_xlabel("Annotator-chosen class j")
    ax.set_ylabel("Modal-class group i")
    ax.set_title("Mean annotator distribution per modal class\n"
                 "(diagonal = self-agreement, off-diagonal = confusion)")
    # Annotate cells (only those above a threshold so the figure stays readable)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            v = M[i, j]
            if v > 0.005:
                color = "white" if v > M.max() / 2 else "black"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color=color, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="avg p(y=j | i)")
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {save_path.name}")


# ---- 4. example grid ----------------------------------------------------
def figure_example_grid(
    soft_labels: np.ndarray,
    cifar10_test_images: np.ndarray | None,
    save_path: Path,
    n_low: int = 5,
    n_high: int = 5,
):
    """
    Show example images at low and high entropy, alongside their annotator
    distributions.

    cifar10_test_images: (10000, 32, 32, 3) uint8 array, OR None.
        If None we still plot the distributions but with grey image stubs --
        useful in environments where torchvision can't download CIFAR-10.

    Sampling logic:
    - low-entropy: pick the lowest-H images
    - high-entropy: pick the highest-H images (the most ambiguous)

    Reading guide:
    - In the low-entropy row you should see canonical, easy examples.
    - In the high-entropy row you should see images that are blurry,
      cropped weirdly, or fall between two classes (a horse-deer in the
      distance, a cat-dog at low resolution, etc.). Manually inspect
      these images for your "Manual Disagreement Source Analysis"
      compulsory analysis later.
    """
    H = np.clip(shannon_entropy(soft_labels), 0, LOG2_10)
    low_idx  = np.argsort(H)[:n_low]
    high_idx = np.argsort(H)[-n_high:][::-1]

    fig = plt.figure(figsize=(2.2 * (n_low + n_high), 4.5))
    gs = gridspec.GridSpec(2, n_low + n_high, height_ratios=[2, 1],
                           hspace=0.4, wspace=0.3)

    def _plot_col(col, idx, label_color):
        # image
        ax_img = fig.add_subplot(gs[0, col])
        if cifar10_test_images is not None:
            ax_img.imshow(cifar10_test_images[idx])
        else:
            ax_img.imshow(np.full((32, 32, 3), 200, dtype=np.uint8))
            ax_img.text(16, 16, "img\nnot\nshown", ha="center", va="center",
                        fontsize=7, color="dimgray")
        ax_img.set_xticks([]); ax_img.set_yticks([])
        ax_img.set_title(f"H={H[idx]:.2f}", fontsize=9, color=label_color)
        # distribution bar
        ax_bar = fig.add_subplot(gs[1, col])
        ax_bar.bar(range(NUM_CLASSES), soft_labels[idx],
                   color=label_color, edgecolor="black", linewidth=0.3)
        ax_bar.set_ylim(0, 1)
        ax_bar.set_xticks(range(NUM_CLASSES))
        ax_bar.set_xticklabels([c[:3] for c in CIFAR10_CLASSES],
                               rotation=90, fontsize=7)
        ax_bar.set_yticks([0, 0.5, 1.0])
        ax_bar.tick_params(axis='y', labelsize=7)

    for k, idx in enumerate(low_idx):
        _plot_col(k, idx, "#2e7d32")  # green = low disagreement
    for k, idx in enumerate(high_idx):
        _plot_col(n_low + k, idx, "#c62828")  # red = high disagreement

    fig.suptitle("Example images: low-entropy (green) vs high-entropy (red) "
                 "with annotator distributions", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {save_path.name}")


# ---- main ---------------------------------------------------------------
def main():
    soft = np.load(DATA_DIR / "cifar10h-probs.npy")
    print(f"Loaded soft labels: {soft.shape}")

    # Try to load CIFAR-10 test images for figure 4. If torchvision can't
    # download (e.g. running offline), fall back to image stubs.
    cifar_imgs = None
    try:
        import torchvision
        cifar = torchvision.datasets.CIFAR10(
            root=str(DATA_DIR / "cifar10"),
            train=False, download=True,
        )
        cifar_imgs = cifar.data  # (10000, 32, 32, 3) uint8
        print(f"Loaded CIFAR-10 test images: {cifar_imgs.shape}")
    except Exception as e:
        print(f"Could not load CIFAR-10 images ({e}). "
              f"Figure 4 will use placeholder stubs.")

    figure_entropy_histogram(soft, FIG_DIR / "01_entropy_histogram.png")
    figure_per_class_entropy(soft, FIG_DIR / "02_per_class_entropy.png")
    figure_confusion_matrix(soft, FIG_DIR / "03_confusion_matrix.png")
    figure_example_grid(soft, cifar_imgs, FIG_DIR / "04_example_grid.png")

    print("\nAll four data-stage figures generated in outputs/figures/")


if __name__ == "__main__":
    main()
