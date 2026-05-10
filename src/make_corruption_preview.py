"""
make_corruption_preview.py
==========================
Generate a small reference figure showing what each corruption type at
each severity actually looks like on a real CIFAR-10 image. This is for
the report's robustness section, so the examiner can see the corruptions
are visually reasonable.

Run:
    python src/make_corruption_preview.py
Output:
    outputs/figures/13b_corruption_preview.png
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torchvision

from robustness import CORRUPTION_FUNCS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"


def main():
    cifar = torchvision.datasets.CIFAR10(
        root=str(PROJECT_ROOT / "data" / "cifar10"),
        train=False, download=True,
    )
    # Pick an image with clear semantics. Image idx 0 is usually a horse-ish thing in CIFAR-10 test.
    # We'll pick a few diverse images.
    pick_indices = [0, 1, 6, 14, 25]
    pretty = {"gaussian_noise": "Gaussian noise",
              "gaussian_blur":  "Gaussian blur",
              "contrast":       "Contrast"}

    n_corr = len(CORRUPTION_FUNCS)
    n_sev  = 5
    fig, axes = plt.subplots(n_corr, n_sev, figsize=(2.0 * n_sev, 2.0 * n_corr))
    img = cifar.data[6]  # one fixed test image

    for row, corr_type in enumerate(("gaussian_noise", "gaussian_blur", "contrast")):
        for col in range(n_sev):
            ax = axes[row, col]
            ax.imshow(CORRUPTION_FUNCS[corr_type](img, col))
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(f"severity {col}", fontsize=10)
            if col == 0:
                ax.set_ylabel(pretty[corr_type], fontsize=10, fontweight="bold")

    fig.suptitle("Corruption preview on a CIFAR-10 test image\n"
                 "(severity 0 = clean; severity 4 = worst)",
                 fontweight="bold", fontsize=11, y=1.02)
    fig.tight_layout()
    out = FIG_DIR / "13b_corruption_preview.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out.name}")


if __name__ == "__main__":
    main()
