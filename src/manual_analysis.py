"""
manual_analysis.py
==================
Compulsory Analysis 3 (§6.4): Manual Disagreement-Source Analysis.

THIS IS THE PART YOU DO BY HAND.
--------------------------------
The brief explicitly says (§6.4): "this part must be done manually. Each
team member must be able to discuss at least some of the inspected images
during the viva."

This script does NOT do the analysis. It does the SCAFFOLDING:
  1. Picks 25 high-disagreement test images and assembles them into a
     single labelled grid figure (one image per cell, numbered 1..25,
     with each image's true distribution shown beneath it).
  2. Generates a starter CSV with one row per image, pre-filled with the
     CIFAR-10 index, true entropy, true modal class, and the top-2
     contested classes -- but with EMPTY 'category' and 'notes' columns
     for you to fill in.
  3. Prints the suggested category vocabulary.

You then look at the figure, fill out the CSV (paper or text editor),
and the report includes a summary of categories.

CATEGORY VOCABULARY (suggested by the brief)
--------------------------------------------
  - ambiguous_identity       (the object IS legitimately between two classes)
  - poor_image_quality       (low resolution / noise / motion blur in original)
  - multi_object             (more than one object in frame, different classes)
  - boundary_case            (edge of class definition, e.g. small breed dog
                              that looks somewhat like a cat)
  - cropping_or_pose         (object cropped at a weird angle so identity unclear)
  - other                    (anything else; explain in notes)

USAGE
-----
    python src/manual_analysis.py
    # then open outputs/figures/17_manual_inspection_grid.png
    # and outputs/results/manual_disagreement_form.csv
"""

from __future__ import annotations
import argparse
import csv
from pathlib import Path

import numpy as np
import torchvision
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from data_pipeline import (
    CIFAR10_CLASSES, NUM_CLASSES,
    shannon_entropy, make_stratified_split, RANDOM_SEED,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR  = PROJECT_ROOT / "outputs" / "figures"
RES_DIR  = PROJECT_ROOT / "outputs" / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


CATEGORY_VOCAB = [
    "ambiguous_identity",
    "poor_image_quality",
    "multi_object",
    "boundary_case",
    "cropping_or_pose",
    "other",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=25,
                        help="number of high-disagreement images to surface")
    parser.add_argument("--seed", type=int, default=0,
                        help="seed for random sampling within the high-H pool")
    args = parser.parse_args()

    # Load test images and labels
    cifar = torchvision.datasets.CIFAR10(
        root=str(PROJECT_ROOT / "data" / "cifar10"),
        train=False, download=True,
    )
    images_uint8 = cifar.data
    soft = np.load(PROJECT_ROOT / "data" / "cifar10h-probs.npy")
    H = shannon_entropy(soft)

    # Restrict to the test split (so we only label images outside training)
    _, _, test_idx = make_stratified_split(soft, seed=RANDOM_SEED)
    test_idx_array = np.array(sorted(set(test_idx.tolist())))
    H_test = H[test_idx_array]

    # Pick the top-K most ambiguous test images, then randomly sample N from them
    # (using a slightly larger pool so the selection is varied across re-runs)
    pool_size = max(args.n * 3, 75)
    high_pool = test_idx_array[np.argsort(H_test)[-pool_size:]]
    rng = np.random.default_rng(args.seed)
    picks = rng.choice(high_pool, size=args.n, replace=False)
    # Sort by entropy descending so the worst ones are first
    picks = np.array(sorted(picks, key=lambda i: -H[i]))

    # ---- Build the inspection grid figure ----
    cols = 5
    rows = (args.n + cols - 1) // cols

    # Each cell has 2 sub-rows: image (taller) and bar plot (shorter)
    fig = plt.figure(figsize=(3.2 * cols, 4.0 * rows))
    gs = gridspec.GridSpec(rows * 2, cols, hspace=0.42, wspace=0.28,
                            height_ratios=[1.5, 1.0] * rows)

    for k, idx in enumerate(picks):
        r, c = (k // cols), (k % cols)
        idx = int(idx)
        top2 = np.argsort(soft[idx])[::-1][:2]

        # Image panel
        ax_img = fig.add_subplot(gs[2 * r, c])
        ax_img.imshow(images_uint8[idx]); ax_img.set_xticks([]); ax_img.set_yticks([])
        ax_img.set_title(
            f"#{k + 1}   idx={idx}   H={H[idx]:.2f}\n"
            f"{CIFAR10_CLASSES[top2[0]]} ({soft[idx, top2[0]]:.2f})  vs  "
            f"{CIFAR10_CLASSES[top2[1]]} ({soft[idx, top2[1]]:.2f})",
            fontsize=8.5,
        )

        # Distribution panel
        ax_p = fig.add_subplot(gs[2 * r + 1, c])
        ax_p.bar(range(NUM_CLASSES), soft[idx], color="black",
                 edgecolor="white", linewidth=0.3)
        ax_p.set_xticks(range(NUM_CLASSES))
        ax_p.set_xticklabels([cls[:3] for cls in CIFAR10_CLASSES],
                             rotation=90, fontsize=6.5)
        ax_p.set_ylim(0, 1)
        ax_p.set_yticks([0, 0.5, 1])
        ax_p.tick_params(axis="y", labelsize=7)
        for spine in ("top", "right"):
            ax_p.spines[spine].set_visible(False)

    fig.suptitle(
        f"Manual disagreement-source inspection grid ({args.n} high-entropy test images)\n"
        f"Use these images to fill out the manual_disagreement_form.csv. "
        f"Each team member should be able to discuss at least some of these in the viva.",
        fontweight="bold", fontsize=11.5, y=1.00,
    )
    fig.tight_layout()
    grid_path = FIG_DIR / "17_manual_inspection_grid.png"
    fig.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {grid_path.name}")

    # ---- Generate the starter CSV ----
    csv_path = RES_DIR / "manual_disagreement_form.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "rank_in_grid", "cifar10_test_idx", "true_entropy_bits",
            "true_modal_class", "second_class", "modal_prob", "second_prob",
            "category", "notes",
        ])
        for k, idx in enumerate(picks):
            idx = int(idx)
            top2 = np.argsort(soft[idx])[::-1][:2]
            w.writerow([
                k + 1, idx, f"{H[idx]:.4f}",
                CIFAR10_CLASSES[top2[0]], CIFAR10_CLASSES[top2[1]],
                f"{soft[idx, top2[0]]:.3f}", f"{soft[idx, top2[1]]:.3f}",
                "",   # CATEGORY -- you fill this in
                "",   # NOTES -- free-form
            ])
    print(f"saved {csv_path.name}")
    print(f"  -> open {grid_path.name} alongside this CSV and fill in the 'category' column.")
    print(f"  -> suggested vocabulary:")
    for c in CATEGORY_VOCAB:
        print(f"       - {c}")
    print()
    print("  After filling in the CSV, run:")
    print("      python src/manual_analysis.py --summarise")


def summarise():
    """Read the CSV, count categories, save a small summary figure for the report."""
    csv_path = RES_DIR / "manual_disagreement_form.csv"
    if not csv_path.exists():
        print("CSV not found. Run without --summarise first.")
        return
    counts: dict = {}
    rows = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            rows.append(row)
            cat = (row.get("category") or "").strip()
            if cat:
                counts[cat] = counts.get(cat, 0) + 1

    if not counts:
        print("No categories filled in yet. Edit the CSV and re-run.")
        return

    print("Category counts:")
    for cat, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {cat}: {n}")

    # Bar chart
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = sorted(counts, key=lambda k: -counts[k])
    vals = [counts[k] for k in labels]
    colors = plt.cm.tab10(range(len(labels)))
    bars = ax.bar(labels, vals, color=colors, edgecolor="black", linewidth=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.05,
                str(v), ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Number of inspected images")
    ax.set_title("Manual disagreement-source category counts",
                 fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    out = FIG_DIR / "18_manual_disagreement_categories.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out.name}")


if __name__ == "__main__":
    import sys
    if "--summarise" in sys.argv:
        summarise()
    else:
        main()
