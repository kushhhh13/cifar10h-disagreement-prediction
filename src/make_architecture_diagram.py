"""
make_architecture_diagram.py
============================
Generates the required architecture diagram and parameter-count summary
table for the report (brief section 5.2).

Run from the project root:
    python src/make_architecture_diagram.py

Produces in outputs/figures/:
    05_architecture_diagram.png
    06_parameter_count_table.png   (visual rendering of the table)
    06_parameter_count_table.md    (markdown source you can paste into the report)
"""

from __future__ import annotations
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

from models import cifar_resnet18, cifar_resnet34, count_params, parameter_summary_table

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
def draw_architecture_diagram(save_path: Path):
    """
    Draw a horizontal block diagram of the CIFAR-adapted ResNet-18 + head.

    Each block shows:
        - what the block is (e.g. "Stage 1: 2 BasicBlocks")
        - output spatial size and channel count
        - approximate parameter count (for comparison across stages)
    """
    fig, ax = plt.subplots(figsize=(15, 5.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # Colour palette --------
    C_INPUT  = "#dbe9ff"
    C_STEM   = "#bfe6c9"
    C_STAGE  = "#9ed1c1"
    C_GAP    = "#f4d29e"
    C_HEAD   = "#f3a78a"
    C_TEMP   = "#e6a4d4"
    C_OUTPUT = "#dbe9ff"

    blocks = [
        # (x, y, w, h, color, top_text, mid_text, bottom_text)
        ( 0.5, 3.0,  9, 4, C_INPUT,  "Input",   "32×32×3",            "RGB image"),
        (10.5, 3.0,  9, 4, C_STEM,   "Stem",    "3×3 conv s=1\nBN + ReLU", "32×32×64\n~1.9k params"),
        (20.5, 3.0,  9, 4, C_STAGE,  "Stage 1", "2× BasicBlock",      "32×32×64\n~148k params"),
        (30.5, 3.0,  9, 4, C_STAGE,  "Stage 2", "2× BasicBlock\n(first stride 2)", "16×16×128\n~526k params"),
        (40.5, 3.0,  9, 4, C_STAGE,  "Stage 3", "2× BasicBlock\n(first stride 2)", "8×8×256\n~2.10M params"),
        (50.5, 3.0,  9, 4, C_STAGE,  "Stage 4", "2× BasicBlock\n(first stride 2)", "4×4×512\n~8.39M params"),
        (60.5, 3.0,  9, 4, C_GAP,    "GAP",     "AdaptiveAvgPool\n4×4 → 1×1",      "1×1×512"),
        (70.5, 3.0,  9, 4, C_HEAD,   "Head",    "Linear(512→10)\nor MLP(512→256→10)", "10 logits\n5.1k–135k"),
        (80.5, 3.0,  9, 4, C_TEMP,   "Temp /T", "logits / T\n(T fixed or learned)", "scaled logits"),
        (90.5, 3.0,  9, 4, C_OUTPUT, "Softmax", "softmax(·)",         "10-dim\nq(y|x)\nsums to 1"),
    ]

    for (x, y, w, h, color, top, mid, bot) in blocks:
        rect = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.2,rounding_size=0.3",
            linewidth=1.0, edgecolor="black", facecolor=color, alpha=0.95,
        )
        ax.add_patch(rect)
        # Top label (bold)
        ax.text(x + w/2, y + h - 0.55, top,
                ha="center", va="top", fontsize=9.5, fontweight="bold")
        # Middle text
        ax.text(x + w/2, y + h/2 - 0.05, mid,
                ha="center", va="center", fontsize=8)
        # Bottom info
        ax.text(x + w/2, y + 0.45, bot,
                ha="center", va="bottom", fontsize=7.5,
                style="italic", color="#333333")

    # Arrows between blocks
    arrow_kwargs = dict(arrowstyle="->", lw=1.2, color="black")
    for x_start in [9.5, 19.5, 29.5, 39.5, 49.5, 59.5, 69.5, 79.5, 89.5]:
        ax.annotate("", xy=(x_start + 1.0, 5.0), xytext=(x_start, 5.0),
                    arrowprops=arrow_kwargs)

    # Title and legend
    ax.set_title(
        "CIFAR-adapted ResNet-18 with prediction head for soft-label output\n"
        "Output: 10-dimensional probability distribution q(y|x) over CIFAR-10 classes",
        fontsize=11, fontweight="bold", pad=18,
    )

    # Annotation block at the bottom: design notes
    notes = (
        "Key design points (vs. ImageNet ResNet-18):\n"
        "  • Stem is 3×3 stride 1 (not 7×7 stride 2) — preserves spatial info on 32×32 input\n"
        "  • No initial max-pool — same reason\n"
        "  • Spatial size enters residual blocks at 32×32, downsamples gradually 32→32→16→8→4"
    )
    ax.text(0.5, 1.5, notes, fontsize=8.5, ha="left", va="top",
            family="monospace", bbox=dict(boxstyle="round,pad=0.4",
                                          facecolor="#f8f8f4", edgecolor="#888"))

    # Channel-count legend
    legend_handles = [
        mpatches.Patch(color=C_INPUT,  label="Input / Output"),
        mpatches.Patch(color=C_STEM,   label="Stem"),
        mpatches.Patch(color=C_STAGE,  label="Residual stage"),
        mpatches.Patch(color=C_GAP,    label="Pooling"),
        mpatches.Patch(color=C_HEAD,   label="Prediction head"),
        mpatches.Patch(color=C_TEMP,   label="Temperature scaling"),
    ]
    ax.legend(handles=legend_handles, loc="upper center",
              bbox_to_anchor=(0.5, -0.02), ncol=6, frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"saved {save_path.name}")


# --------------------------------------------------------------------------
def render_parameter_table(save_path_png: Path, save_path_md: Path):
    """
    Render the parameter-count summary as both a PNG (for inclusion in
    figure-only contexts) and as a markdown file (for inclusion in the report).
    """
    md = parameter_summary_table()
    save_path_md.write_text(md + "\n")
    print(f"saved {save_path_md.name}")

    # Build a matplotlib bar chart visualisation
    rows = []
    for line in md.splitlines()[2:]:
        # line: | name | total | trainable |
        parts = [p.strip() for p in line.split("|")[1:-1]]
        if len(parts) == 3:
            name, total, _ = parts
            rows.append((name, int(total.replace(",", ""))))

    fig, ax = plt.subplots(figsize=(10, 4.5))
    names = [r[0] for r in rows]
    totals = [r[1] for r in rows]
    colors = plt.cm.tab10(range(len(rows)))
    bars = ax.barh(names, totals, color=colors, edgecolor="black", linewidth=0.4)
    ax.set_xlabel("Total parameters")
    ax.set_title("Parameter count by model variant", fontweight="bold")
    ax.invert_yaxis()
    for bar, val in zip(bars, totals):
        ax.text(val * 1.005, bar.get_y() + bar.get_height()/2,
                f"{val:,}", va="center", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(save_path_png, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"saved {save_path_png.name}")


# --------------------------------------------------------------------------
if __name__ == "__main__":
    draw_architecture_diagram(FIG_DIR / "05_architecture_diagram.png")
    render_parameter_table(
        FIG_DIR / "06_parameter_count_table.png",
        FIG_DIR / "06_parameter_count_table.md",
    )
    print("\nMarkdown table preview:\n")
    print(parameter_summary_table())
