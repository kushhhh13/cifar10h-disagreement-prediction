"""
failure_cases.py
================
Compulsory Analysis 2 (§6.4): Failure Case Analysis.

Surface the test images where the model's predicted distribution is most
badly wrong, and present each as a labelled case study with:
    image, true distribution, predicted distribution,
    true entropy, predicted entropy, and a hypothesis category.

DEFINING "FAILURE" — methodological choice
------------------------------------------
There are two natural ways to rank a test image as "a failure":

  1. KL(p || q) — the per-image training metric. Will surface images where
     the model put very low mass where humans put high mass. This catches
     "confident-wrong" failures.

  2. |H(q) - H(p)| — entropy gap. Will surface images where the model
     misjudged the LEVEL of disagreement, regardless of where it placed
     the mass. This catches "calibration" failures.

We use KL as the primary ranker because the brief frames the task as
"distribution prediction", and KL is the canonical distance for that.
But we also report the entropy gap and label each case so the report
discusses both failure modes.

USAGE
-----
    python src/failure_cases.py --run ft_kl --n 9
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from data_pipeline import (
    CIFAR10_MEAN, CIFAR10_STD, CIFAR10_CLASSES, NUM_CLASSES,
    shannon_entropy, make_stratified_split, RANDOM_SEED,
)
from models import cifar_resnet18
from evaluate import per_image_kl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
FIG_DIR  = PROJECT_ROOT / "outputs" / "figures"
RES_DIR  = PROJECT_ROOT / "outputs" / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def select_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def categorise_failure(p: np.ndarray, q: np.ndarray) -> str:
    """
    Heuristic auto-label for the failure mode. The user should still
    review and adjust during manual analysis, but this gives a starting
    label for each case.

    Categories:
      - "confident_wrong":     model peaks on a class with little human support
      - "over_uncertain":      model spread too thin where humans agreed
      - "under_uncertain":     model peaked where humans were spread
      - "wrong_mode":          model and humans peaked on different classes
      - "subtle_misalignment": modal classes match but mass is misallocated

    Decision order matters: extreme entropy gaps are checked BEFORE the
    modal-mismatch check because a near-uniform q can have a meaningless
    argmax.
    """
    p_top = int(p.argmax())
    q_top = int(q.argmax())
    q_top_mass = float(q[q_top])
    H_p = float(-(p * np.log(p + 1e-12)).sum())
    H_q = float(-(q * np.log(q + 1e-12)).sum())

    # Check extreme entropy gaps first; these are calibration failures
    # whose modal-class disagreement is incidental.
    if H_q > H_p + 1.0:
        return "over_uncertain"
    if H_p > H_q + 0.5 and q_top_mass > 0.7:
        return "under_uncertain"

    # Modal-class disagreement (after we've ruled out calibration extremes)
    if p_top != q_top and q_top_mass > 0.6:
        return "confident_wrong"
    if p_top != q_top:
        return "wrong_mode"

    return "subtle_misalignment"


def collect_predictions_for_test(model, device, batch_size: int = 128):
    """Run the model on the test split and return p, q, indices, and image array."""
    soft = np.load(PROJECT_ROOT / "data" / "cifar10h-probs.npy").astype(np.float32)
    _, _, test_idx = make_stratified_split(soft, seed=RANDOM_SEED)

    cifar = torchvision.datasets.CIFAR10(
        root=str(PROJECT_ROOT / "data" / "cifar10"),
        train=False, download=True,
    )
    images_uint8 = cifar.data
    normalize = T.Normalize(CIFAR10_MEAN, CIFAR10_STD)

    p_chunks, q_chunks = [], []
    for start in range(0, len(test_idx), batch_size):
        chunk_idx = test_idx[start:start + batch_size]
        batch = []
        for i in chunk_idx:
            t = torch.from_numpy(images_uint8[int(i)]).permute(2, 0, 1).float() / 255.0
            batch.append(normalize(t))
        x = torch.stack(batch).to(device)
        with torch.no_grad():
            q = F.softmax(model(x, return_logits=True), dim=-1).cpu().numpy()
        q_chunks.append(q)
        p_chunks.append(soft[chunk_idx])

    p = np.concatenate(p_chunks, axis=0)
    q = np.concatenate(q_chunks, axis=0)
    return p, q, test_idx, images_uint8


def make_failure_figure(
    p: np.ndarray, q: np.ndarray, test_idx: np.ndarray,
    images_uint8: np.ndarray, run_name: str, save_path: Path,
    json_path: Path, n: int = 9,
):
    """
    Build a grid of failure cases. Each case = 2 stacked subplots:
      top: image with title summarising the failure
      bot: bar plot of true (black) vs predicted (blue) distribution

    The top-N failures by KL(p||q) are shown.
    """
    H_true = shannon_entropy(p)
    H_pred = shannon_entropy(q)
    kl_per = per_image_kl(p, q)
    order = np.argsort(kl_per)[::-1]   # descending: worst first
    picks = order[:n]

    # Compose JSON dump of failure cases
    cases = []
    for rank, sample_i in enumerate(picks):
        cifar_idx = int(test_idx[sample_i])
        cat = categorise_failure(p[sample_i], q[sample_i])
        cases.append({
            "rank": rank + 1,
            "cifar10_test_idx": cifar_idx,
            "kl_p_q": float(kl_per[sample_i]),
            "true_entropy_bits": float(H_true[sample_i]),
            "pred_entropy_bits": float(H_pred[sample_i]),
            "true_distribution": p[sample_i].tolist(),
            "pred_distribution": q[sample_i].tolist(),
            "true_modal_class":  CIFAR10_CLASSES[int(p[sample_i].argmax())],
            "pred_modal_class":  CIFAR10_CLASSES[int(q[sample_i].argmax())],
            "auto_category":     cat,
        })
    json_path.write_text(json.dumps({"run": run_name, "cases": cases}, indent=2))
    print(f"saved {json_path.name} (top-{n} failures by KL)")

    # Build figure
    cols = 3
    rows = (n + cols - 1) // cols
    fig = plt.figure(figsize=(4.5 * cols, 4.5 * rows))
    gs = gridspec.GridSpec(rows * 2, cols, hspace=0.55, wspace=0.30,
                            height_ratios=[1.6, 1.0] * rows)

    cat_color = {
        "confident_wrong":     "#c62828",
        "wrong_mode":          "#e8643b",
        "over_uncertain":      "#7b59c2",
        "under_uncertain":     "#3091c2",
        "subtle_misalignment": "#777777",
    }

    for k, sample_i in enumerate(picks):
        r, c = (k // cols), (k % cols)
        cifar_idx = int(test_idx[sample_i])

        # Image panel
        ax_img = fig.add_subplot(gs[2 * r, c])
        ax_img.imshow(images_uint8[cifar_idx]); ax_img.set_xticks([]); ax_img.set_yticks([])
        cat = categorise_failure(p[sample_i], q[sample_i])
        true_top = CIFAR10_CLASSES[int(p[sample_i].argmax())]
        pred_top = CIFAR10_CLASSES[int(q[sample_i].argmax())]
        ax_img.set_title(
            f"#{k+1}  idx={cifar_idx}\n"
            f"KL={kl_per[sample_i]:.2f} | H(p)={H_true[sample_i]:.2f} → H(q)={H_pred[sample_i]:.2f}\n"
            f"true: {true_top} ({p[sample_i].max():.2f})  →  pred: {pred_top} ({q[sample_i].max():.2f})\n"
            f"category: {cat.replace('_', ' ')}",
            fontsize=8.5, color=cat_color.get(cat, "black"),
        )

        # Distribution panel
        ax_p = fig.add_subplot(gs[2 * r + 1, c])
        x_pos = np.arange(NUM_CLASSES)
        w = 0.4
        ax_p.bar(x_pos - w/2, p[sample_i], w, color="black", label="true p")
        ax_p.bar(x_pos + w/2, q[sample_i], w, color="#3b6fb5", label="pred q")
        ax_p.set_xticks(x_pos)
        ax_p.set_xticklabels([c[:3] for c in CIFAR10_CLASSES], rotation=90, fontsize=7)
        ax_p.set_ylim(0, 1)
        ax_p.set_yticks([0, 0.5, 1])
        ax_p.tick_params(axis="y", labelsize=7)
        ax_p.legend(fontsize=7, frameon=False, loc="upper right")
        for spine in ("top", "right"):
            ax_p.spines[spine].set_visible(False)

    fig.suptitle(
        f"Failure case analysis — {run_name}\n"
        f"Top {n} test images ranked by KL(p || q). Each card shows the image, "
        f"distribution comparison, and an auto-labelled failure mode.",
        fontweight="bold", fontsize=11.5, y=1.00,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {save_path.name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="ft_kl")
    parser.add_argument("--n", type=int, default=9, help="number of cases to show")
    args = parser.parse_args()

    device = select_device()
    print(f"[failures] device: {device}")
    model = cifar_resnet18()
    ckpt = torch.load(CKPT_DIR / f"{args.run}_best.pt",
                      map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"] if "model_state" in ckpt else ckpt)
    model = model.to(device).eval()

    p, q, test_idx, images_uint8 = collect_predictions_for_test(model, device)

    out_fig  = FIG_DIR / f"16_failure_cases_{args.run}.png"
    out_json = RES_DIR / f"phase8_failure_cases_{args.run}.json"
    make_failure_figure(p, q, test_idx, images_uint8, args.run, out_fig, out_json, n=args.n)


if __name__ == "__main__":
    main()
