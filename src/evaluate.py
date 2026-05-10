"""
evaluate.py
===========
Phase 5: evaluation suite. Computes all four required metrics from §6.1 of
the brief on the held-out test set, for one or more trained checkpoints,
and produces both a summary table and the required visualisations.

METRICS COMPUTED (per checkpoint, on the 2000-image test split)
---------------------------------------------------------------
1. Distribution matching:
     KL(p || q)      mean ± std
     JSD(p, q)       mean ± std
     Cosine sim      mean ± std

2. Entropy prediction quality:
     Pearson r between H(p) and H(q)
     Spearman ρ between H(p) and H(q)

3. Ranking quality:
     Precision@K for K = 100, 200, 500
     ("which top-K images by predicted entropy match top-K by true entropy")

4. Summary table consolidating all of the above.

Plus the required visualisations:
  - 09_pred_vs_true_entropy_scatter.png  : 4-panel scatter (one per checkpoint)
  - 10_loss_comparison_metrics_bars.png  : grouped bars across losses
  - 11_qualitative_examples.png          : low/mid/high disagreement examples

USAGE
-----
    # evaluate the three main fine-tunes:
    python src/evaluate.py --runs ft_kl ft_jsd ft_ewkl

    # evaluate any subset:
    python src/evaluate.py --runs ft_kl
"""

from __future__ import annotations
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from data_pipeline import (
    build_dataloaders, shannon_entropy, CIFAR10_CLASSES, NUM_CLASSES,
)
from models import cifar_resnet18


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
FIG_DIR  = PROJECT_ROOT / "outputs" / "figures"
RES_DIR  = PROJECT_ROOT / "outputs" / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================
# Inference: get predictions from a checkpoint
# =============================================================
@torch.no_grad()
def collect_predictions(
    checkpoint_path: Path,
    test_loader,
    device: torch.device,
    head_kind: str = "linear",
    head_hidden: int = 256,
    learnable_temperature: bool = False,
) -> dict:
    """
    Run a checkpoint's model over the test loader and collect:
        p_true  : (N, K) target distributions
        q_pred  : (N, K) predicted distributions (post-softmax)
        idx     : (N,)   original CIFAR-10 indices for each test sample

    Returns numpy arrays so subsequent metric/plotting code is device-free.
    """
    # Build a model with the same architecture as the checkpoint
    model = cifar_resnet18(
        head=head_kind,
        head_hidden=head_hidden,
        learnable_temperature=learnable_temperature,
    )
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state"] if "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(device).eval()

    p_chunks, q_chunks, idx_chunks = [], [], []
    for batch in test_loader:
        x, p_target, original_idx = batch
        x = x.to(device, non_blocking=True)
        logits = model(x, return_logits=True)
        q_pred = F.softmax(logits, dim=-1)
        p_chunks.append(p_target.cpu().numpy())
        q_chunks.append(q_pred.cpu().numpy())
        idx_chunks.append(np.asarray(original_idx))

    p = np.concatenate(p_chunks, axis=0)
    q = np.concatenate(q_chunks, axis=0)
    idx = np.concatenate(idx_chunks, axis=0)
    return {"p_true": p, "q_pred": q, "idx": idx}


# =============================================================
# Metrics
# =============================================================
def per_image_kl(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    KL(p || q) per row.  In nats.
    """
    return np.sum(p * (np.log(p + eps) - np.log(q + eps)), axis=-1)


def per_image_jsd(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Jensen-Shannon divergence per row. Symmetric, bounded in [0, ln 2].
    """
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * (np.log(p + eps) - np.log(m + eps)), axis=-1)
    kl_qm = np.sum(q * (np.log(q + eps) - np.log(m + eps)), axis=-1)
    return 0.5 * kl_pm + 0.5 * kl_qm


def per_image_cosine(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Cosine similarity per row. In [0, 1] for non-negative vectors.
    """
    num = (p * q).sum(axis=-1)
    den = np.linalg.norm(p, axis=-1) * np.linalg.norm(q, axis=-1) + eps
    return num / den


def precision_at_k(true_scores: np.ndarray, pred_scores: np.ndarray, k: int) -> float:
    """
    Generic Precision@K for ranking by score.

    Args:
        true_scores: (N,) true ranking scores (e.g. H(p))
        pred_scores: (N,) predicted ranking scores (e.g. H(q))
        k: number of top items to consider
    Returns:
        |top-k(true) ∩ top-k(pred)| / k
    """
    if k <= 0 or k > len(true_scores):
        raise ValueError(f"k={k} out of range for n={len(true_scores)}")
    top_true = set(np.argsort(true_scores)[::-1][:k].tolist())
    top_pred = set(np.argsort(pred_scores)[::-1][:k].tolist())
    return len(top_true & top_pred) / k


@dataclass
class EvalSummary:
    run_name: str
    n_test: int
    # Distribution matching
    kl_mean: float;     kl_std: float
    jsd_mean: float;    jsd_std: float
    cosine_mean: float; cosine_std: float
    # Entropy prediction
    pearson_r:  float;  pearson_p:  float
    spearman_r: float;  spearman_p: float
    # Ranking
    p_at_100: float
    p_at_200: float
    p_at_500: float
    # Cheap aux: top-1 modal-class agreement
    modal_top1: float

    def to_dict(self) -> dict:
        return {k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                for k, v in self.__dict__.items()}


def evaluate_run(predictions: dict, run_name: str) -> EvalSummary:
    """
    Compute every required metric for one (run, predictions) pair.
    """
    p = predictions["p_true"]
    q = predictions["q_pred"]
    n = len(p)

    # 1. Distribution matching
    kl_v  = per_image_kl(p, q)
    jsd_v = per_image_jsd(p, q)
    cos_v = per_image_cosine(p, q)

    # 2. Entropy prediction quality
    H_true = shannon_entropy(p)         # bits, but we don't care -- just need correlation
    H_pred = shannon_entropy(q)
    pearson  = stats.pearsonr(H_true, H_pred)
    spearman = stats.spearmanr(H_true, H_pred)

    # 3. Precision@K based on entropy ranking. Only compute K values that fit.
    def safe_p_at_k(k):
        return precision_at_k(H_true, H_pred, k) if k <= n else float("nan")
    p100 = safe_p_at_k(100)
    p200 = safe_p_at_k(200)
    p500 = safe_p_at_k(500)

    # Aux: modal-class top-1 (sanity check that the model isn't garbage)
    modal_p = p.argmax(axis=-1)
    modal_q = q.argmax(axis=-1)
    top1 = float((modal_p == modal_q).mean())

    return EvalSummary(
        run_name=run_name, n_test=n,
        kl_mean=kl_v.mean(),     kl_std=kl_v.std(),
        jsd_mean=jsd_v.mean(),   jsd_std=jsd_v.std(),
        cosine_mean=cos_v.mean(), cosine_std=cos_v.std(),
        pearson_r=pearson.statistic,   pearson_p=pearson.pvalue,
        spearman_r=spearman.statistic, spearman_p=spearman.pvalue,
        p_at_100=p100, p_at_200=p200, p_at_500=p500,
        modal_top1=top1,
    )


# =============================================================
# Visualisations
# =============================================================
def figure_pred_vs_true_entropy(
    runs_predictions: Dict[str, dict],
    summaries: Dict[str, EvalSummary],
    save_path: Path,
):
    """
    Scatter: predicted entropy (y) vs true entropy (x), one panel per run.
    A perfect model would lie on y=x. Required by §6.1.
    """
    n = len(runs_predictions)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.4), squeeze=False)
    axes = axes.flatten()
    for ax, (run_name, pred) in zip(axes, runs_predictions.items()):
        H_true = shannon_entropy(pred["p_true"])
        H_pred = shannon_entropy(pred["q_pred"])
        ax.scatter(H_true, H_pred, s=6, alpha=0.4, color="#3b6fb5", edgecolor="none")
        # y = x reference line
        lim = max(H_true.max(), H_pred.max()) * 1.05
        ax.plot([0, lim], [0, lim], color="black", linestyle="--", linewidth=1.0,
                label="y = x  (perfect)")
        ax.set_xlim(-0.05, lim); ax.set_ylim(-0.05, lim)
        ax.set_xlabel("True entropy H(p)  [bits]")
        ax.set_ylabel("Predicted entropy H(q)  [bits]")
        s = summaries[run_name]
        ax.set_title(f"{run_name}\nPearson r = {s.pearson_r:.3f}, "
                     f"Spearman ρ = {s.spearman_r:.3f}",
                     fontweight="bold", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Predicted vs true entropy on the test set",
                 fontweight="bold", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {save_path.name}")


def figure_metric_bars(summaries: Dict[str, EvalSummary], save_path: Path):
    """
    Grouped bar chart comparing all losses across the main metrics.
    Required by §6.1 ("grouped comparison chart across loss functions").
    """
    runs = list(summaries.keys())
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    axes = axes.flatten()

    metric_specs = [
        ("kl_mean",     "Mean KL(p||q) [nats]",   False, "kl_std"),
        ("jsd_mean",    "Mean JSD(p,q) [nats]",   False, "jsd_std"),
        ("cosine_mean", "Mean cosine similarity", True,  "cosine_std"),
        ("pearson_r",   "Pearson r (entropy)",    True,  None),
        ("spearman_r",  "Spearman ρ (entropy)",   True,  None),
        ("p_at_100",    "Precision@100",          True,  None),
    ]
    colors = plt.cm.tab10(range(len(runs)))

    for ax, (key, label, higher_better, std_key) in zip(axes, metric_specs):
        vals = [getattr(summaries[r], key) for r in runs]
        errs = [getattr(summaries[r], std_key) for r in runs] if std_key else None
        bars = ax.bar(runs, vals, color=colors, yerr=errs,
                      capsize=4, edgecolor="black", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2,
                    b.get_height() + (max(vals) - min(vals)) * 0.02,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_title(label, fontweight="bold", fontsize=10)
        suffix = "  (higher is better)" if higher_better else "  (lower is better)"
        ax.set_xlabel(suffix, fontsize=8.5)
        ax.tick_params(axis="x", labelsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Test-set evaluation metrics by loss function",
                 fontweight="bold", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {save_path.name}")


def figure_qualitative_examples(
    run_name: str,
    pred: dict,
    test_images_uint8: np.ndarray | None,
    save_path: Path,
):
    """
    Pick three regions of disagreement (low / mid / high), and for each,
    pick a few example test images. Show:
        row 1: image
        row 2: true distribution
        row 3: predicted distribution
    Required by §6.1 ("qualitative examples across low to high disagreement").
    """
    p = pred["p_true"]; q = pred["q_pred"]; idx = pred["idx"]
    H = shannon_entropy(p)

    # Pick sample indices at low, mid, high entropy quantiles
    sorted_order = np.argsort(H)
    n = len(H)
    picks = {
        "low":  sorted_order[max(0,    int(0.02 * n))][None].repeat(3),
        "mid":  None,
        "high": sorted_order[min(n-1,  int(0.99 * n))][None].repeat(3),
    }
    # Use 3 distinct images per region
    rng = np.random.default_rng(0)
    low_pool  = sorted_order[: max(50, n // 20)]
    mid_pool  = sorted_order[ n // 2 - 50 : n // 2 + 50 ]
    high_pool = sorted_order[-max(50, n // 20):]
    low_pick  = rng.choice(low_pool,  size=3, replace=False)
    mid_pick  = rng.choice(mid_pool,  size=3, replace=False)
    high_pick = rng.choice(high_pool, size=3, replace=False)
    picks_arr = np.concatenate([low_pick, mid_pick, high_pick])
    region_labels = ["low"] * 3 + ["mid"] * 3 + ["high"] * 3
    region_colors = ["#2e7d32"] * 3 + ["#e8a13b"] * 3 + ["#c62828"] * 3

    fig = plt.figure(figsize=(2.4 * 9, 5.6))
    gs = gridspec.GridSpec(3, 9, height_ratios=[2, 1, 1], hspace=0.5, wspace=0.35)

    for col, (sample_i, region, color) in enumerate(zip(picks_arr, region_labels, region_colors)):
        cifar_idx = int(idx[sample_i])

        # Row 1: image
        ax_img = fig.add_subplot(gs[0, col])
        if test_images_uint8 is not None:
            ax_img.imshow(test_images_uint8[cifar_idx])
        else:
            ax_img.imshow(np.full((32, 32, 3), 220, dtype=np.uint8))
            ax_img.text(16, 16, "image\n(load\nlocally)", ha="center", va="center",
                        fontsize=7, color="dimgray")
        ax_img.set_xticks([]); ax_img.set_yticks([])
        ax_img.set_title(f"{region}-H\nidx={cifar_idx}\nH={H[sample_i]:.2f}",
                         fontsize=8, color=color, fontweight="bold")

        # Row 2: true distribution
        ax_true = fig.add_subplot(gs[1, col])
        ax_true.bar(range(NUM_CLASSES), p[sample_i],
                    color="black", edgecolor="black", linewidth=0.3)
        ax_true.set_ylim(0, 1)
        ax_true.set_xticks(range(NUM_CLASSES))
        ax_true.set_xticklabels([c[:3] for c in CIFAR10_CLASSES],
                                rotation=90, fontsize=6)
        ax_true.set_yticks([0, 0.5, 1])
        ax_true.tick_params(axis="y", labelsize=6)
        if col == 0:
            ax_true.set_ylabel("true p", fontsize=8)

        # Row 3: predicted distribution
        ax_pred = fig.add_subplot(gs[2, col])
        ax_pred.bar(range(NUM_CLASSES), q[sample_i],
                    color=color, edgecolor="black", linewidth=0.3, alpha=0.85)
        ax_pred.set_ylim(0, 1)
        ax_pred.set_xticks(range(NUM_CLASSES))
        ax_pred.set_xticklabels([c[:3] for c in CIFAR10_CLASSES],
                                rotation=90, fontsize=6)
        ax_pred.set_yticks([0, 0.5, 1])
        ax_pred.tick_params(axis="y", labelsize=6)
        if col == 0:
            ax_pred.set_ylabel(f"predicted q\n({run_name})", fontsize=8)

    fig.suptitle(f"Qualitative examples — {run_name}\n"
                 f"3 low-disagreement (left) | 3 mid-disagreement | 3 high-disagreement (right)",
                 fontweight="bold", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {save_path.name}")


# =============================================================
# Summary table renderers
# =============================================================
def summary_to_markdown(summaries: Dict[str, EvalSummary]) -> str:
    header = (
        "| Run | n | KL ↓ | JSD ↓ | Cosine ↑ | Pearson r ↑ | Spearman ρ ↑ "
        "| P@100 ↑ | P@200 ↑ | P@500 ↑ | Modal top-1 |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    rows = []
    for name, s in summaries.items():
        rows.append(
            f"| {name} | {s.n_test} "
            f"| {s.kl_mean:.4f} ± {s.kl_std:.3f} "
            f"| {s.jsd_mean:.4f} ± {s.jsd_std:.3f} "
            f"| {s.cosine_mean:.4f} ± {s.cosine_std:.3f} "
            f"| {s.pearson_r:.4f} | {s.spearman_r:.4f} "
            f"| {s.p_at_100:.3f} | {s.p_at_200:.3f} | {s.p_at_500:.3f} "
            f"| {s.modal_top1:.3f} |"
        )
    return header + "\n" + "\n".join(rows)


# =============================================================
# Main
# =============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=str, nargs="+", required=True)
    parser.add_argument("--head", type=str, default="linear",
                        help="Head architecture used during training")
    parser.add_argument("--head_hidden", type=int, default=256)
    parser.add_argument("--learnable_temperature", action="store_true")
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args()

    # ---- Build test loader ----
    loaders = build_dataloaders(
        cifar10_test_root="data/cifar10",
        soft_labels_path="data/cifar10h-probs.npy",
        batch_size=args.batch_size,
    )
    test_loader = loaders["test_loader"]

    # ---- Pick device ----
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"[eval] device: {device}")

    # ---- Try to load CIFAR-10 test images for qualitative figure ----
    test_images_uint8 = None
    try:
        import torchvision
        cifar = torchvision.datasets.CIFAR10(root="data/cifar10",
                                             train=False, download=True)
        test_images_uint8 = cifar.data
    except Exception as e:
        print(f"[eval] could not load CIFAR-10 images for qualitative figure: {e}")

    # ---- Run evaluation for each checkpoint ----
    runs_predictions: Dict[str, dict]      = {}
    summaries:        Dict[str, EvalSummary] = {}
    for run in args.runs:
        ckpt = CKPT_DIR / f"{run}_best.pt"
        if not ckpt.exists():
            print(f"[eval] SKIP {run}: checkpoint not found at {ckpt}")
            continue
        print(f"\n[eval] === {run} ===")
        pred = collect_predictions(
            ckpt, test_loader, device,
            head_kind=args.head,
            head_hidden=args.head_hidden,
            learnable_temperature=args.learnable_temperature,
        )
        runs_predictions[run] = pred
        summary = evaluate_run(pred, run)
        summaries[run] = summary

        # Print human-readable summary
        s = summary
        print(f"  Distribution matching:")
        print(f"    KL    = {s.kl_mean:.4f} ± {s.kl_std:.4f}")
        print(f"    JSD   = {s.jsd_mean:.4f} ± {s.jsd_std:.4f}")
        print(f"    cos   = {s.cosine_mean:.4f} ± {s.cosine_std:.4f}")
        print(f"  Entropy correlation:")
        print(f"    Pearson  r = {s.pearson_r:.4f}  (p = {s.pearson_p:.2e})")
        print(f"    Spearman ρ = {s.spearman_r:.4f}  (p = {s.spearman_p:.2e})")
        print(f"  Precision@K:")
        print(f"    K=100: {s.p_at_100:.3f}")
        print(f"    K=200: {s.p_at_200:.3f}")
        print(f"    K=500: {s.p_at_500:.3f}")
        print(f"  Modal top-1 agreement: {s.modal_top1:.3f}")

    if not summaries:
        print("[eval] No checkpoints evaluated. Exiting.")
        return

    # ---- Save raw results (merge with any previous results file) ----
    json_path = RES_DIR / "phase5_evaluation.json"
    existing = {}
    if json_path.exists():
        try:
            existing = json.loads(json_path.read_text())
        except Exception:
            existing = {}
    results_json = {**existing, **{run: s.to_dict() for run, s in summaries.items()}}
    json_path.write_text(json.dumps(results_json, indent=2))
    print(f"\n[eval] saved {json_path.name} (now contains {len(results_json)} runs)")

    # Re-render the markdown table from the merged JSON (so it stays consistent
    # with the JSON across multiple eval invocations).
    md_summaries: Dict[str, EvalSummary] = {}
    for run_name, d in results_json.items():
        # Reconstruct an EvalSummary from the dict so summary_to_markdown works
        md_summaries[run_name] = EvalSummary(**d)
    md = summary_to_markdown(md_summaries)
    md_path = RES_DIR / "phase5_summary_table.md"
    md_path.write_text(md + "\n")
    print(f"[eval] saved {md_path.name}")
    print()
    print("=== SUMMARY TABLE (all runs evaluated so far) ===")
    print(md)

    # ---- Visualisations ----
    figure_pred_vs_true_entropy(
        runs_predictions, summaries,
        FIG_DIR / "09_pred_vs_true_entropy_scatter.png",
    )
    figure_metric_bars(summaries, FIG_DIR / "10_loss_comparison_metrics_bars.png")

    # Qualitative figure: one per run (most informative)
    for run, pred in runs_predictions.items():
        figure_qualitative_examples(
            run, pred, test_images_uint8,
            FIG_DIR / f"11_qualitative_examples_{run}.png",
        )


if __name__ == "__main__":
    main()
