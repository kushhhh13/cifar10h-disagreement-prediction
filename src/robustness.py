"""
robustness.py
=============
Phase 7: robustness checks required by the brief (§6.3). We implement two
of the three options:

  Check B: Out-of-distribution corruptions
      Apply Gaussian noise, Gaussian blur, contrast reduction at five
      severity levels (0..4) to the test images, and measure how the
      model's predicted entropy and distribution-matching metrics change.

  Check C: Class-conditional performance
      Evaluate Pearson r, JSD, and modal top-1 PER CIFAR-10 class, to
      see whether disagreement-prediction quality varies by class.

The brief notes: "predicted entropy is expected to increase with corruption
severity, but if it does not, you must analyze and explain that behaviour
rather than simply forcing that conclusion."  We do exactly that -- we
report what we find and discuss why.

USAGE
-----
    # Check B (corruptions) on the reference run:
    python src/robustness.py corruptions --run ft_kl

    # Check C (class-conditional) on the reference run:
    python src/robustness.py class_conditional --run ft_kl

    # Or both at once:
    python src/robustness.py both --run ft_kl
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Dataset
from scipy import stats
import matplotlib.pyplot as plt

from data_pipeline import (
    CIFAR10_MEAN, CIFAR10_STD, CIFAR10_CLASSES, NUM_CLASSES,
    shannon_entropy, make_stratified_split, RANDOM_SEED,
)
from models import cifar_resnet18
from evaluate import (
    per_image_kl, per_image_jsd, per_image_cosine,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
FIG_DIR  = PROJECT_ROOT / "outputs" / "figures"
RES_DIR  = PROJECT_ROOT / "outputs" / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================
# Corruption functions
# =============================================================
# Severity levels are 0..4. Level 0 means no corruption (sanity check).
# Levels 1..4 are progressively worse. The exact magnitudes below are
# chosen to be perceptible but not destroying the image entirely; on
# 32x32 CIFAR images, even modest noise dramatically changes pixel values.

GAUSSIAN_NOISE_STD = [0.0, 0.05, 0.10, 0.15, 0.20]      # per-pixel stddev (image scale 0..1)
GAUSSIAN_BLUR_SIGMA = [0.0, 0.5, 1.0, 1.5, 2.0]         # blur kernel sigma in pixels
CONTRAST_FACTOR    = [1.0, 0.75, 0.50, 0.30, 0.15]      # multiply pixel deviations from grey


def corrupt_gaussian_noise(img_uint8: np.ndarray, severity: int) -> np.ndarray:
    """
    Add Gaussian noise to an image.
    Args:
        img_uint8: (H, W, 3) uint8 array
        severity: 0..4
    Returns:
        (H, W, 3) uint8 array
    """
    if severity == 0:
        return img_uint8.copy()
    sigma = GAUSSIAN_NOISE_STD[severity] * 255.0
    noise = np.random.default_rng(0 + severity).normal(0, sigma, img_uint8.shape)
    out = img_uint8.astype(np.float32) + noise
    return np.clip(out, 0, 255).astype(np.uint8)


def corrupt_gaussian_blur(img_uint8: np.ndarray, severity: int) -> np.ndarray:
    """
    Apply Gaussian blur. We use torchvision's gaussian_blur for consistency.
    """
    if severity == 0:
        return img_uint8.copy()
    sigma = GAUSSIAN_BLUR_SIGMA[severity]
    # torchvision wants (C, H, W) tensor with values in 0..1 (or 0..255 -- it's flexible)
    t = torch.from_numpy(img_uint8).permute(2, 0, 1).float()  # (3, 32, 32)
    # Kernel size must be odd; pick a size that covers ~3 sigma each side.
    k = max(3, int(2 * round(3 * sigma) + 1))
    if k % 2 == 0:
        k += 1
    blurred = TF.gaussian_blur(t, kernel_size=[k, k], sigma=[sigma, sigma])
    return blurred.permute(1, 2, 0).clamp(0, 255).byte().numpy()


def corrupt_contrast(img_uint8: np.ndarray, severity: int) -> np.ndarray:
    """
    Reduce contrast by pulling pixels toward the mean.
        new = mean + factor * (img - mean)
    factor = 1.0 (severity 0) keeps original; smaller factor reduces contrast.
    """
    if severity == 0:
        return img_uint8.copy()
    factor = CONTRAST_FACTOR[severity]
    img = img_uint8.astype(np.float32)
    mean = img.mean()
    out = mean + factor * (img - mean)
    return np.clip(out, 0, 255).astype(np.uint8)


CORRUPTION_FUNCS = {
    "gaussian_noise": corrupt_gaussian_noise,
    "gaussian_blur":  corrupt_gaussian_blur,
    "contrast":       corrupt_contrast,
}


# =============================================================
# A dataset that produces corrupted images on the fly
# =============================================================
class CorruptedCIFARTestDataset(Dataset):
    """
    Wraps the CIFAR-10 test set + CIFAR-10H soft labels, applying a chosen
    corruption type at a chosen severity.  Operates on the same test-split
    indices as evaluation, so we evaluate on exactly the same images.
    """
    def __init__(
        self,
        cifar10_root: str,
        soft_labels_path: str,
        test_indices: np.ndarray,
        corruption_type: str,
        severity: int,
    ):
        self.cifar = torchvision.datasets.CIFAR10(
            root=cifar10_root, train=False, download=True, transform=None,
        )
        self.images_uint8 = self.cifar.data  # (10000, 32, 32, 3) uint8
        self.soft_labels = np.load(soft_labels_path).astype(np.float32)
        self.indices = np.asarray(test_indices, dtype=np.int64)
        self.corruption_type = corruption_type
        self.severity = severity
        self.corrupt_fn = CORRUPTION_FUNCS[corruption_type]
        self.normalize = T.Normalize(CIFAR10_MEAN, CIFAR10_STD)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        original_idx = int(self.indices[i])
        img_uint8 = self.images_uint8[original_idx]
        # Apply corruption (returns uint8)
        img_corr = self.corrupt_fn(img_uint8, self.severity)
        # Convert to tensor + normalize, like the eval transform
        t = torch.from_numpy(img_corr).permute(2, 0, 1).float() / 255.0
        t = self.normalize(t)
        soft = torch.from_numpy(self.soft_labels[original_idx])
        return t, soft, original_idx


# =============================================================
# Common: load checkpoint + collect predictions
# =============================================================
def build_model_for_run(run_name: str, head: str = "linear",
                        head_hidden: int = 256,
                        learnable_temperature: bool = False) -> torch.nn.Module:
    model = cifar_resnet18(head=head, head_hidden=head_hidden,
                           learnable_temperature=learnable_temperature)
    ckpt_path = CKPT_DIR / f"{run_name}_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state"] if "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    return model


def select_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def predict_over_loader(model, loader, device):
    p_chunks, q_chunks, idx_chunks = [], [], []
    for x, p, idx in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x, return_logits=True)
        q = F.softmax(logits, dim=-1)
        p_chunks.append(p.cpu().numpy())
        q_chunks.append(q.cpu().numpy())
        idx_chunks.append(np.asarray(idx))
    return (
        np.concatenate(p_chunks, axis=0),
        np.concatenate(q_chunks, axis=0),
        np.concatenate(idx_chunks, axis=0),
    )


# =============================================================
# Check B: corruption response
# =============================================================
def check_corruptions(
    run_name: str,
    head: str = "linear",
    head_hidden: int = 256,
    learnable_temperature: bool = False,
    batch_size: int = 128,
) -> dict:
    """
    For each corruption type x severity, recompute predictions on the test
    split and record:
      - mean predicted entropy
      - mean true entropy (constant -- same images, same human labels)
      - mean KL, JSD, cosine
      - modal top-1 agreement
    """
    print(f"[robustness] === Check B: corruptions — run={run_name} ===")

    # Load test indices the same way evaluation did, so identical images
    soft = np.load(PROJECT_ROOT / "data" / "cifar10h-probs.npy")
    _, _, test_idx = make_stratified_split(soft, seed=RANDOM_SEED)

    device = select_device()
    print(f"[robustness] device: {device}")
    model = build_model_for_run(run_name, head=head, head_hidden=head_hidden,
                                learnable_temperature=learnable_temperature)
    model = model.to(device).eval()

    results = {}
    for corruption_type in ("gaussian_noise", "gaussian_blur", "contrast"):
        results[corruption_type] = []
        for severity in range(5):
            ds = CorruptedCIFARTestDataset(
                cifar10_root=str(PROJECT_ROOT / "data" / "cifar10"),
                soft_labels_path=str(PROJECT_ROOT / "data" / "cifar10h-probs.npy"),
                test_indices=test_idx,
                corruption_type=corruption_type,
                severity=severity,
            )
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
            p, q, _ = predict_over_loader(model, loader, device)

            H_true = shannon_entropy(p)
            H_pred = shannon_entropy(q)
            kl   = per_image_kl(p, q).mean()
            jsd  = per_image_jsd(p, q).mean()
            cos  = per_image_cosine(p, q).mean()
            top1 = float((p.argmax(-1) == q.argmax(-1)).mean())

            results[corruption_type].append({
                "severity": severity,
                "mean_pred_entropy_bits": float(H_pred.mean()),
                "mean_true_entropy_bits": float(H_true.mean()),
                "kl_mean":   float(kl),
                "jsd_mean":  float(jsd),
                "cos_mean":  float(cos),
                "modal_top1": top1,
            })
            print(f"  {corruption_type:16s} sev={severity}  "
                  f"pred-H={H_pred.mean():.3f}  KL={kl:.3f}  JSD={jsd:.3f}  "
                  f"top1={top1:.3f}")

    return results


def figure_corruption_response(results: dict, run_name: str, save_path: Path):
    """
    Three columns (corruptions) × two rows:
      Row 1: predicted vs true entropy (in bits) on a left y-axis,
             modal top-1 accuracy on a right y-axis.
      Row 2: KL(p, q) (in nats) — separate panel because it lives on a
             different scale and unit.
    The brief requires "corruption response plot".
    """
    LN2 = np.log(2.0)  # we report entropy in bits but KL is in nats; we keep them separate
    corr_types = ["gaussian_noise", "gaussian_blur", "contrast"]
    pretty = {"gaussian_noise": "Gaussian noise",
              "gaussian_blur":  "Gaussian blur",
              "contrast":       "Contrast reduction"}

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)

    for col, corr in enumerate(corr_types):
        rows = results[corr]
        sev = [r["severity"]                 for r in rows]
        ph  = [r["mean_pred_entropy_bits"]   for r in rows]
        th_const = rows[0]["mean_true_entropy_bits"]  # constant across severity
        kl  = [r["kl_mean"]                  for r in rows]
        top1 = [r["modal_top1"]              for r in rows]

        # ----- Row 1: entropy + modal top-1 -----
        ax1  = axes[0, col]
        ax1b = ax1.twinx()
        l_pred, = ax1.plot(sev, ph, "o-", color="#3b6fb5",
                            linewidth=2.2, markersize=8, label="Predicted entropy H(q)")
        # Plot true entropy as a proper line so its legend handle is a line, not a marker.
        l_true, = ax1.plot(sev, [th_const] * len(sev), "--", color="black",
                            linewidth=1.2, label=f"True entropy H(p) = {th_const:.3f} (constant)")
        l_top1, = ax1b.plot(sev, top1, "^:", color="#2e7d32",
                             linewidth=1.6, markersize=8, label="Modal top-1 accuracy")

        ax1.set_title(pretty[corr], fontweight="bold", fontsize=11)
        ax1.set_ylabel("Entropy [bits]")
        ax1b.set_ylabel("Modal top-1 accuracy", color="#2e7d32")
        ax1b.tick_params(axis="y", colors="#2e7d32")
        ax1b.set_ylim(0, 1)
        ax1.set_ylim(0, max(2.4, max(ph) * 1.15))
        ax1.spines["top"].set_visible(False)
        ax1b.spines["top"].set_visible(False)
        ax1.legend(handles=[l_pred, l_true, l_top1],
                   loc="upper left", fontsize=8.5, frameon=False)

        # ----- Row 2: KL -----
        ax2 = axes[1, col]
        ax2.plot(sev, kl, "s-", color="#d8552c",
                 linewidth=2.0, markersize=8, label="KL(p || q)")
        ax2.set_xlabel("Corruption severity (0 = clean → 4 = worst)")
        ax2.set_ylabel("KL(p || q)  [nats]")
        ax2.set_xticks(sev)
        ax2.set_ylim(0, max(kl) * 1.10 if max(kl) > 0 else 1.0)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        # Annotate each point with its value so the reader can see exact numbers
        for s, v in zip(sev, kl):
            ax2.annotate(f"{v:.2f}", (s, v),
                         textcoords="offset points", xytext=(0, 7),
                         ha="center", fontsize=8, color="#d8552c")
        ax2.legend(loc="upper left", fontsize=8.5, frameon=False)

    fig.suptitle(f"Corruption robustness — {run_name}\n"
                 "Top row: how predicted entropy and modal accuracy change with corruption.\n"
                 "Bottom row: KL divergence between predicted and true distributions.",
                 fontweight="bold", fontsize=11.5, y=1.00)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {save_path.name}")


# =============================================================
# Check C: class-conditional performance
# =============================================================
def check_class_conditional(
    run_name: str,
    head: str = "linear",
    head_hidden: int = 256,
    learnable_temperature: bool = False,
    batch_size: int = 128,
) -> dict:
    """
    Compute Pearson r, JSD, modal top-1 PER class on the test split,
    grouping images by their MODAL TARGET class.
    """
    print(f"[robustness] === Check C: class-conditional — run={run_name} ===")

    soft = np.load(PROJECT_ROOT / "data" / "cifar10h-probs.npy")
    _, _, test_idx = make_stratified_split(soft, seed=RANDOM_SEED)

    device = select_device()
    model = build_model_for_run(run_name, head=head, head_hidden=head_hidden,
                                learnable_temperature=learnable_temperature)
    model = model.to(device).eval()

    # Use the standard (clean) test loader
    ds = CorruptedCIFARTestDataset(
        cifar10_root=str(PROJECT_ROOT / "data" / "cifar10"),
        soft_labels_path=str(PROJECT_ROOT / "data" / "cifar10h-probs.npy"),
        test_indices=test_idx,
        corruption_type="gaussian_noise",  # any corruption type works
        severity=0,                         # severity 0 = clean
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    p, q, _ = predict_over_loader(model, loader, device)

    H_true = shannon_entropy(p)
    H_pred = shannon_entropy(q)
    modal_p = p.argmax(-1)
    modal_q = q.argmax(-1)

    per_class = {}
    for c in range(NUM_CLASSES):
        mask = modal_p == c
        n = int(mask.sum())
        if n < 5:
            per_class[c] = {"n": n, "skipped": True}
            continue
        # Class-conditional metrics
        kl_c   = per_image_kl(p[mask], q[mask]).mean()
        jsd_c  = per_image_jsd(p[mask], q[mask]).mean()
        cos_c  = per_image_cosine(p[mask], q[mask]).mean()
        top1_c = float((modal_p[mask] == modal_q[mask]).mean())
        # Pearson r needs >= 2 distinct values
        if H_true[mask].std() > 1e-6 and H_pred[mask].std() > 1e-6:
            r = stats.pearsonr(H_true[mask], H_pred[mask]).statistic
        else:
            r = float("nan")
        per_class[c] = {
            "n": n,
            "class_name": CIFAR10_CLASSES[c],
            "mean_true_H_bits":  float(H_true[mask].mean()),
            "mean_pred_H_bits":  float(H_pred[mask].mean()),
            "kl_mean":   float(kl_c),
            "jsd_mean":  float(jsd_c),
            "cos_mean":  float(cos_c),
            "pearson_r": float(r),
            "modal_top1": top1_c,
        }
        print(f"  class {c} ({CIFAR10_CLASSES[c]:10s}): n={n:3d}  "
              f"true-H={H_true[mask].mean():.3f}  pred-H={H_pred[mask].mean():.3f}  "
              f"r={r:.3f}  JSD={jsd_c:.3f}  top1={top1_c:.3f}")

    return per_class


def figure_class_conditional(per_class: dict, run_name: str, save_path: Path):
    """
    Per-class bar chart of Pearson r and modal top-1.
    The brief requires "per-class performance bar chart, if you perform the
    class-wise check".
    """
    classes = sorted([c for c in per_class if "class_name" in per_class[c]],
                     key=lambda c: per_class[c]["mean_true_H_bits"])
    names = [per_class[c]["class_name"] for c in classes]
    rs    = [per_class[c]["pearson_r"]  for c in classes]
    jsds  = [per_class[c]["jsd_mean"]   for c in classes]
    top1  = [per_class[c]["modal_top1"] for c in classes]
    th    = [per_class[c]["mean_true_H_bits"] for c in classes]
    ph    = [per_class[c]["mean_pred_H_bits"] for c in classes]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    # Panel 1: Pearson r per class
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(classes)))
    bars = axes[0].bar(range(len(classes)), rs, color=colors, edgecolor="black", linewidth=0.5)
    axes[0].set_xticks(range(len(classes)))
    axes[0].set_xticklabels(names, rotation=30, ha="right")
    axes[0].set_ylabel("Pearson r (predicted vs true entropy)")
    axes[0].set_title("A. Pearson r per modal class\n(sorted ascending by true entropy)",
                       fontweight="bold", fontsize=10.5)
    axes[0].set_ylim(0, max(0.8, max([r for r in rs if not np.isnan(r)] + [0]) * 1.15))
    for b, v in zip(bars, rs):
        if not np.isnan(v):
            axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 0.01,
                          f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    # Panel 2: JSD per class (lower is better)
    bars = axes[1].bar(range(len(classes)), jsds, color=colors, edgecolor="black", linewidth=0.5)
    axes[1].set_xticks(range(len(classes)))
    axes[1].set_xticklabels(names, rotation=30, ha="right")
    axes[1].set_ylabel("Mean JSD(p, q) [nats] ↓")
    axes[1].set_title("B. JSD per modal class", fontweight="bold", fontsize=10.5)
    for b, v in zip(bars, jsds):
        axes[1].text(b.get_x() + b.get_width()/2, b.get_height() + 0.001,
                      f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    # Panel 3: True vs predicted mean entropy
    x = np.arange(len(classes))
    w = 0.35
    axes[2].bar(x - w/2, th, w, color="#666666", edgecolor="black", linewidth=0.5,
                label="True H(p)")
    axes[2].bar(x + w/2, ph, w, color="#3b6fb5", edgecolor="black", linewidth=0.5,
                label="Predicted H(q)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=30, ha="right")
    axes[2].set_ylabel("Mean entropy [bits]")
    axes[2].set_title("C. True vs predicted mean entropy by class",
                       fontweight="bold", fontsize=10.5)
    axes[2].legend(frameon=False, fontsize=9)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(f"Class-conditional performance — {run_name}",
                 fontweight="bold", fontsize=12, y=1.04)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {save_path.name}")


# =============================================================
# Main
# =============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["corruptions", "class_conditional", "both"])
    parser.add_argument("--run", type=str, default="ft_kl",
                        help="run name (matching {run}_best.pt)")
    parser.add_argument("--head", type=str, default="linear", choices=["linear", "mlp"])
    parser.add_argument("--head_hidden", type=int, default=256)
    parser.add_argument("--learnable_temperature", action="store_true")
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args()

    summary = {"run_name": args.run}

    if args.mode in ("corruptions", "both"):
        results = check_corruptions(
            args.run, head=args.head, head_hidden=args.head_hidden,
            learnable_temperature=args.learnable_temperature, batch_size=args.batch_size,
        )
        summary["corruptions"] = results
        figure_corruption_response(
            results, args.run,
            FIG_DIR / f"13_corruption_response_{args.run}.png",
        )

    if args.mode in ("class_conditional", "both"):
        per_class = check_class_conditional(
            args.run, head=args.head, head_hidden=args.head_hidden,
            learnable_temperature=args.learnable_temperature, batch_size=args.batch_size,
        )
        summary["class_conditional"] = per_class
        figure_class_conditional(
            per_class, args.run,
            FIG_DIR / f"14_class_conditional_{args.run}.png",
        )

    out_path = RES_DIR / f"phase7_robustness_{args.run}.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[robustness] saved {out_path.name}")


if __name__ == "__main__":
    main()
