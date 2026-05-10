"""
data_pipeline.py
================
Loads CIFAR-10H soft labels and CIFAR-10 test images, builds reproducible
train/val/test splits over the 10,000 CIFAR-10H images, and computes
entropy statistics needed for analysis and visualisation.

Why this module exists separately:
- All later code (training, evaluation, ablations) must use *the same* splits.
  Centralising split logic in one file means we never accidentally leak data.
- Every experiment you run must be reproducible. Fixed random seed, here, once.

Key concepts you should be able to defend in the viva:
- Stratified split: each class appears proportionally in train/val/test.
- Soft labels: a 10-dim probability distribution over CIFAR-10 classes.
- Shannon entropy of a distribution: measures how spread-out (uncertain) it is.
"""

from __future__ import annotations
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as T


# ---- constants ----------------------------------------------------------
RANDOM_SEED = 42  # documented and never changed.
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
NUM_CLASSES = 10
LOG2_10 = np.log2(NUM_CLASSES)  # ~3.3219, the max possible entropy for 10 classes


# ---- entropy ------------------------------------------------------------
def shannon_entropy(p: np.ndarray, base: float = 2.0, eps: float = 1e-12) -> np.ndarray:
    """
    Compute Shannon entropy H(p) = -sum_y p(y) log p(y) along the last axis.

    Args:
        p: array of shape (..., K), each row a probability distribution.
        base: log base. Use 2.0 to get entropy in *bits* (range 0..log2(K)).
        eps: small constant to avoid log(0). 0 * log(0) is mathematically 0
             but numerically a NaN, so we add eps inside the log.

    Returns:
        array of shape (...), the entropy of each row.

    Viva note: entropy = "how disordered/spread-out is this distribution?"
    Low entropy -> sharp distribution (annotators agreed).
    High entropy -> flat distribution (annotators disagreed).
    """
    p = np.asarray(p, dtype=np.float64)
    # log of (p + eps) keeps numerical stability without changing values much
    return -np.sum(p * np.log(p + eps) / np.log(base), axis=-1)


# ---- data splits --------------------------------------------------------
def make_stratified_split(
    soft_labels: np.ndarray,
    seed: int = RANDOM_SEED,
    n_train: int = 6000,
    n_val: int = 2000,
    n_test: int = 2000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a stratified train/val/test split over indices 0..N-1 of CIFAR-10H.

    "Stratified" means: each class appears in train/val/test in proportion to
    its frequency in the full set. We use the *argmax* of the soft label
    (i.e. the most-voted class) as the stratification key, since we don't
    have a separate ground-truth label here -- the soft label IS our label.

    Why not just np.random.shuffle the 10000 indices and slice 6k/2k/2k?
    Because if (by chance) the test slice ends up with very few cats and
    many trucks, your per-class evaluation will be biased and noisy.
    Stratifying eliminates that source of variance.

    Returns:
        (train_idx, val_idx, test_idx) -- three int arrays, disjoint, summing
        to len(soft_labels).
    """
    assert n_train + n_val + n_test == len(soft_labels), (
        f"Split sizes {n_train}+{n_val}+{n_test} must equal "
        f"the dataset size {len(soft_labels)}."
    )
    rng = np.random.default_rng(seed)
    # Use modal class (argmax of soft label) as the stratification key.
    modal_class = soft_labels.argmax(axis=1)

    train_chunks, val_chunks, test_chunks = [], [], []
    for c in range(NUM_CLASSES):
        idx_c = np.where(modal_class == c)[0]
        rng.shuffle(idx_c)
        # Proportional sizes for this class:
        nc = len(idx_c)
        n_tr = int(round(nc * n_train / len(soft_labels)))
        n_va = int(round(nc * n_val   / len(soft_labels)))
        # Test gets whatever is left -- avoids floor/ceiling drift.
        n_te = nc - n_tr - n_va
        train_chunks.append(idx_c[:n_tr])
        val_chunks.append(idx_c[n_tr:n_tr + n_va])
        test_chunks.append(idx_c[n_tr + n_va:n_tr + n_va + n_te])

    train_idx = np.concatenate(train_chunks)
    val_idx   = np.concatenate(val_chunks)
    test_idx  = np.concatenate(test_chunks)

    # Final shuffle within each split so order is not class-blocky.
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    # Sanity: disjoint and complete coverage.
    all_idx = np.concatenate([train_idx, val_idx, test_idx])
    assert len(all_idx) == len(soft_labels)
    assert len(np.unique(all_idx)) == len(soft_labels)
    return train_idx, val_idx, test_idx


# ---- dataset class ------------------------------------------------------
class CIFAR10HDataset(Dataset):
    """
    PyTorch Dataset that pairs CIFAR-10 *test set* images with their
    CIFAR-10H soft labels.

    IMPORTANT: CIFAR-10H provides soft labels for the CIFAR-10 *test* set
    (10,000 images), NOT the training set. The 50,000 CIFAR-10 training
    images have only hard labels and are used separately for pretraining.
    """

    def __init__(
        self,
        cifar10_test_root: str,
        soft_labels_path: str,
        indices: np.ndarray,
        transform=None,
        download: bool = True,
    ):
        # Load CIFAR-10 test set (the official one, with hard labels we'll ignore here).
        self.cifar = torchvision.datasets.CIFAR10(
            root=cifar10_test_root,
            train=False,
            download=download,
            transform=None,  # we apply transform ourselves so we can return both
        )
        self.soft_labels = np.load(soft_labels_path).astype(np.float32)
        assert len(self.cifar) == len(self.soft_labels) == 10000, (
            "CIFAR-10 test set and CIFAR-10H must both have 10,000 entries."
        )
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        # Map our split-index back to the original CIFAR-10 index 0..9999.
        original_idx = int(self.indices[i])
        img_pil, _hard_label = self.cifar[original_idx]  # we ignore the hard label
        if self.transform is not None:
            img = self.transform(img_pil)
        else:
            img = T.ToTensor()(img_pil)
        soft = torch.from_numpy(self.soft_labels[original_idx])
        return img, soft, original_idx  # return original_idx for analysis later


# ---- standard transforms ------------------------------------------------
# CIFAR-10 channel statistics (computed on the training set, common values).
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)

def get_transforms(train: bool):
    """
    Augmentation policy:
    - Train: random crop with 4-pixel reflect padding + horizontal flip,
      then normalise. These are the *only* class-preserving augmentations
      (the brief explicitly forbids semantics-changing augmentation).
    - Val/Test: just normalise.
    """
    if train:
        return T.Compose([
            T.RandomCrop(32, padding=4, padding_mode="reflect"),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])
    return T.Compose([
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


# ---- top-level loader convenience function -------------------------------
def build_dataloaders(
    cifar10_test_root: str = "./data/cifar10",
    soft_labels_path: str = "./data/cifar10h-probs.npy",
    batch_size: int = 128,
    num_workers: int = 0,   # default 0 for macOS+MPS reliability (no fork issues)
    seed: int = RANDOM_SEED,
):
    """
    One-call helper that returns (train_loader, val_loader, test_loader)
    plus the underlying split indices so analysis code can recover them.
    """
    soft = np.load(soft_labels_path)
    train_idx, val_idx, test_idx = make_stratified_split(soft, seed=seed)

    train_ds = CIFAR10HDataset(cifar10_test_root, soft_labels_path,
                               train_idx, transform=get_transforms(train=True))
    val_ds   = CIFAR10HDataset(cifar10_test_root, soft_labels_path,
                               val_idx,   transform=get_transforms(train=False))
    test_ds  = CIFAR10HDataset(cifar10_test_root, soft_labels_path,
                               test_idx,  transform=get_transforms(train=False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=False,
                              persistent_workers=(num_workers > 0))
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers,
                              persistent_workers=(num_workers > 0))
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers,
                              persistent_workers=(num_workers > 0))

    return {
        "train_loader": train_loader,
        "val_loader":   val_loader,
        "test_loader":  test_loader,
        "train_idx":    train_idx,
        "val_idx":      val_idx,
        "test_idx":     test_idx,
    }


if __name__ == "__main__":
    # Quick sanity check when run directly.
    import sys
    soft = np.load(Path(__file__).parent.parent / "data" / "cifar10h-probs.npy")
    print(f"Loaded soft labels: shape={soft.shape}, sums-to-1 check: "
          f"min row sum={soft.sum(axis=1).min():.6f}, "
          f"max row sum={soft.sum(axis=1).max():.6f}")
    H = shannon_entropy(soft)
    print(f"Entropy: min={H.min():.4f}, max={H.max():.4f}, "
          f"mean={H.mean():.4f}, theoretical max={LOG2_10:.4f}")
    tr, va, te = make_stratified_split(soft)
    print(f"Split sizes: train={len(tr)}, val={len(va)}, test={len(te)}")
    # Per-class counts to verify stratification:
    modal = soft.argmax(axis=1)
    for c in range(NUM_CLASSES):
        n_tr = (modal[tr] == c).sum()
        n_va = (modal[va] == c).sum()
        n_te = (modal[te] == c).sum()
        print(f"  class {c} ({CIFAR10_CLASSES[c]:10s}): "
              f"train={n_tr}, val={n_va}, test={n_te}")
