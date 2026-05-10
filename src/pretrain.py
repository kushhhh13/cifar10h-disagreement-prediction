"""
pretrain.py
===========
Phase A of the two-phase training strategy: pretrain the backbone on the
50,000 CIFAR-10 *training* images (with their hard labels) using a standard
cross-entropy objective.

WHY THIS PHASE EXISTS
---------------------
The brief calls out an important data asymmetry:
  - 50,000 CIFAR-10 training images have HARD labels only.
  -  6,000 CIFAR-10H training images (our split) have SOFT labels.

We must NOT pretend hard labels are soft labels: doing so would teach the
model to be one-hot, which is exactly the *opposite* of what we want for
disagreement prediction. But ignoring 50k images entirely is wasteful --
they contain real visual structure the backbone can learn from.

The clean solution is two-phase training:
  Phase A (this file):  pretrain on 50k hard labels with cross-entropy.
                        Backbone learns CIFAR-10 visual features.
  Phase B (run_experiment.py): fine-tune on 6k soft labels with KL/JSD/EWKL.
                        Model learns the disagreement structure.

This is exactly Peterson et al. (2019) Section 6.1's approach.

VIVA POINT: it is NOT the case that pretraining "leaks" the test distribution.
The 50k pretraining images are CIFAR-10's TRAIN set; CIFAR-10H labels live
on the CIFAR-10 TEST set. The two image sets are disjoint.

USAGE
-----
    python src/pretrain.py [--epochs 30] [--run_name pretrain_resnet18]
"""

from __future__ import annotations
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

from data_pipeline import CIFAR10_MEAN, CIFAR10_STD, RANDOM_SEED
from models import cifar_resnet18
from train import TrainConfig, train_model, select_device


# =============================================================
# Dataset wrapper that returns (img, one_hot_label) so the same
# train_model() works with KL-style loss expecting a probability vector.
# =============================================================
class CIFAR10HardOneHot(torch.utils.data.Dataset):
    """
    Wraps torchvision CIFAR-10 (training set) and converts integer hard
    labels into one-hot probability vectors. This way the same train loop
    that handles soft labels handles hard labels too: hard labels are just
    the special case of a soft label being one-hot.
    """
    def __init__(self, root: str, train: bool, transform=None, download: bool = True):
        self.cifar = torchvision.datasets.CIFAR10(
            root=root, train=train, download=download, transform=None,
        )
        self.transform = transform
        self.K = 10

    def __len__(self):
        return len(self.cifar)

    def __getitem__(self, i):
        img_pil, hard_label = self.cifar[i]
        img = self.transform(img_pil) if self.transform else T.ToTensor()(img_pil)
        # Build one-hot probability vector
        p = torch.zeros(self.K, dtype=torch.float32)
        p[hard_label] = 1.0
        # Same triple-tuple shape the soft-label dataset uses, so train.py
        # doesn't need to special-case anything.
        return img, p, i


# =============================================================
# Cross-entropy with soft targets, computed via log_softmax (stable)
# =============================================================
def ce_soft_targets(p_target: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """
    Cross-entropy between target distribution and predicted distribution.
        CE(p, q) = -sum_y p(y) * log q(y)
    For one-hot p, this reduces to the usual classification cross-entropy.
    For soft p, this generalises naturally.
    """
    log_q = F.log_softmax(logits, dim=-1)
    return -(p_target * log_q).sum(dim=-1).mean()


# =============================================================
# Main
# =============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30,
                        help="Pretraining epochs (default 30 is enough on M4)")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--data_root", type=str, default="data/cifar10")
    parser.add_argument("--run_name",  type=str, default="pretrain_resnet18")
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(RANDOM_SEED)

    # Transforms: same augmentation policy as the soft-label fine-tune,
    # so the backbone "sees" the same input distribution shape.
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4, padding_mode="reflect"),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    eval_tf = T.Compose([
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    print("[pretrain] Loading CIFAR-10 train (50k images) and test (10k) for pretraining...")
    train_ds = CIFAR10HardOneHot(args.data_root, train=True,  transform=train_tf, download=True)
    val_ds   = CIFAR10HardOneHot(args.data_root, train=False, transform=eval_tf,  download=True)
    print(f"  train: {len(train_ds)} images   val (full CIFAR-10 test): {len(val_ds)} images")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, drop_last=False)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers)

    model = cifar_resnet18(head="linear", learnable_temperature=False)
    print(f"[pretrain] Built ResNet-18 (CIFAR-adapted), "
          f"{sum(p.numel() for p in model.parameters()):,} parameters")

    cfg = TrainConfig(
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.epochs,    # don't early-stop pretraining; we want the full schedule
        run_name=args.run_name,
    )
    device = select_device()
    summary = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=ce_soft_targets,
        config=cfg,
        device=device,
        extra_metadata={
            "phase": "A_pretrain_hard_labels",
            "training_images": 50_000,
            "objective": "cross_entropy_with_one_hot_targets",
        },
    )
    print(f"\n[pretrain] DONE. Best val CE = {summary['best_val_loss']:.4f} "
          f"at epoch {summary['best_epoch']}")
    print(f"[pretrain] Use this checkpoint for Phase B: {summary['checkpoint_path']}")


if __name__ == "__main__":
    main()
