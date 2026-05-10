"""
models.py
=========
CNN architectures for predicting CIFAR-10H soft labels.

VIVA-CRITICAL DESIGN POINT
--------------------------
Vanilla `torchvision.models.resnet18` is designed for ImageNet (224x224).
Its first two ops are:
    1. a 7x7 conv with stride 2  (224 -> 112)
    2. a 3x3 max-pool with stride 2  (112 -> 56)

On a 32x32 CIFAR image, these two ops would reduce spatial size to 8x8 before
any residual block has run. The remaining 4 stages would each downsample again,
leaving the network virtually no spatial information to work with.

The CIFAR-adapted ResNet-18 (used here) replaces those two ops with:
    - a single 3x3 conv with stride 1 (32 -> 32)
    - NO max-pool

This keeps spatial size at 32x32 going into the residual blocks, then
downsamples gradually: 32 -> 32 -> 16 -> 8 -> 4 across the four stages.

This is the standard CIFAR ResNet treatment used throughout the literature,
including Peterson et al. (2019), the paper this project builds on.
"""

from __future__ import annotations
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. Building block: BasicBlock (residual block of ResNet-18)
# ============================================================
class BasicBlock(nn.Module):
    """
    Two 3x3 convs + a skip connection.

    The skip is just identity when shapes match. When the stage starts
    (stride>1 or channels grow), we project the input with a 1x1 conv so that
    the addition shapes line up.
    """
    expansion = 1   # ResNet-18/34 use BasicBlock with expansion 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes,
                               kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes,
                               kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(planes)

        # Shortcut path.
        out_planes = planes * self.expansion
        if stride != 1 or in_planes != out_planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, out_planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_planes),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


# ============================================================
# 2. CIFAR-adapted ResNet
# ============================================================
class CIFARResNet(nn.Module):
    """
    ResNet adapted for 32x32 inputs, with a configurable prediction head.

    Backbone (32x32 -> 4x4 spatial -> 512-d feature vector):
        stem  : 3x3 conv stride 1 + BN + ReLU   (32x32, 64ch)
        stage1: 2 BasicBlocks                   (32x32, 64ch)
        stage2: 2 BasicBlocks (first stride 2)  (16x16, 128ch)
        stage3: 2 BasicBlocks (first stride 2)  ( 8x8, 256ch)
        stage4: 2 BasicBlocks (first stride 2)  ( 4x4, 512ch)
        GAP   : adaptive avg pool to 1x1        (1x1, 512ch)

    Head options:
        "linear" : Linear(512 -> 10)
        "mlp"    : Linear(512 -> hidden) + ReLU + Dropout + Linear(hidden -> 10)

    Optional temperature scaling on logits before softmax.

    The model's `forward` returns probabilities (post-softmax) by default.
    Pass `return_logits=True` to get raw logits instead -- this is required
    by some loss functions for numerical stability (e.g. KL via log_softmax).
    """

    def __init__(
        self,
        num_blocks=(2, 2, 2, 2),
        num_classes: int = 10,
        head: Literal["linear", "mlp"] = "linear",
        head_hidden: int = 256,
        head_dropout: float = 0.3,
        init_temperature: float = 1.0,
        learnable_temperature: bool = False,
    ):
        super().__init__()
        assert init_temperature > 0, "Temperature must be positive."
        self.in_planes = 64

        # CIFAR stem: 3x3 stride 1, no max-pool.
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # Residual stages.
        self.layer1 = self._make_layer( 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(512, num_blocks[3], stride=2)

        # Global average pooling to a 512-d vector.
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.feat_dim = 512 * BasicBlock.expansion

        # Prediction head.
        self.head_kind = head
        if head == "linear":
            self.head = nn.Linear(self.feat_dim, num_classes)
        elif head == "mlp":
            self.head = nn.Sequential(
                nn.Linear(self.feat_dim, head_hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(head_dropout),
                nn.Linear(head_hidden, num_classes),
            )
        else:
            raise ValueError(f"unknown head: {head!r}")

        # Temperature parameter, stored as log(T) so T=exp(log_T) > 0 always.
        log_T_init = torch.log(torch.tensor(float(init_temperature)))
        if learnable_temperature:
            self.log_temperature = nn.Parameter(log_T_init)
        else:
            # buffer = part of the model state but not trainable
            self.register_buffer("log_temperature", log_T_init)

        self._init_weights()

    # ----- helpers ---------------------------------------------------------
    def _make_layer(self, planes: int, num_blocks: int, stride: int):
        # First block of the stage may downsample; later blocks keep stride 1.
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, stride=s))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def _init_weights(self):
        # He (Kaiming) init for convs, standard for ReLU networks.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    # ----- forward path ----------------------------------------------------
    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the 512-d feature vector (post-GAP)."""
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.gap(x).flatten(1)
        return x

    @property
    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temperature)

    def forward(self, x: torch.Tensor, return_logits: bool = False):
        """
        Args:
            x: (B, 3, 32, 32) image tensor.
            return_logits: if True, return raw (temperature-scaled) logits.
                           Use this when computing KL via log_softmax for numerical stability.

        Returns:
            (B, num_classes) probabilities (default) or logits.
        """
        feats = self.features(x)
        logits = self.head(feats)
        logits = logits / self.temperature
        if return_logits:
            return logits
        return F.softmax(logits, dim=-1)


# ============================================================
# 3. Convenience constructors
# ============================================================
def cifar_resnet18(**kwargs) -> CIFARResNet:
    """ResNet-18: blocks (2,2,2,2). ~11.2M parameters."""
    return CIFARResNet(num_blocks=(2, 2, 2, 2), **kwargs)


def cifar_resnet34(**kwargs) -> CIFARResNet:
    """ResNet-34: blocks (3,4,6,3). Larger backbone if needed."""
    return CIFARResNet(num_blocks=(3, 4, 6, 3), **kwargs)


# ============================================================
# 4. Parameter count utilities
# ============================================================
def count_params(model: nn.Module) -> dict:
    """Return total/trainable parameter counts for a model."""
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def parameter_summary_table() -> str:
    """
    Build the parameter-count summary table required by the brief
    (section 5.2: 'one parameter-count summary table for the main model
    variants you compare').

    Returns a markdown-formatted string that can be saved or printed.
    """
    variants = [
        ("ResNet-18 + linear head, fixed T=1.0",
         dict(head="linear", learnable_temperature=False)),
        ("ResNet-18 + linear head, learnable T",
         dict(head="linear", learnable_temperature=True)),
        ("ResNet-18 + MLP head (256), fixed T=1.0",
         dict(head="mlp", head_hidden=256, learnable_temperature=False)),
        ("ResNet-18 + MLP head (512), fixed T=1.0",
         dict(head="mlp", head_hidden=512, learnable_temperature=False)),
        ("ResNet-34 + linear head, fixed T=1.0",
         dict(head="linear", learnable_temperature=False)),
    ]

    rows = []
    for name, kwargs in variants:
        if name.startswith("ResNet-34"):
            m = cifar_resnet34(**kwargs)
        else:
            m = cifar_resnet18(**kwargs)
        c = count_params(m)
        rows.append((name, c["total"], c["trainable"]))

    out = ["| Variant | Total params | Trainable params |",
           "|---|---:|---:|"]
    for name, total, trainable in rows:
        out.append(f"| {name} | {total:,} | {trainable:,} |")
    return "\n".join(out)


# ============================================================
# 5. Smoke test
# ============================================================
if __name__ == "__main__":
    # Quick functional test on CPU.
    print("Building cifar_resnet18 (linear head)...")
    m = cifar_resnet18()
    x = torch.randn(4, 3, 32, 32)
    p = m(x)
    print(f"  input  shape: {tuple(x.shape)}")
    print(f"  output shape: {tuple(p.shape)} (probabilities)")
    print(f"  row sums: {p.sum(-1).detach().tolist()}  (should each be ~1.0)")
    print(f"  param count: {count_params(m)['total']:,}")

    print("\nBuilding cifar_resnet18 (mlp head, learnable temperature)...")
    m2 = cifar_resnet18(head="mlp", learnable_temperature=True)
    p2 = m2(x)
    print(f"  output shape: {tuple(p2.shape)}, T = {m2.temperature.item():.3f}")
    print(f"  param count: {count_params(m2)['total']:,}")

    print("\n--- Parameter-count summary table ---")
    print(parameter_summary_table())
