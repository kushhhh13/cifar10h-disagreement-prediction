"""
losses.py
=========
Loss functions for predicting soft-label distributions.

The brief (section 5.3) requires:
  1. KL divergence (mandatory baseline)
  2. One additional standard loss (we use Jensen-Shannon divergence)
  3. One task-specific custom loss (we design entropy-weighted KL)

All losses operate on:
  - target probabilities `p`: (B, K) tensor that sums to 1 along the last dim
  - either probabilities `q` or logits `z`: (B, K) tensor

VIVA-CRITICAL NUMERICAL PRACTICE
--------------------------------
Never compute log(q) from probabilities directly. Softmax outputs can be
~1e-30, and log(1e-30) is numerically unstable. Always pass *logits* and
compute log-probabilities via F.log_softmax(z), which uses the log-sum-exp
trick internally and is numerically stable.

So the standard call pattern is:
    logits = model(x, return_logits=True)   # not softmax probabilities!
    loss = kl_divergence_loss(p_target, logits)
"""

from __future__ import annotations
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================
# Helpers
# =============================================================
def _entropy_from_probs(p: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Shannon entropy in NATS (natural log) of a probability distribution.

    Args:
        p: (..., K) probabilities (each row sums to 1).
    Returns:
        (...,) entropy of each row.

    NOTE: We use natural log here for consistency with PyTorch's KL/log_softmax
    (which use natural log). The entropy in *bits* is just this divided by ln 2,
    used only for visualisation/reporting purposes.
    """
    return -(p * torch.log(p.clamp_min(eps))).sum(dim=-1)


def _check_target_distribution(p: torch.Tensor, atol: float = 1e-3) -> None:
    """Assert that p is a valid distribution along the last dim."""
    s = p.sum(dim=-1)
    if not torch.all((s - 1.0).abs() < atol):
        raise ValueError(
            f"Target probabilities must sum to 1 along last dim. "
            f"Got sums in [{s.min().item():.4f}, {s.max().item():.4f}]"
        )


# =============================================================
# 1. KL divergence (mandatory baseline)
# =============================================================
def kl_divergence_loss(
    p_target: torch.Tensor,
    logits: torch.Tensor,
    reduction: Literal["mean", "sum", "none"] = "mean",
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Forward KL divergence: KL(p_target || q_pred).

    KL(p || q) = sum_y p(y) [ log p(y) - log q(y) ]

    The first term (the entropy of p) is constant w.r.t. model params and
    so does NOT affect gradients. Cross-entropy alone (sum_y p(y) * -log q(y))
    is sufficient as the *training* loss. We compute the full KL anyway so
    the reported loss value is interpretable: KL(p||q) = 0 iff p == q.

    Args:
        p_target: (B, K) target distribution from CIFAR-10H.
        logits:   (B, K) raw logits from the model (pre-softmax).
        reduction: "mean" | "sum" | "none" (per-sample loss is shape (B,))
        eps: numerical floor for log p_target.

    Returns:
        scalar (default), or (B,) if reduction == "none".

    Why we pass logits, not probabilities:
        F.log_softmax is numerically stable; log(softmax(.)) is not.
    """
    _check_target_distribution(p_target)
    # log q(y) = log_softmax(z)
    log_q = F.log_softmax(logits, dim=-1)
    # log p(y), with eps clamp because target may have exact zeros
    log_p = torch.log(p_target.clamp_min(eps))
    # per-sample KL: sum_y p(y) * (log p(y) - log q(y))
    per_sample = (p_target * (log_p - log_q)).sum(dim=-1)
    if reduction == "mean":
        return per_sample.mean()
    if reduction == "sum":
        return per_sample.sum()
    return per_sample


# =============================================================
# 2. Jensen-Shannon divergence (additional standard loss)
# =============================================================
def jsd_loss(
    p_target: torch.Tensor,
    logits: torch.Tensor,
    reduction: Literal["mean", "sum", "none"] = "mean",
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Jensen-Shannon divergence: a symmetric and bounded variant of KL.

    JSD(p, q) = 0.5 * KL(p || m) + 0.5 * KL(q || m)
    where  m = 0.5 * (p + q).

    Properties:
      - Symmetric: JSD(p, q) = JSD(q, p)
      - Bounded:   JSD ∈ [0, log 2] (≈ 0.693 nats)
      - JSD = 0  iff  p == q

    Why use JSD instead of KL?
      - When q assigns very low mass where p is high, KL can blow up; JSD stays
        bounded, leading to smoother training on outliers.
      - For pure evaluation (rather than training), symmetry is conceptually nicer.
    """
    _check_target_distribution(p_target)
    q_pred = F.softmax(logits, dim=-1)
    m = 0.5 * (p_target + q_pred)

    log_m = torch.log(m.clamp_min(eps))
    log_p = torch.log(p_target.clamp_min(eps))
    log_q = F.log_softmax(logits, dim=-1)  # stable log of q

    # KL(p || m) and KL(q || m), per-sample
    kl_pm = (p_target * (log_p - log_m)).sum(dim=-1)
    kl_qm = (q_pred   * (log_q - log_m)).sum(dim=-1)
    per_sample = 0.5 * kl_pm + 0.5 * kl_qm

    if reduction == "mean":
        return per_sample.mean()
    if reduction == "sum":
        return per_sample.sum()
    return per_sample


# =============================================================
# 3. CUSTOM LOSS: entropy-weighted KL
# =============================================================
def entropy_weighted_kl_loss(
    p_target: torch.Tensor,
    logits: torch.Tensor,
    alpha: float = 1.0,
    reduction: Literal["mean", "sum", "none"] = "mean",
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Custom task-specific loss for soft-label disagreement prediction.

        L(p, q) = KL(p || q) * (1 + alpha * H(p))

    where H(p) is the Shannon entropy of the target (in nats), and alpha >= 0
    controls how strongly high-disagreement samples are upweighted.

    MOTIVATION
    ----------
    From our Phase-1 entropy analysis, ~70% of CIFAR-10H images have very
    low entropy (annotators near-unanimous). The remaining ~30% carry the
    actual disagreement structure we want to learn. Vanilla KL gives every
    image equal weight, so gradients are dominated by easy near-one-hot
    targets and the high-entropy minority -- which is the part of the
    dataset our model most needs to fit -- contributes only proportionally
    to its frequency.

    This loss multiplies per-image KL by (1 + alpha * H(p)) so that
    high-entropy targets contribute more strongly to gradients without
    completely ignoring easy cases.

    PROPERTIES
    ----------
    - alpha = 0  =>  reduces exactly to plain KL (sanity check)
    - When p is one-hot, H(p) = 0 and the multiplier is 1 (no extra weight)
    - When p is uniform, H(p) = ln 10 ≈ 2.30 nats, multiplier = 1 + 2.30*alpha
    - Conceptually similar to focal loss (Lin et al. 2017) but the difficulty
      signal here comes from the *target distribution's entropy*, not from
      the prediction's confidence. This is a meaningful distinction:
        * focal loss    : weight = (1 - q_y_true)^gamma  (prediction-driven)
        * this loss     : weight = (1 + alpha * H(p))    (target-driven)
      Target-driven weighting is appropriate here because we know a priori,
      from the dataset itself, which images are "hard" -- they're the ones
      humans disagreed on.

    Args:
        p_target: (B, K) target soft labels.
        logits:   (B, K) raw model logits.
        alpha:    weighting strength (>= 0). alpha=0 recovers plain KL.
        reduction: "mean" | "sum" | "none".
        eps: numerical floor.
    """
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")
    _check_target_distribution(p_target)

    # Per-sample KL (in nats, same units as H)
    log_q = F.log_softmax(logits, dim=-1)
    log_p = torch.log(p_target.clamp_min(eps))
    kl_per_sample = (p_target * (log_p - log_q)).sum(dim=-1)        # (B,)

    # Per-sample target entropy (in nats)
    H_per_sample = _entropy_from_probs(p_target, eps=eps)            # (B,)

    # Multiplicative weighting
    weight = 1.0 + alpha * H_per_sample                              # (B,)
    per_sample = kl_per_sample * weight

    if reduction == "mean":
        return per_sample.mean()
    if reduction == "sum":
        return per_sample.sum()
    return per_sample


# =============================================================
# 4. Loss factory and module wrappers
# =============================================================
class SoftLabelLoss(nn.Module):
    """
    Convenience nn.Module wrapper around the three loss functions, so the
    training loop can swap losses without changing call signatures.

    Use:
        criterion = SoftLabelLoss(name="kl")
        loss = criterion(p_target, logits)
    """

    SUPPORTED = ("kl", "jsd", "entropy_weighted_kl")

    def __init__(self, name: str, alpha: float = 1.0):
        super().__init__()
        if name not in self.SUPPORTED:
            raise ValueError(
                f"Unknown loss {name!r}. Supported: {self.SUPPORTED}"
            )
        self.name = name
        self.alpha = alpha

    def forward(self, p_target: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if self.name == "kl":
            return kl_divergence_loss(p_target, logits)
        if self.name == "jsd":
            return jsd_loss(p_target, logits)
        if self.name == "entropy_weighted_kl":
            return entropy_weighted_kl_loss(p_target, logits, alpha=self.alpha)
        raise RuntimeError(f"unreachable: {self.name}")

    def extra_repr(self) -> str:
        if self.name == "entropy_weighted_kl":
            return f"name={self.name}, alpha={self.alpha}"
        return f"name={self.name}"


def get_loss(name: str, **kwargs) -> SoftLabelLoss:
    """Factory: get_loss('kl'), get_loss('jsd'), get_loss('entropy_weighted_kl', alpha=1.5)"""
    return SoftLabelLoss(name=name, **kwargs)


# =============================================================
# 5. Sanity checks
# =============================================================
if __name__ == "__main__":
    torch.manual_seed(0)

    # Build some fake targets and logits
    B, K = 8, 10

    # Half one-hot, half spread out
    p_onehot = F.one_hot(torch.tensor([3, 5, 1, 7]), num_classes=K).float()
    p_spread = torch.tensor([
        [0.4, 0.3, 0.0, 0.0, 0.0, 0.1, 0.2, 0.0, 0.0, 0.0],   # genuinely confused
        [0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0],   # 50/50
        [0.1] * 10,                                            # nearly uniform
        [0.7, 0.0, 0.0, 0.1, 0.0, 0.1, 0.0, 0.1, 0.0, 0.0],   # mild
    ])
    p = torch.cat([p_onehot, p_spread], dim=0)                # (8, 10)
    p = p / p.sum(dim=-1, keepdim=True)                        # ensure sums to 1

    # Three logit conditions for a controlled test:
    logits_perfect = torch.log(p.clamp_min(1e-12))             # softmax(.) == p exactly
    logits_uniform = torch.zeros(B, K)                          # softmax(.) = uniform
    logits_random  = torch.randn(B, K)

    print("=== Sanity check: KL(p || softmax(logits)) ===")
    print(f"  perfect pred:  {kl_divergence_loss(p, logits_perfect).item():.6f}  (should be ~0)")
    print(f"  uniform pred:  {kl_divergence_loss(p, logits_uniform).item():.6f}  (should be > 0)")
    print(f"  random  pred:  {kl_divergence_loss(p, logits_random ).item():.6f}")

    print("\n=== Sanity check: JSD ===")
    print(f"  perfect pred:  {jsd_loss(p, logits_perfect).item():.6f}  (should be ~0)")
    print(f"  uniform pred:  {jsd_loss(p, logits_uniform).item():.6f}  (should be in [0, ln 2 = 0.693])")
    print(f"  random  pred:  {jsd_loss(p, logits_random ).item():.6f}")

    print("\n=== Sanity check: entropy-weighted KL (alpha=1.0) ===")
    print(f"  perfect pred:  {entropy_weighted_kl_loss(p, logits_perfect, alpha=1.0).item():.6f}  (should be ~0)")
    print(f"  uniform pred:  {entropy_weighted_kl_loss(p, logits_uniform, alpha=1.0).item():.6f}")
    print(f"  random  pred:  {entropy_weighted_kl_loss(p, logits_random,  alpha=1.0).item():.6f}")

    print("\n=== alpha=0 should reduce to plain KL ===")
    plain  = kl_divergence_loss(p, logits_random).item()
    alpha0 = entropy_weighted_kl_loss(p, logits_random, alpha=0.0).item()
    print(f"  KL                                = {plain:.6f}")
    print(f"  entropy-weighted KL (alpha=0)     = {alpha0:.6f}")
    print(f"  difference                        = {abs(plain - alpha0):.2e}  (should be ~0)")

    print("\n=== Per-sample weighting demo ===")
    per_kl   = kl_divergence_loss(p, logits_random, reduction="none")
    per_ewkl = entropy_weighted_kl_loss(p, logits_random, alpha=1.0, reduction="none")
    H_p      = _entropy_from_probs(p)
    print("  idx | H(p) [nats] | KL(p,q) | weight=(1+H) | EWKL/KL ratio")
    print("  ----|-------------|---------|--------------|--------------")
    for i in range(B):
        ratio = (per_ewkl[i] / per_kl[i]).item() if per_kl[i] > 1e-9 else float("nan")
        print(f"   {i}  |   {H_p[i]:.3f}     | {per_kl[i].item():.4f}  |    {(1 + H_p[i]).item():.3f}     |    {ratio:.3f}")
