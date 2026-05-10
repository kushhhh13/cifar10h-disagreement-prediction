"""
train.py
========
Generic training loop for soft-label disagreement prediction.

DESIGN PHILOSOPHY
-----------------
This module knows nothing about specific experiments. It accepts:
  - a model (any nn.Module returning logits)
  - a loss function (callable: (target_probs, logits) -> scalar)
  - dataloaders (any with (image, soft_label, idx) tuples)
  - a TrainConfig
And returns training history + best checkpoint path.

This separation matters because the brief requires running the same training
protocol with different losses, different head designs, different
initialisations, etc. (the ablation studies in section 6.2). If the training
loop knew about specific losses or datasets, we'd duplicate code for each
ablation. With this design, every experiment is a small orchestration script.

VIVA-CRITICAL POINTS
--------------------
1. Same optimizer/LR/batch/augmentation across compared losses (the brief
   explicitly mandates this -- it's what makes the ablation a fair test).
2. Early stopping on validation loss (best model, not last model).
3. Logits returned by model.forward(return_logits=True), passed to losses
   that compute log_softmax internally for numerical stability.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Optional, Dict, Any
import json
import time

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm


# =============================================================
# Config
# =============================================================
@dataclass
class TrainConfig:
    """
    Mutable hyperparameters for one training run.

    Defaults are tuned for soft-label fine-tuning on CIFAR-10H (Phase B).
    Pretraining on hard labels (Phase A) overrides several of these.
    """
    # Optimization
    learning_rate: float = 1e-3
    weight_decay:  float = 5e-4
    epochs:        int   = 60
    batch_size:    int   = 128

    # Early stopping
    patience: int = 10           # epochs without val improvement before stopping

    # Logging / checkpointing
    log_every: int = 50          # log every N batches
    save_dir:  str = "outputs/checkpoints"
    run_name:  str = "default"

    # Misc
    grad_clip_norm: float = 1.0  # 0.0 disables gradient clipping
    seed: int = 42

    def __post_init__(self):
        Path(self.save_dir).mkdir(parents=True, exist_ok=True)


# =============================================================
# Device selection
# =============================================================
def select_device(prefer_mps: bool = True, verbose: bool = True) -> torch.device:
    """
    Return the best-available compute device.

    Priority order: MPS (Apple Silicon GPU) -> CUDA -> CPU.
    """
    if prefer_mps and torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    if verbose:
        print(f"[train] Using device: {device}")
    return device


def synchronize(device: torch.device) -> None:
    """Block until pending device work is done. No-op on CPU."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


# =============================================================
# One epoch, train side
# =============================================================
def run_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: Callable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip_norm: float = 0.0,
    progress: bool = True,
) -> Dict[str, float]:
    """
    Train for one full pass over `loader`. Returns mean loss and timing.

    The dataloader is expected to yield (image, soft_label, idx) tuples.
    """
    model.train()
    total_loss, total_n = 0.0, 0
    t0 = time.time()
    iterator = tqdm(loader, desc="train", leave=False) if progress else loader

    for batch in iterator:
        # Loaders we built return (img, soft_label, original_idx).
        # Pretraining loaders return (img, hard_label) -- we handle both shapes.
        if len(batch) == 3:
            x, p_target, _idx = batch
        else:
            x, p_target = batch
        x = x.to(device, non_blocking=True)
        p_target = p_target.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x, return_logits=True)
        loss = loss_fn(p_target, logits)
        loss.backward()
        if grad_clip_norm and grad_clip_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_n    += bs

    synchronize(device)
    return {
        "loss":     total_loss / max(total_n, 1),
        "time_sec": time.time() - t0,
    }


# =============================================================
# One epoch, eval side
# =============================================================
@torch.no_grad()
def run_eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: Callable,
    device: torch.device,
) -> Dict[str, float]:
    """
    Evaluate on `loader`. Returns mean loss + a couple of cheap metrics:
      - top1: top-1 agreement with the modal target class
      - mean_predicted_entropy: mean H(q) of the model's predictions (nats)
      - mean_target_entropy:    mean H(p) of the targets (nats)

    These cheap metrics are *signals* during training, not the formal
    Phase-5 evaluation. Phase 5 reports the full required metric suite.
    """
    model.eval()
    total_loss, total_n, total_correct = 0.0, 0, 0
    sum_pred_H, sum_targ_H = 0.0, 0.0

    for batch in loader:
        if len(batch) == 3:
            x, p_target, _idx = batch
        else:
            x, p_target = batch
        x = x.to(device, non_blocking=True)
        p_target = p_target.to(device, non_blocking=True)

        logits = model(x, return_logits=True)
        loss = loss_fn(p_target, logits)

        q_pred = logits.softmax(dim=-1)
        # Top-1 agreement with the modal target
        pred_top  = q_pred.argmax(dim=-1)
        targ_mode = p_target.argmax(dim=-1)
        total_correct += (pred_top == targ_mode).sum().item()

        # Predicted/target entropy (nats), summed for batch averaging later
        sum_pred_H += -(q_pred * (q_pred.clamp_min(1e-12).log())).sum().item()
        sum_targ_H += -(p_target * (p_target.clamp_min(1e-12).log())).sum().item()

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_n    += bs

    synchronize(device)
    return {
        "loss": total_loss / max(total_n, 1),
        "top1": total_correct / max(total_n, 1),
        "mean_predicted_entropy_nats": sum_pred_H / max(total_n, 1),
        "mean_target_entropy_nats":    sum_targ_H / max(total_n, 1),
    }


# =============================================================
# Top-level training driver
# =============================================================
def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: Callable,
    config: TrainConfig,
    device: Optional[torch.device] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Train `model` end-to-end.

    Returns:
        dict with 'history', 'best_epoch', 'best_val_loss', 'checkpoint_path',
        'config', and 'metadata'. Also writes:
          {save_dir}/{run_name}_best.pt           -- best model weights
          {save_dir}/{run_name}_history.json      -- per-epoch metrics
    """
    device = device or select_device()
    model.to(device)

    # Reproducibility: seed only AFTER we've decided the device, so the seed
    # affects model-init draws if any extra params are added here in future.
    torch.manual_seed(config.seed)

    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=1e-6)

    history = []
    best_val = float("inf")
    best_epoch = -1
    epochs_since_improve = 0

    save_dir = Path(config.save_dir)
    ckpt_path = save_dir / f"{config.run_name}_best.pt"
    hist_path = save_dir / f"{config.run_name}_history.json"

    print(f"[train] Starting run '{config.run_name}' for {config.epochs} epochs")
    for epoch in range(1, config.epochs + 1):
        train_metrics = run_train_epoch(
            model, train_loader, loss_fn, optimizer, device,
            grad_clip_norm=config.grad_clip_norm, progress=True,
        )
        val_metrics = run_eval_epoch(model, val_loader, loss_fn, device)
        scheduler.step()

        # Compose a single-line summary
        lr_now = scheduler.get_last_lr()[0]
        print(
            f"  epoch {epoch:3d}/{config.epochs} "
            f"| train loss {train_metrics['loss']:.4f} "
            f"| val loss {val_metrics['loss']:.4f} "
            f"| val top1 {val_metrics['top1']:.3f} "
            f"| pred-H {val_metrics['mean_predicted_entropy_nats']:.3f} "
            f"| LR {lr_now:.2e} "
            f"| {train_metrics['time_sec']:.1f}s"
        )

        history.append({
            "epoch": epoch,
            "train_loss":       train_metrics["loss"],
            "train_time_sec":   train_metrics["time_sec"],
            "val_loss":         val_metrics["loss"],
            "val_top1":         val_metrics["top1"],
            "val_pred_H":       val_metrics["mean_predicted_entropy_nats"],
            "val_targ_H":       val_metrics["mean_target_entropy_nats"],
            "lr":               lr_now,
        })

        # Save best
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "config": asdict(config),
            }, ckpt_path)
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= config.patience:
                print(f"  early stopping at epoch {epoch} "
                      f"(no improvement for {config.patience} epochs)")
                break

    summary = {
        "history":          history,
        "best_epoch":       best_epoch,
        "best_val_loss":    best_val,
        "checkpoint_path":  str(ckpt_path),
        "config":           asdict(config),
        "metadata":         extra_metadata or {},
    }
    with open(hist_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[train] Best val loss {best_val:.4f} at epoch {best_epoch}, "
          f"saved to {ckpt_path}")

    return summary
