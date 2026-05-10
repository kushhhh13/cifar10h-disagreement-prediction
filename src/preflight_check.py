"""
preflight_check.py
==================
Run this BEFORE starting any real training. It verifies:
  1. PyTorch + MPS are available
  2. CIFAR-10 can be downloaded by torchvision
  3. The full data pipeline (CIFAR-10 + CIFAR-10H) loads correctly
  4. Model forward+backward runs on MPS
  5. One mini-batch of training works end-to-end with each loss

If anything fails, you'll know now -- before you commit to a 30-minute training run.

USAGE:
    python src/preflight_check.py
"""

from __future__ import annotations
import time
import torch

from data_pipeline import build_dataloaders, RANDOM_SEED
from models import cifar_resnet18
from losses import get_loss
from train import select_device, run_train_epoch, TrainConfig
from torch.optim import AdamW


def main():
    print("=" * 60)
    print("PRE-FLIGHT CHECK")
    print("=" * 60)

    # ---- 1. PyTorch / MPS ----
    print("\n[1] PyTorch and MPS")
    print(f"    torch version : {torch.__version__}")
    print(f"    MPS built     : {torch.backends.mps.is_built()}")
    print(f"    MPS available : {torch.backends.mps.is_available()}")
    device = select_device()
    if device.type != "mps":
        print(f"    !!! Not using MPS -- training will be very slow.")

    # ---- 2. MPS speed test (matmul) ----
    print("\n[2] MPS speed test (4096x4096 matmul, 5 iters)")
    if device.type == "mps":
        x_mps = torch.randn(4096, 4096, device="mps")
        x_cpu = torch.randn(4096, 4096, device="cpu")
        # warm-up
        for _ in range(3):
            _ = x_mps @ x_mps
        torch.mps.synchronize()
        t0 = time.time(); [x_mps @ x_mps for _ in range(5)]; torch.mps.synchronize()
        t_mps = time.time() - t0
        t0 = time.time(); [x_cpu @ x_cpu for _ in range(5)]
        t_cpu = time.time() - t0
        print(f"    CPU: {t_cpu:.3f}s   MPS: {t_mps:.3f}s   speedup: {t_cpu/t_mps:.1f}x")
        if t_cpu / t_mps < 2.0:
            print("    !!! Speedup under 2x -- MPS may not be working correctly.")
    else:
        print("    skipped (no MPS)")

    # ---- 3. Data pipeline ----
    print("\n[3] Data pipeline")
    t0 = time.time()
    loaders = build_dataloaders(
        cifar10_test_root="data/cifar10",
        soft_labels_path="data/cifar10h-probs.npy",
        batch_size=64,
        num_workers=0,
    )
    print(f"    built in {time.time()-t0:.1f}s")
    print(f"    train: {len(loaders['train_idx'])} images")
    print(f"    val  : {len(loaders['val_idx'])} images")
    print(f"    test : {len(loaders['test_idx'])} images")

    # Pull one batch
    batch = next(iter(loaders["train_loader"]))
    x, p, idx = batch
    print(f"    one batch shape: img {tuple(x.shape)}, soft {tuple(p.shape)}")
    print(f"    soft sums to 1?  min sum {p.sum(-1).min():.6f}, max {p.sum(-1).max():.6f}")

    # ---- 4. Forward pass on MPS ----
    print("\n[4] Forward + backward pass on device")
    model = cifar_resnet18().to(device)
    x = x.to(device); p = p.to(device)
    t0 = time.time()
    logits = model(x, return_logits=True)
    loss = get_loss("kl")(p, logits)
    loss.backward()
    if device.type == "mps":
        torch.mps.synchronize()
    print(f"    forward + KL + backward: {time.time()-t0:.3f}s, loss={loss.item():.4f}")

    # ---- 5. One full epoch (just to see throughput) ----
    print("\n[5] One full training epoch on the 6k soft-label train set")
    model = cifar_resnet18().to(device)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
    for loss_name in ("kl", "jsd", "entropy_weighted_kl"):
        print(f"    loss = {loss_name}")
        t0 = time.time()
        metrics = run_train_epoch(
            model, loaders["train_loader"],
            get_loss(loss_name), optimizer, device,
            grad_clip_norm=1.0, progress=False,
        )
        print(f"      {metrics['time_sec']:.1f}s,  mean loss {metrics['loss']:.4f}")

    print("\n" + "=" * 60)
    print("ALL PRE-FLIGHT CHECKS PASSED.")
    print("Estimated wall-clock per soft-label fine-tune (60 epochs): "
          f"~{60 * metrics['time_sec'] / 60:.1f} minutes")
    print("=" * 60)


if __name__ == "__main__":
    main()
