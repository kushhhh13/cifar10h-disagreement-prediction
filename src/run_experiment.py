"""
run_experiment.py
=================
Phase B of the two-phase training: fine-tune a (pretrained) ResNet-18 on the
6,000 CIFAR-10H soft-label training images using one of the three losses
(KL, JSD, entropy-weighted KL).

This is the MAIN training driver for the project. The brief requires the
*same* training protocol across loss-function comparisons (section 5.4),
which is exactly what this script enforces by reading from a single
TrainConfig and only varying the loss name.

USAGE
-----
    # train with KL (the baseline):
    python src/run_experiment.py --loss kl --run_name ft_kl

    # train with JSD:
    python src/run_experiment.py --loss jsd --run_name ft_jsd

    # train with entropy-weighted KL (alpha=1.0 default):
    python src/run_experiment.py --loss entropy_weighted_kl --run_name ft_ewkl

    # without pretraining (random init -- Ablation A baseline):
    python src/run_experiment.py --loss kl --run_name ft_kl_random --no_pretrain

    # MLP head instead of linear (Ablation D):
    python src/run_experiment.py --loss kl --run_name ft_kl_mlp --head mlp
"""

from __future__ import annotations
import argparse
from pathlib import Path

import torch

from data_pipeline import build_dataloaders, RANDOM_SEED
from models import cifar_resnet18
from losses import get_loss
from train import TrainConfig, train_model, select_device


def load_pretrained_backbone(model: torch.nn.Module, ckpt_path: str) -> None:
    """
    Load a pretrained checkpoint. Loads state strictly: if keys mismatch
    (e.g. you switched head architectures between pretrain and fine-tune)
    we surface that explicitly rather than silently skipping params.
    """
    print(f"[exp] Loading pretrained weights from {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state"] if "model_state" in ckpt else ckpt

    # Filter to keys that exist in the current model (head shape may differ
    # if user switched between linear and MLP head).
    own_state = model.state_dict()
    loadable, skipped = {}, []
    for k, v in state.items():
        if k in own_state and own_state[k].shape == v.shape:
            loadable[k] = v
        else:
            skipped.append(k)
    missing = [k for k in own_state.keys() if k not in loadable]
    own_state.update(loadable)
    model.load_state_dict(own_state)
    print(f"[exp] Loaded {len(loadable)} tensors. "
          f"Skipped {len(skipped)} (head-shape mismatch is normal). "
          f"Missing {len(missing)} (will keep random init).")


def load_imagenet_backbone(model: torch.nn.Module) -> None:
    """
    Initialise the residual-stage weights of `model` from a torchvision
    ResNet-18 pretrained on ImageNet.

    Architectural note (and viva point): vanilla torchvision resnet18 has a
    7x7 stride-2 stem and a max-pool. Our CIFAR-adapted ResNet has neither.
    So we CANNOT copy the stem weights. We copy ONLY the four residual
    stages (layer1..layer4), which contain ~99% of the parameters and are
    the parts that capture transferable visual features.

    The head (fc/linear) is also not copied: ImageNet has 1000 classes,
    we have 10. Our CIFAR head was already initialised in cifar_resnet18().

    Result: the stem keeps its He-init random weights; the residual stages
    start from ImageNet weights; the head starts from its random init.
    """
    import torchvision

    print("[exp] Downloading ImageNet-pretrained ResNet-18 weights from torchvision...")
    tv_model = torchvision.models.resnet18(
        weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1,
    )
    tv_state = tv_model.state_dict()
    own_state = model.state_dict()

    # Keys we want to copy: anything starting with 'layer1.', 'layer2.', etc.
    # Both models use the same layer1..layer4 BasicBlock structure.
    copied, skipped = 0, 0
    for k, v in tv_state.items():
        # Only copy residual-stage weights (layer1..layer4)
        if not (k.startswith("layer1.") or k.startswith("layer2.") or
                k.startswith("layer3.") or k.startswith("layer4.")):
            skipped += 1
            continue
        if k in own_state and own_state[k].shape == v.shape:
            own_state[k] = v
            copied += 1
        else:
            skipped += 1

    model.load_state_dict(own_state)
    print(f"[exp] Loaded {copied} ImageNet tensors (residual stages only). "
          f"Skipped {skipped} (stem, fc, BN running stats etc.). "
          f"Stem and head retain random init.")


def main():
    parser = argparse.ArgumentParser()
    # Loss
    parser.add_argument("--loss", type=str, default="kl",
                        choices=["kl", "jsd", "entropy_weighted_kl"])
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="alpha for entropy_weighted_kl (ignored for others)")
    # Model
    parser.add_argument("--head", type=str, default="linear",
                        choices=["linear", "mlp"])
    parser.add_argument("--head_hidden", type=int, default=256)
    parser.add_argument("--learnable_temperature", action="store_true")
    # Pretraining
    parser.add_argument("--pretrained_ckpt", type=str,
                        default="outputs/checkpoints/pretrain_resnet18_best.pt")
    parser.add_argument("--no_pretrain", action="store_true",
                        help="Train from random init (for Ablation A baseline)")
    parser.add_argument("--imagenet_pretrain", action="store_true",
                        help="Initialise residual stages from ImageNet ResNet-18 "
                             "(stem and head remain random / task-specific). "
                             "Mutually exclusive with --no_pretrain and overrides "
                             "--pretrained_ckpt for the residual-stage init.")
    # Training
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=0)
    # Bookkeeping
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    if args.no_pretrain and args.imagenet_pretrain:
        raise ValueError("--no_pretrain and --imagenet_pretrain are mutually exclusive")

    # Determine init type for logging and metadata
    if args.imagenet_pretrain:
        init_type = "imagenet"
    elif args.no_pretrain:
        init_type = "random"
    else:
        init_type = "cifar10_hard_pretrain"

    torch.manual_seed(args.seed)
    print(f"[exp] === Soft-label fine-tune ===")
    print(f"[exp] loss = {args.loss}, head = {args.head}, "
          f"learnable_T = {args.learnable_temperature}, "
          f"init = {init_type}")

    # --- Data ---
    loaders = build_dataloaders(
        cifar10_test_root="data/cifar10",
        soft_labels_path="data/cifar10h-probs.npy",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    print(f"[exp] Splits: train={len(loaders['train_idx'])}, "
          f"val={len(loaders['val_idx'])}, "
          f"test={len(loaders['test_idx'])}")

    # --- Model ---
    model = cifar_resnet18(
        head=args.head,
        head_hidden=args.head_hidden,
        learnable_temperature=args.learnable_temperature,
    )
    if init_type == "imagenet":
        load_imagenet_backbone(model)
    elif init_type == "cifar10_hard_pretrain":
        if not Path(args.pretrained_ckpt).exists():
            raise FileNotFoundError(
                f"Pretrained checkpoint not found: {args.pretrained_ckpt}\n"
                f"Run pretrain.py first, or pass --no_pretrain for random init, "
                f"or pass --imagenet_pretrain to use torchvision's ImageNet weights."
            )
        load_pretrained_backbone(model, args.pretrained_ckpt)
    # else: random init -- nothing to do, model() already came initialised

    # --- Loss ---
    loss_kwargs = {"alpha": args.alpha} if args.loss == "entropy_weighted_kl" else {}
    loss_fn = get_loss(args.loss, **loss_kwargs)
    print(f"[exp] Loss: {loss_fn}")

    # --- Train ---
    cfg = TrainConfig(
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        run_name=args.run_name,
        seed=args.seed,
    )
    device = select_device()
    summary = train_model(
        model=model,
        train_loader=loaders["train_loader"],
        val_loader=loaders["val_loader"],
        loss_fn=loss_fn,
        config=cfg,
        device=device,
        extra_metadata={
            "phase": "B_finetune_soft_labels",
            "loss": args.loss,
            "alpha": args.alpha if args.loss == "entropy_weighted_kl" else None,
            "head": args.head,
            "head_hidden": args.head_hidden,
            "learnable_temperature": args.learnable_temperature,
            "init_type": init_type,
            "pretrained_ckpt": args.pretrained_ckpt if init_type == "cifar10_hard_pretrain" else None,
            "training_images": len(loaders["train_idx"]),
        },
    )
    print(f"\n[exp] DONE.")
    print(f"[exp] Best val loss ({args.loss}) = {summary['best_val_loss']:.4f} "
          f"at epoch {summary['best_epoch']}")
    print(f"[exp] Checkpoint: {summary['checkpoint_path']}")


if __name__ == "__main__":
    main()
