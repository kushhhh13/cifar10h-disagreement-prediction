# Ablation summary — primary metric: Pearson r between predicted and true entropy

## Reference run

| Variant | Pearson r ↑ | Spearman ρ ↑ | P@200 ↑ | P@500 ↑ | Modal top-1 |
|---|---:|---:|---:|---:|---:|
| Linear head, CIFAR-pretrain, KL | 0.4572 | 0.4539 | 0.365 | 0.538 | 0.911 |

## A: Backbone initialization

| Variant | Pearson r ↑ | Spearman ρ ↑ | P@200 ↑ | P@500 ↑ | Modal top-1 |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 hard-label pretrain (ours) | 0.4572 | 0.4539 | 0.365 | 0.538 | 0.911 |
| Random init | 0.3138 | 0.3383 | 0.235 | 0.448 | 0.813 |
| ImageNet pretrain (residual stages only) | 0.3255 | 0.3544 | 0.240 | 0.452 | 0.826 |

## B: Loss function

| Variant | Pearson r ↑ | Spearman ρ ↑ | P@200 ↑ | P@500 ↑ | Modal top-1 |
|---|---:|---:|---:|---:|---:|
| KL divergence | 0.4572 | 0.4539 | 0.365 | 0.538 | 0.911 |
| Jensen-Shannon | 0.4237 | 0.4308 | 0.350 | 0.534 | 0.910 |
| Entropy-weighted KL (α=1.0) | 0.4567 | 0.4512 | 0.350 | 0.526 | 0.912 |

## D: Prediction head

| Variant | Pearson r ↑ | Spearman ρ ↑ | P@200 ↑ | P@500 ↑ | Modal top-1 |
|---|---:|---:|---:|---:|---:|
| Linear (single layer) | 0.4572 | 0.4539 | 0.365 | 0.538 | 0.911 |
| MLP (256 hidden, dropout 0.3) | 0.4229 | 0.4301 | 0.310 | 0.518 | 0.890 |
| Linear + learnable temperature | 0.4030 | 0.4307 | 0.300 | 0.502 | 0.899 |
