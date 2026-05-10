# Predicting Human Annotator Disagreement on CIFAR-10H

**Deep Neural Networks — 3rd Year Course Project**

A ResNet-18 trained to predict the full distribution of human annotator labels for CIFAR-10 images, rather than a single hard class. Instead of asking *"what is this image?"*, the model asks *"what will people think this image is, and how much will they disagree?"*

---

## Quick summary of results

| Metric | Best model (`ft_kl`) |
|---|---|
| Pearson r (predicted vs true entropy) | **0.457** |
| Spearman rho | **0.454** |
| Precision@500 | **0.538** |
| Modal-class top-1 accuracy | **91.1%** |
| Mean KL(p || q) on test set | 0.233 +/- 0.540 nats |

---

## Table of Contents

1. [What this project is and is not](#what-this-project-is-and-is-not)
2. [Setup on Apple Silicon](#setup-on-apple-silicon)
3. [Project structure](#project-structure)
4. [Dataset](#dataset)
5. [Complete workflow](#complete-workflow)
6. [All training commands at a glance](#all-training-commands-at-a-glance)
7. [Results and outputs](#results-and-outputs)
8. [Key design decisions](#key-design-decisions)
9. [Citation](#citation)

---

## What this project is and is not

**NOT** a standard classifier that outputs one label.

**IS** a model that outputs a 10-dimensional probability distribution `q(y|x)` matching the empirical human annotator distribution `p(y|x)` from CIFAR-10H.

A standard classifier for a blurry cat/dog image outputs:

    cat (95% confident)

This model outputs:

    [cat: 0.55, dog: 0.30, deer: 0.10, bird: 0.05, all others: 0.00]

Meaning: approximately 55% of annotators would call this a cat, 30% would say dog, 10% deer.

---

## Setup on Apple Silicon

Tested on M4 MacBook with Python 3.13, PyTorch MPS backend.

```bash
cd disagreement-prediction

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

# Add to your shell rc file, or export in every new terminal:
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

Verify MPS:

```bash
python3 -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
# Should print: MPS available: True
```

Run the pre-flight check before any training:

```bash
python src/preflight_check.py
```

This verifies MPS speed, CIFAR-10 download, the full data pipeline, and prints an estimated training time per epoch.

---

## Project structure

```
disagreement-prediction/
|
|-- data/
|   |-- cifar10h-probs.npy          # 10,000 x 10 soft-label matrix  [INCLUDED]
|   |-- cifar10h-counts.npy         # 10,000 x 10 raw annotator counts  [INCLUDED]
|   `-- cifar10/                    # CIFAR-10 images (auto-downloaded by torchvision)
|
|-- src/
|   |-- data_pipeline.py            # Loaders, stratified splits, entropy helpers
|   |-- models.py                   # CIFAR-adapted ResNet-18 with configurable head
|   |-- losses.py                   # KL divergence, JSD, entropy-weighted KL
|   |-- train.py                    # Generic training loop (early stopping, checkpointing)
|   |-- pretrain.py                 # Phase A: hard-label pretraining on 50k CIFAR-10
|   |-- run_experiment.py           # Phase B: soft-label fine-tuning
|   |-- evaluate.py                 # Full evaluation metric suite
|   |-- plot_training_curves.py     # Plot loss/accuracy from history JSONs
|   |-- plot_ablation_summary.py    # Ablation summary chart (Section 6.2)
|   |-- robustness.py               # Corruption + class-conditional checks (Section 6.3)
|   |-- gradcam.py                  # Grad-CAM visualisation (Section 6.4)
|   |-- failure_cases.py            # Failure case analysis (Section 6.4)
|   |-- manual_analysis.py          # Manual inspection grid + CSV form (Section 6.4)
|   |-- visualize_data.py           # 4 required data-stage figures
|   |-- visualize_losses.py         # Loss comparison figure
|   |-- make_architecture_diagram.py  # Architecture diagram + parameter table
|   |-- make_corruption_preview.py  # Corruption severity visual reference
|   `-- preflight_check.py          # Pre-training sanity check
|
|-- outputs/
|   |-- figures/                    # All generated figures (01 to 18)
|   |-- checkpoints/                # Trained model weights (.pt) and history (.json)
|   `-- results/                    # Evaluation metrics, ablation table, failure cases
|
|-- requirements.txt
`-- README.md
```

---

## Dataset

**CIFAR-10H** (Peterson et al., 2019) provides soft labels for all 10,000 CIFAR-10 test images.

- 511,400 human judgments from 2,571 Mechanical Turk workers
- ~51 annotators per image (range 47-63)
- Each row in `cifar10h-probs.npy` is a probability distribution summing to 1

**Critical asymmetry:** The 50,000 CIFAR-10 training images have hard labels only. The 10,000 test images have CIFAR-10H soft labels. These are used differently:

- Hard-label images: backbone pretraining only (Phase A)
- Soft-label images: fine-tuning and evaluation (Phase B)

**Splits (seed=42, stratified by modal class, never changed):**

| Split | Images |
|---|---|
| Train | 6,000 |
| Validation | 2,000 |
| Test | 2,000 |

---

## Complete workflow

### Phase 1 -- Data analysis

```bash
python src/visualize_data.py
```

Generates four required data-stage figures in `outputs/figures/`. Key findings:

- Mean entropy = 0.223 bits (right-skewed -- most images are easy for annotators)
- Cat and deer have the highest per-class disagreement
- Cat/dog and deer/horse are the strongest off-diagonal confusion pairs
- ~70% of images have entropy below 0.5 bits (motivates the entropy-weighted loss)

### Phase 2 -- Architecture

```bash
python src/models.py                    # smoke test: shape + param count
python src/make_architecture_diagram.py # architecture diagram + parameter table
```

The key architectural choice: standard ResNet-18 uses a 7x7 stride-2 conv + max-pool for 224x224 ImageNet inputs. On 32x32 CIFAR this would reduce spatial size to 4x4 before any residual block runs. The CIFAR-adapted version uses a 3x3 stride-1 conv and removes the max-pool, keeping spatial size at 32x32 through the residual stages (32 -> 32 -> 16 -> 8 -> 4).

### Phase 3 -- Loss functions

```bash
python src/losses.py            # sanity checks (all losses = 0 on perfect prediction)
python src/visualize_losses.py  # comparison figure
```

Three losses implemented:

| Loss | Type | Notes |
|---|---|---|
| KL divergence | Mandatory baseline | `KL(p||q)` -- natural choice for distribution targets |
| JSD | Standard | Symmetric, bounded in [0, ln 2 = 0.693 nats] |
| Entropy-weighted KL | Custom | `KL(p||q) * (1 + alpha * H(p))` -- upweights high-disagreement images |

**Important:** All log computations use `F.log_softmax(logits)` on raw logits for numerical stability. Never `log(softmax(x))`.

### Phase 4 -- Training

#### Step 0: Pre-flight check
```bash
python src/preflight_check.py
```

#### Step 1: Phase A -- Pretrain on 50k hard labels
```bash
python src/pretrain.py --epochs 30 --run_name pretrain_resnet18
```

Expected: validation CE ~0.28 (88-90% top-1 accuracy). Runtime: ~30-45 min on M4.

#### Step 2: Phase B -- Fine-tune on 6k soft labels
```bash
python src/run_experiment.py --loss kl               --epochs 60 --run_name ft_kl
python src/run_experiment.py --loss jsd              --epochs 60 --run_name ft_jsd
python src/run_experiment.py --loss entropy_weighted_kl --alpha 1.0 --epochs 60 --run_name ft_ewkl
```

Each run: ~10-15 min on M4. All three use identical hyperparameters (AdamW lr=1e-3, cosine annealing, batch 128) so the loss comparison is a fair experiment.

#### Step 3: Plot curves
```bash
python src/plot_training_curves.py --runs ft_kl ft_jsd ft_ewkl
```

### Phase 5 -- Evaluation

```bash
python src/evaluate.py --runs ft_kl ft_jsd ft_ewkl
```

Computes on the 2,000-image test split:
- KL, JSD, cosine similarity (mean +/- std)
- Pearson r and Spearman rho between predicted and true entropy
- Precision@100, @200, @500
- Modal-class top-1 accuracy

Saves `outputs/results/phase5_evaluation.json` and the summary markdown table.

Note: if evaluating an MLP-head run, add `--head mlp`:
```bash
python src/evaluate.py --runs ft_kl_mlp --head mlp
```

The evaluate script merges results into a single JSON file across calls, so running it multiple times accumulates all runs.

### Phase 6 -- Ablations

All four compulsory ablation dimensions were completed.

**Ablation A + C: Backbone initialisation / training data strategy**
```bash
python src/run_experiment.py --loss kl --no_pretrain      --epochs 60 --run_name ft_kl_random
python src/run_experiment.py --loss kl --imagenet_pretrain --epochs 60 --run_name ft_kl_imagenet
```

**Ablation D: Prediction head**
```bash
python src/run_experiment.py --loss kl --head mlp              --epochs 60 --run_name ft_kl_mlp
python src/run_experiment.py --loss kl --learnable_temperature --epochs 60 --run_name ft_kl_temp
```

**Evaluate and summarise:**
```bash
python src/evaluate.py --runs ft_kl_random ft_kl_imagenet ft_kl_temp
python src/evaluate.py --runs ft_kl_mlp --head mlp
python src/plot_ablation_summary.py
```

**Key finding:** CIFAR-10 pretraining (Pearson r=0.457) beats random init (r=0.314) by 46% -- the largest single effect in the project. Loss function choice has minimal effect. Linear head outperforms MLP (overfitting on small data) and learnable temperature.

### Phase 7 -- Robustness checks

```bash
python src/make_corruption_preview.py           # visual reference for corruptions
python src/robustness.py both --run ft_kl       # both checks, ~3-5 min
```

Applies Gaussian noise, Gaussian blur, and contrast reduction at 5 severity levels. Also evaluates per-class performance.

**Key findings:**
- Blur + contrast: predicted entropy rises monotonically (model learned a generalizable disagreement signal)
- Gaussian noise at high severity: entropy non-monotonic (OOD overconfidence -- known deep network failure mode)
- Cat and dog have worst JSD per class (~2x higher than other classes)
- All classes show predicted H roughly 2-3x higher than true H (systematic over-uncertainty)

### Phase 8 -- Explainability

```bash
# Grad-CAM heatmaps on low/high disagreement images
python src/gradcam.py --run ft_kl

# Top-9 worst predictions by KL(p||q)
python src/failure_cases.py --run ft_kl --n 9

# Surface 25 high-entropy images for manual inspection
python src/manual_analysis.py
```

For manual analysis: open `outputs/figures/17_manual_inspection_grid.png` alongside `outputs/results/manual_disagreement_form.csv`. Fill in the `category` column for each image using the vocabulary below. Then:

```bash
python src/manual_analysis.py --summarise
```

**Category vocabulary:**

| Category | Use when |
|---|---|
| `ambiguous_identity` | Object genuinely between two CIFAR-10 classes |
| `poor_image_quality` | Low resolution, heavy blur, very dark |
| `multi_object` | More than one class-relevant object in frame |
| `boundary_case` | Edge of class definition (unusual specimen or juvenile) |
| `cropping_or_pose` | Identity unclear due to crop angle or viewpoint |
| `other` | Anything else; explain in notes column |

**Our findings from manual inspection (25 images):**
- Ambiguous identity: 15 (60%)
- Poor image quality: 4 (16%)
- Boundary case: 2 (8%)
- Cropping or pose: 2 (8%)
- Multi-object: 1 (4%)
- Other: 1 (4%)

60% of high-disagreement images show genuine visual ambiguity -- the disagreement is real signal, not annotation noise.

---

## All training commands at a glance

```bash
# PRE-FLIGHT
python src/preflight_check.py

# PHASE A: PRETRAIN
python src/pretrain.py --epochs 30 --run_name pretrain_resnet18

# PHASE B: CORE FINE-TUNES
python src/run_experiment.py --loss kl               --epochs 60 --run_name ft_kl
python src/run_experiment.py --loss jsd              --epochs 60 --run_name ft_jsd
python src/run_experiment.py --loss entropy_weighted_kl --alpha 1.0 --epochs 60 --run_name ft_ewkl

# ABLATION A+C: backbone init
python src/run_experiment.py --loss kl --no_pretrain      --epochs 60 --run_name ft_kl_random
python src/run_experiment.py --loss kl --imagenet_pretrain --epochs 60 --run_name ft_kl_imagenet

# ABLATION D: head
python src/run_experiment.py --loss kl --head mlp              --epochs 60 --run_name ft_kl_mlp
python src/run_experiment.py --loss kl --learnable_temperature --epochs 60 --run_name ft_kl_temp

# EVALUATION
python src/evaluate.py --runs ft_kl ft_jsd ft_ewkl
python src/evaluate.py --runs ft_kl_random ft_kl_imagenet ft_kl_temp
python src/evaluate.py --runs ft_kl_mlp --head mlp
python src/plot_ablation_summary.py

# ROBUSTNESS
python src/robustness.py both --run ft_kl

# EXPLAINABILITY
python src/gradcam.py --run ft_kl
python src/failure_cases.py --run ft_kl --n 9
python src/manual_analysis.py
# [fill in manual_disagreement_form.csv]
python src/manual_analysis.py --summarise
```

---

## Results and outputs

### Figures inventory

| # | File | Section | Description |
|---|---|---|---|
| 1 | `01_entropy_histogram.png` | 4.3 | Annotator entropy distribution across dataset |
| 2 | `02_per_class_entropy.png` | 4.3 | Mean entropy per CIFAR-10 class |
| 3 | `03_confusion_matrix.png` | 4.3 | Annotator confusion structure across classes |
| 4 | `04_example_grid.png` | 4.3 | Low vs high disagreement image examples |
| 5 | `05_architecture_diagram.png` | 5.2 | CIFAR-adapted ResNet-18 architecture |
| 6 | `06_parameter_count_table.png` | 5.2 | Parameter counts by model variant |
| 7 | `07_loss_comparison.png` | 5.3 | KL vs JSD vs EWKL properties |
| 8 | `08_training_curves_comparison.png` | 5.4 | Training + validation loss curves |
| 9 | `09_pred_vs_true_entropy_scatter.png` | 6.1 | Predicted vs true entropy scatter |
| 10 | `10_loss_comparison_metrics_bars.png` | 6.1 | All metrics across loss functions |
| 11 | `11_qualitative_examples_ft_kl.png` | 6.1 | Model predictions on representative images |
| 12 | `12_ablation_summary.png` | 6.2 | Required ablation summary chart |
| 13 | `13_corruption_response_ft_kl.png` | 6.3 | Required corruption response plot |
| 13b | `13b_corruption_preview.png` | 6.3 | Visual of each corruption type/severity |
| 14 | `14_class_conditional_ft_kl.png` | 6.3 | Required per-class performance chart |
| 15 | `15_gradcam_ft_kl.png` | 6.4 | Grad-CAM heatmaps (low/high disagreement) |
| 16 | `16_failure_cases_ft_kl.png` | 6.4 | Top-9 failure cases by KL |
| 17 | `17_manual_inspection_grid.png` | 6.4 | 25 high-entropy images for manual labelling |
| 18 | `18_manual_disagreement_categories.png` | 6.4 | Manual analysis category summary |

### Checkpoints inventory

| File | Description | Val loss | Best epoch |
|---|---|---|---|
| `pretrain_resnet18_best.pt` | Phase A hard-label pretrain | CE=0.283 | 18 |
| `ft_kl_best.pt` | KL fine-tune | KL=0.274 | 60 |
| `ft_jsd_best.pt` | JSD fine-tune | JSD=0.061 | 60 |
| `ft_ewkl_best.pt` | EWKL fine-tune (alpha=1.0) | EWKL=0.357 | 60 |
| `ft_kl_random_best.pt` | Ablation A: random init | KL=0.544* | 60 |
| `ft_kl_imagenet_best.pt` | Ablation A: ImageNet pretrain | KL=0.479* | 60 |
| `ft_kl_mlp_best.pt` | Ablation D: MLP head | KL=0.322 | 8 |
| `ft_kl_temp_best.pt` | Ablation D: learnable temperature | KL=0.284 | 60 |

*Higher val KL on these runs is expected since they have weaker initialisation.

Each checkpoint is a dict with keys `epoch`, `model_state`, `config`. Load with:

```python
import torch
from src.models import cifar_resnet18

model = cifar_resnet18()
ckpt = torch.load("outputs/checkpoints/ft_kl_best.pt",
                  map_location="cpu", weights_only=False)
model.load_state_dict(ckpt["model_state"])
model.eval()
```

### Full evaluation results (test set, n=1,999)

| Run | KL | JSD | Cosine | Pearson r | Spearman rho | P@100 | P@200 | P@500 | Top-1 |
|---|---|---|---|---|---|---|---|---|---|
| ft_kl | 0.233 | 0.054 | 0.935 | 0.457 | 0.454 | 0.240 | 0.365 | 0.538 | 0.911 |
| ft_jsd | 0.375 | 0.052 | 0.930 | 0.424 | 0.431 | 0.250 | 0.350 | 0.534 | 0.910 |
| ft_ewkl | 0.233 | 0.054 | 0.935 | 0.457 | 0.451 | 0.230 | 0.350 | 0.526 | 0.912 |
| ft_kl_random | 0.545 | 0.110 | 0.849 | 0.314 | 0.338 | 0.150 | 0.235 | 0.448 | 0.813 |
| ft_kl_imagenet | 0.479 | 0.101 | 0.861 | 0.326 | 0.354 | 0.130 | 0.240 | 0.452 | 0.826 |
| ft_kl_temp | 0.284 | 0.062 | 0.922 | 0.403 | 0.431 | 0.200 | 0.300 | 0.502 | 0.899 |
| ft_kl_mlp | 0.310 | 0.065 | 0.915 | 0.423 | 0.430 | 0.230 | 0.310 | 0.518 | 0.890 |

---

## Key design decisions

**Why CIFAR-adapted ResNet-18?**
Standard torchvision ResNet-18 has a 7x7 stride-2 conv + max-pool for 224x224 inputs. On 32x32 this destroys spatial information before any residual block runs. The CIFAR variant uses 3x3 stride-1 conv, no max-pool, keeping 32x32 through the residual stages.

**Why KL divergence as the baseline?**
KL(p||q) is the principled choice when the target itself is a distribution. For numerical stability, log q is always computed via `F.log_softmax(logits)` -- never from probabilities directly.

**Why two-phase training?**
The 50k hard-label images cannot be treated as soft-label targets (one-hot would suppress the disagreement signal). The clean solution: pretrain the backbone on hard labels first (learns visual features), then fine-tune on soft labels (learns disagreement structure).

**Why linear head over MLP?**
6,000 training images and 11M backbone parameters is already a high param-to-data ratio. An MLP head added 128k more parameters and overfit at epoch 8. The linear head was still improving at epoch 60.

**Why stratified splits?**
Naive random splitting can produce unequal class distributions across splits. Stratification ensures each class appears proportionally (~600/200/200), making per-class metrics reliable and reproducible.

**Why entropy-weighted KL if it didn't outperform plain KL?**
The loss is theoretically motivated by the entropy histogram: 70% of training images have H < 0.5 bits so their weight in plain KL is already near 1, and the interesting 30% tail gets more gradient signal under EWKL. In practice, alpha=1.0 was insufficient to meaningfully separate from plain KL once a strong pretrained backbone was in place -- all three losses converged to similar local optima. The null result is itself informative.

---

## Citation

```
Peterson, J. C., Battleday, R. M., Griffiths, T. L., & Russakovsky, O. (2019).
Human uncertainty makes classification more robust.
Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV).

He, K., Zhang, X., Ren, S., & Sun, J. (2016).
Deep residual learning for image recognition. CVPR.

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017).
Grad-CAM: Visual explanations from deep networks via gradient-based localization. ICCV.
```
