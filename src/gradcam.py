"""
gradcam.py
==========
Compulsory Analysis 1 (§6.4): Grad-CAM visualisation on the trained model.

WHAT GRAD-CAM IS
----------------
Grad-CAM (Selvaraju et al., 2017) produces a class-activation heatmap by
combining (i) feature maps from a chosen convolutional layer with (ii)
gradients of a chosen class score with respect to those feature maps.
The heatmap shows which spatial regions of the input most strongly
support the model's prediction for that class.

Algorithm in 4 steps:
    1. Compute y_c = score (logit) for class c.
    2. Backprop to get dy_c/dA^k for each feature map A^k in the chosen layer.
    3. Pool the gradients spatially: alpha_k^c = mean_{i,j} dy_c/dA^k_{ij}.
    4. Weighted sum: L_c = ReLU(sum_k alpha_k^c * A^k).
    The ReLU keeps only positive contributions.

Choice of layer: we hook layer4 (the last residual stage before GAP). At
that point the feature map is 4x4x512 — coarse but semantically rich.
Heatmaps are bilinearly upsampled to 32x32 for overlay.

Choice of class:
- For LOW-disagreement images we visualise the modal class. The model
  should focus on the object.
- For HIGH-disagreement images we visualise the TOP-TWO contested classes
  side-by-side. This is the most informative view: it reveals whether the
  model attends to different image regions for each contested class
  (genuine bimodal evidence) or the same region (the model can't separate them).

USAGE
-----
    python src/gradcam.py --run ft_kl
"""

from __future__ import annotations
import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from data_pipeline import (
    CIFAR10_MEAN, CIFAR10_STD, CIFAR10_CLASSES, NUM_CLASSES,
    shannon_entropy, make_stratified_split, RANDOM_SEED,
)
from models import cifar_resnet18

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
FIG_DIR  = PROJECT_ROOT / "outputs" / "figures"


# =============================================================
# Grad-CAM core
# =============================================================
class GradCAM:
    """
    Forward hook captures activations at `target_layer`.
    Backward hook captures gradients flowing into the same layer.

    Use as a context manager so the hooks are removed at exit:
        with GradCAM(model, model.layer4) as gc:
            heatmap = gc(image_tensor, target_class)
    """
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._fwd_handle = None
        self._bwd_handle = None

    def _save_activation(self, module, inp, out):
        # `out` is the layer's forward output: (B, C, H, W)
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        # `grad_out` is a tuple; grad_out[0] is dL/d(layer_output): (B, C, H, W)
        self.gradients = grad_out[0].detach()

    def __enter__(self):
        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradient)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._fwd_handle is not None:
            self._fwd_handle.remove()
        if self._bwd_handle is not None:
            self._bwd_handle.remove()

    def __call__(self, image: torch.Tensor, target_class: int) -> np.ndarray:
        """
        Args:
            image: (1, 3, 32, 32) preprocessed input tensor.
            target_class: int class index in [0, 9].
        Returns:
            heatmap: (32, 32) float numpy array in [0, 1] (after normalisation).
        """
        self.model.zero_grad()
        # Forward pass: get logits (we want gradients of logit, not softmax)
        logits = self.model(image, return_logits=True)  # (1, 10)
        score  = logits[0, target_class]
        # Backward pass: gradient of score w.r.t. layer4 activations
        score.backward(retain_graph=False)

        # alpha_k^c = mean over spatial dims of gradients
        # gradients shape: (1, C, H, W) where C=512, H=W=4 for layer4
        alphas = self.gradients.mean(dim=(2, 3), keepdim=True)        # (1, C, 1, 1)
        weighted = (alphas * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(weighted)                                            # zero-out negative
        # Upsample bilinearly to input resolution (32x32)
        cam = F.interpolate(cam, size=(32, 32), mode="bilinear",
                             align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        # Normalise to [0, 1] for visualisation
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam


# =============================================================
# Helpers
# =============================================================
def select_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model_for_run(run_name: str, head: str = "linear",
                       head_hidden: int = 256,
                       learnable_temperature: bool = False) -> torch.nn.Module:
    model = cifar_resnet18(head=head, head_hidden=head_hidden,
                           learnable_temperature=learnable_temperature)
    ckpt = torch.load(CKPT_DIR / f"{run_name}_best.pt",
                      map_location="cpu", weights_only=False)
    state = ckpt["model_state"] if "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    return model


def preprocess_image(img_uint8: np.ndarray) -> torch.Tensor:
    """uint8 (H,W,3) -> normalised float tensor (1, 3, H, W)"""
    t = torch.from_numpy(img_uint8).permute(2, 0, 1).float() / 255.0
    t = T.Normalize(CIFAR10_MEAN, CIFAR10_STD)(t)
    return t.unsqueeze(0)


def overlay_heatmap(img_uint8: np.ndarray, cam: np.ndarray, alpha: float = 0.45):
    """Compose an RGB overlay of the heatmap on the original image."""
    cmap = plt.get_cmap("jet")
    cam_rgb = cmap(cam)[..., :3]   # (32, 32, 3) in [0, 1]
    img_f = img_uint8.astype(np.float32) / 255.0
    overlay = (1 - alpha) * img_f + alpha * cam_rgb
    return np.clip(overlay, 0, 1)


# =============================================================
# Figure builder
# =============================================================
def make_gradcam_figure(run_name: str, save_path: Path, n_low: int = 3, n_high: int = 3):
    """
    Build the required Grad-CAM figure with two distinct sections:
      - top: 3 LOW-entropy examples, single CAM each (for the modal class)
      - bottom: 3 HIGH-entropy examples, with TWO CAMs each (top-2 contested classes)
    """
    print(f"[gradcam] === run={run_name} ===")
    device = select_device()
    print(f"[gradcam] device: {device}")

    # Load model
    model = load_model_for_run(run_name).to(device).eval()
    target_layer = model.layer4
    print(f"[gradcam] hooked target layer: layer4 "
          f"(output 4x4x512 — last conv stage before GAP)")

    # Load test images and human labels
    cifar = torchvision.datasets.CIFAR10(
        root=str(PROJECT_ROOT / "data" / "cifar10"),
        train=False, download=True,
    )
    images_uint8 = cifar.data
    soft = np.load(PROJECT_ROOT / "data" / "cifar10h-probs.npy")
    _, _, test_idx = make_stratified_split(soft, seed=RANDOM_SEED)
    H_true = np.clip(shannon_entropy(soft), 0, None)   # clamp tiny negatives to 0

    # Pick low and high entropy images FROM the test split (so we don't
    # accidentally use a training-set image)
    test_set = set(test_idx.tolist())
    test_idx_array = np.array(sorted(test_set))
    H_test = H_true[test_idx_array]

    rng = np.random.default_rng(0)
    low_pool  = test_idx_array[np.argsort(H_test)[:max(50, len(test_idx_array) // 30)]]
    high_pool = test_idx_array[np.argsort(H_test)[-max(50, len(test_idx_array) // 30):]]
    low_pick  = rng.choice(low_pool,  size=n_low,  replace=False)
    high_pick = rng.choice(high_pool, size=n_high, replace=False)

    # Build figure: outer 2x1 grid (top vs bottom section).
    # Bottom section is taller because it has two rows (CAM row + bar-chart row).
    fig = plt.figure(figsize=(2.6 * n_high * 3, 11))
    gs_outer = gridspec.GridSpec(
        2, 1, hspace=0.18,
        height_ratios=[0.85, 1.45],
    )

    # ---------- TOP SECTION: low-entropy ----------
    # Two rows (image + CAM), n_low columns. Centred horizontally relative
    # to the bottom section's wider width.
    gs_top = gridspec.GridSpecFromSubplotSpec(
        2, n_low * 3, subplot_spec=gs_outer[0], hspace=0.30, wspace=0.30,
        height_ratios=[1.0, 1.0],
    )
    with GradCAM(model, target_layer) as gc:
        for i, idx in enumerate(low_pick):
            img = images_uint8[idx]
            x = preprocess_image(img).to(device)

            # Predict
            with torch.no_grad():
                p_q = F.softmax(model(x, return_logits=True), dim=-1)
            modal_pred = int(p_q.argmax().item())
            modal_true = int(soft[idx].argmax())
            top_class  = modal_true   # for low-H, just visualise modal target

            cam = gc(x, top_class)
            ovr = overlay_heatmap(img, cam)

            # Each low-H example occupies 3 columns; centre the image+CAM
            # on the middle column of that block so the bottom section's
            # 3-cell-per-example layout aligns visually.
            base = i * 3 + 1   # middle column of this image's block
            ax_img = fig.add_subplot(gs_top[0, base])
            ax_img.imshow(img); ax_img.set_xticks([]); ax_img.set_yticks([])
            ax_img.set_title(
                f"low-H | idx={idx} | H={H_true[idx]:.2f}\n"
                f"true: {CIFAR10_CLASSES[modal_true]} (p={soft[idx,modal_true]:.2f})\n"
                f"pred: {CIFAR10_CLASSES[modal_pred]} (q={p_q[0,modal_pred].item():.2f})",
                fontsize=8.5, color="#2e7d32",
            )

            ax_cam = fig.add_subplot(gs_top[1, base])
            ax_cam.imshow(ovr); ax_cam.set_xticks([]); ax_cam.set_yticks([])
            ax_cam.set_title(f"Grad-CAM for class '{CIFAR10_CLASSES[top_class]}'",
                              fontsize=8.5)

    # ---------- BOTTOM SECTION: high-entropy with top-2 contested CAMs ----------
    # For each high-H example: 3 columns wide.
    #   Column 1: original image with title (now occupies a full 3-col block top row)
    #   Below: full-width bar chart of distributions (spans 3 columns)
    # We use a 3-row layout: image row | two CAM row | bar chart row.
    # Wider wspace prevents title overlap.
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        3, n_high * 3, subplot_spec=gs_outer[1], hspace=0.55, wspace=0.45,
        height_ratios=[1.0, 1.0, 0.85],
    )
    with GradCAM(model, target_layer) as gc:
        for i, idx in enumerate(high_pick):
            img = images_uint8[idx]
            x = preprocess_image(img).to(device)

            with torch.no_grad():
                p_q = F.softmax(model(x, return_logits=True), dim=-1).squeeze().cpu().numpy()
            # Top-2 classes by *true* annotator distribution (the contested pair)
            top2 = np.argsort(soft[idx])[::-1][:2]
            cA, cB = int(top2[0]), int(top2[1])

            cam_A = gc(x, cA)
            cam_B = gc(x, cB)
            ovr_A = overlay_heatmap(img, cam_A)
            ovr_B = overlay_heatmap(img, cam_B)

            base_col = i * 3
            # Row 0: original image, in the MIDDLE column of the 3-col block.
            # This keeps the title text contained within one column and prevents
            # spillover into adjacent CAMs.
            ax_img = fig.add_subplot(gs_bot[0, base_col + 1])
            ax_img.imshow(img); ax_img.set_xticks([]); ax_img.set_yticks([])
            ax_img.set_title(
                f"high-H | idx={idx} | H={H_true[idx]:.2f}\n"
                f"contested:\n"
                f"{CIFAR10_CLASSES[cA]} ({soft[idx,cA]:.2f}) "
                f"vs {CIFAR10_CLASSES[cB]} ({soft[idx,cB]:.2f})",
                fontsize=8.5, color="#c62828",
            )

            # Row 1: the two CAMs, one per side
            ax_a = fig.add_subplot(gs_bot[1, base_col])
            ax_a.imshow(ovr_A); ax_a.set_xticks([]); ax_a.set_yticks([])
            ax_a.set_title(f"CAM '{CIFAR10_CLASSES[cA]}'\nq={p_q[cA]:.2f}",
                           fontsize=8.5)

            ax_b = fig.add_subplot(gs_bot[1, base_col + 2])
            ax_b.imshow(ovr_B); ax_b.set_xticks([]); ax_b.set_yticks([])
            ax_b.set_title(f"CAM '{CIFAR10_CLASSES[cB]}'\nq={p_q[cB]:.2f}",
                           fontsize=8.5)

            # Row 2: distribution bar chart spans the full 3-col block
            ax_p = fig.add_subplot(gs_bot[2, base_col:base_col + 3])
            x_pos = np.arange(NUM_CLASSES)
            w = 0.4
            ax_p.bar(x_pos - w/2, soft[idx], w, color="black", label="true p")
            ax_p.bar(x_pos + w/2, p_q,       w, color="#3b6fb5", label="pred q")
            ax_p.set_xticks(x_pos)
            ax_p.set_xticklabels([c[:3] for c in CIFAR10_CLASSES],
                                 rotation=90, fontsize=6.5)
            ax_p.set_ylim(0, 1)
            ax_p.set_yticks([0, 0.5, 1])
            ax_p.tick_params(axis="y", labelsize=7)
            ax_p.legend(fontsize=7, frameon=False, loc="upper right")
            for spine in ("top", "right"):
                ax_p.spines[spine].set_visible(False)

    fig.suptitle(
        f"Grad-CAM analysis — {run_name}\n"
        "Top section: 3 low-disagreement images, CAM for the modal class.   "
        "Bottom section: 3 high-disagreement images, CAM for the top-2 contested classes.",
        fontweight="bold", fontsize=11.5, y=0.995,
    )
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {save_path.name}")


# =============================================================
# Main
# =============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="ft_kl")
    parser.add_argument("--n_low",  type=int, default=3)
    parser.add_argument("--n_high", type=int, default=3)
    args = parser.parse_args()

    out = FIG_DIR / f"15_gradcam_{args.run}.png"
    make_gradcam_figure(args.run, out, n_low=args.n_low, n_high=args.n_high)


if __name__ == "__main__":
    main()
