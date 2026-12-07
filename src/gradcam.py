"""Grad-CAM (Selvaraju et al., 2017): shows which leaf regions drove a prediction."""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inputs, output):
        self.activations = output
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad):
        self.gradients = grad

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        """Return a [H, W] heatmap in 0..1 for one image tensor [1, 3, H, W]."""
        self.model.eval()
        x = x.clone().requires_grad_(True)
        with torch.enable_grad():
            logits = self.model(x)
            if class_idx is None:
                class_idx = int(logits.argmax(1))
            self.model.zero_grad(set_to_none=True)
            logits[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)          # GAP of gradients
        cam = F.relu((weights * self.activations).sum(1, keepdim=True))   # weighted sum of maps
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        cam -= cam.min()
        return cam / cam.max() if cam.max() > 1e-8 else cam


def render_heatmaps(image: Image.Image, cam: np.ndarray, alpha: float = 0.45):
    """Return (original, heatmap, overlay) as RGB numpy arrays at the CAM's size."""
    h, w = cam.shape
    original = np.asarray(image.convert("RGB").resize((w, h)))
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(original * (1 - alpha) + heat * alpha)
    return original, heat, overlay
