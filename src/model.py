"""Transfer-learning model, confidence calibration and out-of-distribution statistics."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

SUPPORTED = ("efficientnet_b0", "efficientnet_b2", "mobilenet_v3_large", "mobilenet_v3_small", "resnet50")


class PlantNet(nn.Module):
    """Pretrained CNN backbone + new classification head.

    features -> global pool -> embed -> head
    `features` ends in the last convolutional block, which Grad-CAM hooks into.
    """

    def __init__(self, model_name: str, num_classes: int, pretrained: bool = True, dropout: float = config.DROPOUT):
        super().__init__()
        if model_name not in SUPPORTED:
            raise ValueError(f"model_name must be one of {SUPPORTED}")
        weights = "DEFAULT" if pretrained else None
        base = getattr(models, model_name)(weights=weights)

        if model_name.startswith("efficientnet"):
            self.features, embed, dim = base.features, nn.Identity(), base.classifier[1].in_features
        elif model_name.startswith("mobilenet"):
            # keep the pretrained Linear+Hardswish as the embedding layer
            self.features, embed, dim = base.features, nn.Sequential(base.classifier[0], base.classifier[1]), base.classifier[0].out_features
        else:  # resnet
            self.features = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool,
                                          base.layer1, base.layer2, base.layer3, base.layer4)
            embed, dim = nn.Identity(), base.fc.in_features

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.embed = embed
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, num_classes))
        self.model_name = model_name
        self.feature_dim = dim

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.features[-1]

    def backbone_parameters(self):
        return list(self.features.parameters()) + list(self.embed.parameters())

    def freeze_backbone(self, frozen: bool = True):
        for p in self.backbone_parameters():
            p.requires_grad = not frozen

    def forward(self, x, return_features: bool = False):
        f = self.embed(torch.flatten(self.pool(self.features(x)), 1))
        logits = self.head(f)
        return (logits, f) if return_features else logits


# ---------------------------------------------------------------- checkpoint I/O
def save_checkpoint(model: PlantNet, class_names: list[str], path: Path, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_name": model.model_name,
        "class_names": class_names,
        "image_size": config.IMAGE_SIZE,
        "state_dict": model.state_dict(),
        **extra,
    }, path)


def load_checkpoint(path: Path, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = PlantNet(ckpt["model_name"], len(ckpt["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


# ---------------------------------------------------------------- inference helpers
@torch.no_grad()
def collect_outputs(model: PlantNet, loader, device, max_batches: int | None = None):
    """Return logits, L2-normalised features and labels for a whole loader."""
    model.eval()
    all_logits, all_feats, all_y = [], [], []
    for b, (x, y) in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        logits, feats = model(x.to(device), return_features=True)
        all_logits.append(logits.float().cpu())
        all_feats.append(F.normalize(feats.float(), dim=1).cpu())
        all_y.append(y)
    return torch.cat(all_logits), torch.cat(all_feats), torch.cat(all_y)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Temperature scaling (Guo et al., 2017) so confidence scores match real accuracy."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.05, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp().clamp(0.05, 20.0))


def energy_score(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Higher energy = less like the training data (Liu et al., 2020)."""
    return -temperature * torch.logsumexp(logits / temperature, dim=1)


def feature_distance(feats: torch.Tensor, class_means: torch.Tensor) -> torch.Tensor:
    """1 - cosine similarity to the closest class centroid (0 = typical, 2 = opposite)."""
    return 1.0 - (feats @ class_means.T).max(dim=1).values


def fit_ood_stats(train_feats, train_y, val_logits, val_feats, num_classes: int, temperature: float) -> dict:
    """Class centroids from training features; thresholds from validation percentiles."""
    means = torch.zeros(num_classes, train_feats.shape[1])
    for c in range(num_classes):
        sel = train_feats[train_y == c]
        if len(sel):
            means[c] = F.normalize(sel.mean(0), dim=0)
    val_dist = feature_distance(val_feats, means).numpy()
    val_energy = energy_score(val_logits, temperature).numpy()
    return {
        "class_means": means,
        "feature_threshold": float(np.percentile(val_dist, config.OOD_FEATURE_PERCENTILE)),
        "energy_threshold": float(np.percentile(val_energy, config.OOD_ENERGY_PERCENTILE)),
    }
