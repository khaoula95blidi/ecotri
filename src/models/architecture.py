"""Définition des architectures (backbones timm pré-entraînés ImageNet).

- Baseline : MobileNetV3-Large (5.5M params, léger, rapide)
- Avancé   : ConvNeXt-Tiny (28M params, CNN "modernisé" inspiré des ViT)
"""

from __future__ import annotations

import timm
import torch.nn as nn

BASELINE = "mobilenetv3_large_100"
ADVANCED = "convnext_tiny"


def build_model(name: str, num_classes: int, pretrained: bool = True, drop_rate: float = 0.2) -> nn.Module:
    return timm.create_model(name, pretrained=pretrained, num_classes=num_classes, drop_rate=drop_rate)


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Gèle / dégèle le backbone ; la tête de classification reste toujours entraînable."""
    for p in model.parameters():
        p.requires_grad = trainable
    for p in model.get_classifier().parameters():
        p.requires_grad = True


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
