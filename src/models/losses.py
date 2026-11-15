"""Fonctions de perte pour données déséquilibrées.

FocalLoss (Lin et al., 2017) : FL = -alpha_c * (1 - p_c)^gamma * log(p_c)
Compatible avec des cibles "soft" (one-hot mélangées par MixUp/CutMix).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", alpha if alpha is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes = logits.size(1)
        if target.dim() == 1:  # indices -> one-hot
            target = F.one_hot(target, num_classes).float()
        log_p = F.log_softmax(logits, dim=1)
        p = log_p.exp()
        loss = -target * (1 - p) ** self.gamma * log_p
        if self.alpha is not None:
            loss = loss * self.alpha.view(1, -1)
        return loss.sum(dim=1).mean()


def compute_class_weights(counts: list[int]) -> torch.Tensor:
    """Poids inverses à la fréquence, normalisés pour avoir une moyenne de 1."""
    c = torch.tensor(counts, dtype=torch.float32)
    w = c.sum() / (len(c) * c)
    return w / w.mean()


def build_criterion(name: str, class_weights: torch.Tensor | None, gamma: float, label_smoothing: float):
    if name == "focal":
        return FocalLoss(gamma=gamma, alpha=class_weights)
    if name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    if name == "ce":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    raise ValueError(f"Loss inconnue : {name}")
