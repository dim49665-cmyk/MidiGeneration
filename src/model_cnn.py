"""Модель 1: MoodCNN — ResNet50 + 64-мерный эмбеддинг настроения + две головы.

Автор: Дмитрий Кузнецов (dim49665-cmyk)
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class MoodCNN(nn.Module):
    """
    Backbone: ResNet50 (ImageNet) без последнего FC  -> (B, 2048)
    Neck:     2048 -> 512 -> embedding_dim           -> эмбеддинг настроения
    Головы:   эмоции ArtEmis (9 классов) и укрупнённое настроение (6 классов)
    """

    def __init__(self, num_emotions: int = 9, num_moods: int = 6, embedding_dim: int = 64,
                 dropout: float = 0.5, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = models.resnet50(weights=weights)
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])

        self.neck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2048, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
        )
        self.emotion_head = nn.Linear(embedding_dim, num_emotions)
        self.mood_head = nn.Linear(embedding_dim, num_moods)

    def forward(self, x: torch.Tensor):
        embedding = self.neck(self.feature_extractor(x))
        return self.emotion_head(embedding), self.mood_head(embedding), embedding

    # --- управление заморозкой backbone (двухфазное обучение) ---
    def freeze_backbone(self) -> None:
        for p in self.feature_extractor.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for p in self.feature_extractor.parameters():
            p.requires_grad = True

    def backbone_frozen(self) -> bool:
        return not any(p.requires_grad for p in self.feature_extractor.parameters())

    def train(self, mode: bool = True):
        """Пока backbone заморожен, держим его BatchNorm в eval-режиме,
        чтобы не портить статистики ImageNet на маленьких батчах."""
        super().train(mode)
        if mode and self.backbone_frozen():
            self.feature_extractor.eval()
        return self


def load_mood_cnn(checkpoint_path: str, device: torch.device) -> tuple[MoodCNN, dict]:
    """Загружает модель из чекпойнта, сохранённого train_cnn.py."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = MoodCNN(
        num_emotions=len(ckpt["emotion_classes"]),
        num_moods=len(ckpt["mood_classes"]),
        embedding_dim=ckpt["config"]["embedding_dim"],
        dropout=ckpt["config"]["dropout"],
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt
