"""Audio-only emotion recognition models for RAVDESS log-mel spectrograms.

Models (matching train.py's `module:function` convention):
  audio_cnn      : 4-block 2D CNN trained from scratch; input (B, 1, 128, 251) -> (B, 8)
  audio_resnet18 : ImageNet-pretrained ResNet-18 (torchvision); input (B, 3, 128, 251) -> (B, 8)

Both expose `extract_features(x)` and `feature_dim` for downstream audio-visual fusion.
"""

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class AudioCNN(nn.Module):
    """Lightweight 4-block 2D CNN for 1-channel log-mel spectrograms."""

    def __init__(self, num_classes=8, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.feature_dim = 256
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, num_classes),
        )

    def extract_features(self, x):
        return torch.flatten(self.features(x), 1)

    def forward(self, x):
        return self.classifier(self.extract_features(x))


class AudioResNet18(nn.Module):
    """ImageNet-pretrained ResNet-18 adapted for 3-channel log-mel spectrograms."""

    def __init__(self, num_classes=8, pretrained=True, dropout=0.3):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        self.feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, num_classes),
        )

    def extract_features(self, x):
        return self.backbone(x)

    def forward(self, x):
        return self.classifier(self.extract_features(x))


def audio_cnn(num_classes=8, dropout=0.3):
    return AudioCNN(num_classes=num_classes, dropout=dropout)


def audio_resnet18(num_classes=8, pretrained=True, dropout=0.3):
    return AudioResNet18(num_classes=num_classes, pretrained=pretrained, dropout=dropout)