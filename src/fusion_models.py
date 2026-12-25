"""Audio-visual feature fusion model."""

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class AVResNet18Fusion(nn.Module):
    """Feature-level audio-visual fusion using two ImageNet-pretrained ResNet-18 encoders."""

    def __init__(self, num_classes=8, pretrained=True, dropout=0.4):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None

        v_net = resnet18(weights=weights)
        v_dim = v_net.fc.in_features
        v_net.fc = nn.Identity()
        self.video_backbone = v_net

        a_net = resnet18(weights=weights)
        a_dim = a_net.fc.in_features
        a_net.fc = nn.Identity()
        self.audio_backbone = a_net

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(v_dim + a_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        frames, spec = x
        b, t, c, h, w = frames.shape
        v_feat = self.video_backbone(frames.reshape(b * t, c, h, w))
        v_feat = v_feat.reshape(b, t, -1).mean(dim=1)
        a_feat = self.audio_backbone(spec)
        fused = torch.cat([v_feat, a_feat], dim=1)
        return self.classifier(fused)


def av_resnet18_fusion(num_classes=8, pretrained=True, dropout=0.4):
    return AVResNet18Fusion(num_classes=num_classes, pretrained=pretrained, dropout=dropout)