"""Video models trained from scratch (Track 1).

Every function takes num_classes and returns a module that maps (B, T=16, C=3, H, W) -> logits (B, num_classes).

early_fusion: frames are fused at the pixel level in the first layer, following the "early fusion" idea of
    Karpathy et al., "Large-scale video classification with convolutional neural networks", CVPR 2014 [3].
    Here the first convolution sees all 16 frames at once (16 x 3 = 48 input channels); the rest is a small
    2D CNN (about 1M parameters), kept small because each fold has only 840 training clips.
"""

import torch.nn as nn


def conv_block(c_in, c_out, kernel=3, stride=1, pool=True):
    layers = [nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2, bias=False),
              nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class EarlyFusion(nn.Module):
    def __init__(self, num_classes=8, n_frames=16, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3 * n_frames, 64, kernel=5, stride=2),  # 112 -> 56 -> 28
            conv_block(64, 128),                               # 28 -> 14
            conv_block(128, 256),                              # 14 -> 7
            conv_block(256, 256, pool=False),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x):                # x: (B, T, C, H, W)
        b, t, c, h, w = x.shape
        x = x.reshape(b, t * c, h, w)    # stack the frames as channels
        return self.classifier(self.features(x))


def early_fusion(num_classes=8):
    return EarlyFusion(num_classes=num_classes)
