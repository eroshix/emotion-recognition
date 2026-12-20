"""Video models trained from scratch (Track 1).

Every function takes num_classes and returns a module that maps (B, T=16, C=3, H, W) -> logits (B, num_classes).
All four follow the from-scratch baselines listed in the proposal (step 1). They are kept small (about 1M
parameters each) because each fold has only 840 training clips.

early_fusion : frames fused at the pixel level in the first layer (Karpathy et al., CVPR 2014 [3]).
               The first convolution sees all 16 frames at once (16 x 3 = 48 input channels).
late_fusion  : two single-frame towers with shared weights on the first and the last frame, merged in the
               fully connected layer (Karpathy et al. [3]: towers on frames far apart, fused late).
c3d_small    : 3D CNN with 3x3x3 convolutions over space and time (in the spirit of C3D, used for video
               emotion recognition by Fan et al., ICMI 2016 [4]).
cnn_lstm     : a small 2D CNN applied to every frame, followed by an LSTM over the 16 frame features
               (CNN-RNN, also used by Fan et al. [4]).
"""

import torch
import torch.nn as nn


def conv_block(c_in, c_out, kernel=3, stride=1, pool=True):
    layers = [nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2, bias=False),
              nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


def frame_cnn(c_in=3):
    """Small 2D CNN for one image: (N, c_in, 112, 112) -> (N, 256)."""
    return nn.Sequential(
        conv_block(c_in, 64, kernel=5, stride=2),  # 112 -> 56 -> 28
        conv_block(64, 128),                       # 28 -> 14
        conv_block(128, 256),                      # 14 -> 7
        conv_block(256, 256, pool=False),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )


class EarlyFusion(nn.Module):
    # kept exactly as in the first runs (same layers and parameter names) so results stay reproducible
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


class LateFusion(nn.Module):
    def __init__(self, num_classes=8, dropout=0.5):
        super().__init__()
        self.tower = frame_cnn(c_in=3)   # shared by both frames
        self.classifier = nn.Sequential(nn.Linear(2 * 256, 256), nn.ReLU(inplace=True),
                                        nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x):                # x: (B, T, C, H, W)
        first, last = self.tower(x[:, 0]), self.tower(x[:, -1])
        return self.classifier(torch.cat([first, last], dim=1))


def conv3d_block(c_in, c_out, pool):
    return nn.Sequential(nn.Conv3d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out),
                         nn.ReLU(inplace=True), nn.MaxPool3d(pool))


class C3DSmall(nn.Module):
    def __init__(self, num_classes=8, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            conv3d_block(3, 32, pool=(1, 2, 2)),    # T16 x 56 x 56 (keep time early, as in C3D)
            conv3d_block(32, 64, pool=(2, 2, 2)),   # T8  x 28 x 28
            conv3d_block(64, 128, pool=(2, 2, 2)),  # T4  x 14 x 14
            conv3d_block(128, 256, pool=(2, 2, 2)), # T2  x 7 x 7
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x):                        # x: (B, T, C, H, W)
        x = x.permute(0, 2, 1, 3, 4)             # -> (B, C, T, H, W) for Conv3d
        return self.classifier(self.features(x))


class CNNLSTM(nn.Module):
    def __init__(self, num_classes=8, hidden=128, dropout=0.5):
        super().__init__()
        self.cnn = frame_cnn(c_in=3)
        self.lstm = nn.LSTM(256, hidden, batch_first=True)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x):                        # x: (B, T, C, H, W)
        b, t = x.shape[:2]
        feats = self.cnn(x.flatten(0, 1)).view(b, t, -1)  # every frame through the same CNN
        _, (h, _) = self.lstm(feats)                       # last hidden state summarizes the clip
        return self.classifier(h[-1])


def early_fusion(num_classes=8):
    return EarlyFusion(num_classes=num_classes)


def late_fusion(num_classes=8):
    return LateFusion(num_classes=num_classes)


def c3d_small(num_classes=8):
    return C3DSmall(num_classes=num_classes)


def cnn_lstm(num_classes=8):
    return CNNLSTM(num_classes=num_classes)