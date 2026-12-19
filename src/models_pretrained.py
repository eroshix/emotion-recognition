"""Hat 2: Pretrained video modelleri (ResNet18-2D+Temporal ve R(2+1)D-18).

Ortak sozlesme:
- Girdi:  (B, 16, 3, H, W) float tensor
- Cikti:  (B, 8) logit tensor
"""

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18


def get_norm_stats(model_name: str) -> dict:
    """RavdessFrames(..., mean=..., std=..., size=...) icin hazir ayarlar."""
    if model_name == "resnet18":
        t = ResNet18_Weights.DEFAULT.transforms()
        mean = list(getattr(t, "mean", (0.485, 0.456, 0.406)))
        std = list(getattr(t, "std", (0.229, 0.224, 0.225)))
        return {"mean": mean, "std": std, "default_size": 224}

    if model_name == "r2plus1d_18":
        t = R2Plus1D_18_Weights.DEFAULT.transforms()
        mean = list(getattr(t, "mean", (0.43216, 0.394666, 0.37645)))
        std = list(getattr(t, "std", (0.22803, 0.22145, 0.216989)))
        return {"mean": mean, "std": std, "default_size": 112}

    raise ValueError(f"Desteklenmeyen model_name: {model_name}")


def _apply_freeze(backbone: nn.Module, freeze_mode: str) -> None:
    """Omurga katmanlarinin dondurulma stratejisini uygular."""
    if freeze_mode == "none":
        return

    if freeze_mode in ("all", "partial"):
        for param in backbone.parameters():
            param.requires_grad = False
        if freeze_mode == "partial" and hasattr(backbone, "layer4"):
            for param in backbone.layer4.parameters():
                param.requires_grad = True
        return

    raise ValueError("freeze_mode 'none', 'partial' veya 'all' olmalidir.")


class PretrainedResNetVideo(nn.Module):
    """ImageNet-pretrained ResNet18 + zamansal birlestirme (mean pooling veya BiGRU)."""

    def __init__(
        self,
        num_classes: int = 8,
        pretrained: bool = True,
        temporal: str = "mean",
        gru_hidden: int = 256,
        dropout: float = 0.5,
        freeze_mode: str = "partial",
    ):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        feat_dim = backbone.fc.in_features  # 512
        backbone.fc = nn.Identity()

        _apply_freeze(backbone, freeze_mode)
        self.backbone = backbone
        self.temporal = temporal

        if temporal == "mean":
            head_in = feat_dim
            self.temporal_net = None
        elif temporal == "gru":
            self.temporal_net = nn.GRU(
                input_size=feat_dim,
                hidden_size=gru_hidden,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            head_in = gru_hidden * 2
        else:
            raise ValueError("temporal 'mean' veya 'gru' olmalidir.")

        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(head_in, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C, H, W)
        b, t, c, h, w = x.shape
        x = x.reshape(b * t, c, h, w)
        feats = self.backbone(x)          # (B*T, 512)
        feats = feats.reshape(b, t, -1)   # (B, T, 512)

        if self.temporal == "gru":
            feats, _ = self.temporal_net(feats)  # (B, T, 2*gru_hidden)

        pooled = feats.mean(dim=1)        # (B, head_in)
        return self.head(pooled)          # (B, num_classes)


class PretrainedR2Plus1D(nn.Module):
    """Kinetics-400-pretrained R(2+1)D-18 video modeli."""

    def __init__(
        self,
        num_classes: int = 8,
        pretrained: bool = True,
        dropout: float = 0.5,
        freeze_mode: str = "partial",
    ):
        super().__init__()
        weights = R2Plus1D_18_Weights.DEFAULT if pretrained else None
        backbone = r2plus1d_18(weights=weights)
        feat_dim = backbone.fc.in_features  # 512
        backbone.fc = nn.Identity()

        _apply_freeze(backbone, freeze_mode)
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C, H, W) -> (B, C, T, H, W)
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        feats = self.backbone(x)          # (B, 512)
        return self.head(feats)           # (B, num_classes)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(toplam_parametre, egitilebilir_parametre) dondurur."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

# Functions for train.py CLI interface
def resnet18_mean(num_classes: int = 8) -> nn.Module:
    return PretrainedResNetVideo(
        num_classes=num_classes, pretrained=True, temporal="mean", freeze_mode="partial"
    )


def resnet18_mean_full(num_classes: int = 8) -> nn.Module:
    return PretrainedResNetVideo(
        num_classes=num_classes, pretrained=True, temporal="mean", freeze_mode="none"
    )


def resnet18_gru(num_classes: int = 8) -> nn.Module:
    return PretrainedResNetVideo(
        num_classes=num_classes, pretrained=True, temporal="gru", freeze_mode="partial"
    )


def r2plus1d18_partial(num_classes: int = 8) -> nn.Module:
    return PretrainedR2Plus1D(
        num_classes=num_classes, pretrained=True, freeze_mode="partial"
    )


def r2plus1d18_full(num_classes: int = 8) -> nn.Module:
    return PretrainedR2Plus1D(
        num_classes=num_classes, pretrained=True, freeze_mode="none"
    )

if __name__ == "__main__":
    print("ResNet18 norm:", get_norm_stats("resnet18"))
    print("R(2+1)D norm:", get_norm_stats("r2plus1d_18"))

    x_224 = torch.randn(2, 16, 3, 224, 224)
    x_112 = torch.randn(2, 16, 3, 112, 112)

    tests = [
        ("ResNet18 + Mean (224)", PretrainedResNetVideo(pretrained=False, temporal="mean", freeze_mode="partial"), x_224),
        ("ResNet18 + BiGRU (224)", PretrainedResNetVideo(pretrained=False, temporal="gru", freeze_mode="partial"), x_224),
        ("R(2+1)D-18 (112)", PretrainedR2Plus1D(pretrained=False, freeze_mode="partial"), x_112),
        ("R(2+1)D-18 (224)", PretrainedR2Plus1D(pretrained=False, freeze_mode="none"), x_224),
    ]

    for name, model, dummy in tests:
        model.eval()
        with torch.no_grad():
            out = model(dummy)
        total, trainable = count_parameters(model)
        assert out.shape == (2, 8), f"Beklenmeyen cikti sekli: {out.shape}"
        print(f"{name:24s} | out={tuple(out.shape)} | params={total:,} (trainable={trainable:,})")