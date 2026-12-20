"""Supervised baselines (spec page 3): ResNet-18 image classifier and ResNet-34 U-Net.

YOLOv8n lives in ``models/yolo.py`` because it uses the Ultralytics trainer.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models as tvm


def resnet18_classifier(pretrained: bool = True) -> nn.Module:
    weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = tvm.resnet18(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


class _Up(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], 1))


class ResNetUNet(nn.Module):
    """U-Net decoder on a torchvision ResNet-34 encoder. Outputs one logit map at input size."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = tvm.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        enc = tvm.resnet34(weights=weights)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)  # /2, 64
        self.pool = enc.maxpool
        self.l1, self.l2, self.l3, self.l4 = enc.layer1, enc.layer2, enc.layer3, enc.layer4
        self.u4 = _Up(512, 256, 256)
        self.u3 = _Up(256, 128, 128)
        self.u2 = _Up(128, 64, 64)
        self.u1 = _Up(64, 64, 32)
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        size = x.shape[-2:]
        s0 = self.stem(x)
        e1 = self.l1(self.pool(s0))
        e2 = self.l2(e1)
        e3 = self.l3(e2)
        e4 = self.l4(e3)
        d = self.u4(e4, e3)
        d = self.u3(d, e2)
        d = self.u2(d, e1)
        d = self.u1(d, s0)
        return F.interpolate(self.head(d), size=size, mode="bilinear", align_corners=False)


def weighted_bce(logits, target, pos_weight: float, valid=None):
    pw = torch.tensor(pos_weight, device=logits.device)
    loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw, reduction="none")
    if valid is None:
        return loss.mean()
    v = valid.float()
    return (loss * v).sum() / v.sum().clamp(min=1)


def dice_loss(logits, target, valid=None, eps: float = 1.0):
    p = torch.sigmoid(logits)
    if valid is not None:
        p, target = p * valid, target * valid
    inter = (p * target).sum(dim=(1, 2, 3))
    denom = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (1 - (2 * inter + eps) / (denom + eps)).mean()


def unet_loss(logits, target, pos_weight: float, valid=None):
    """0.5 weighted BCE + 0.5 Dice over valid (unpadded) pixels."""
    return 0.5 * weighted_bce(logits, target, pos_weight, valid) + 0.5 * dice_loss(
        logits, target, valid
    )
