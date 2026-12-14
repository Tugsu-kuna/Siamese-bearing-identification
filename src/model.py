"""
src/model.py
Neural network architectures and loss functions for Siamese Bearing Identification.

Specification:
  - BearingEncoder:
      Three 3x3 convolutional blocks (16, 32, 64 channels) with BatchNorm, ReLU, and 2x2 MaxPool,
      followed by Global Average Pooling, a Linear(64, 32) projection, and L2 normalization
      yielding a unit-length 32-number embedding.
  - SiameseNetwork:
      Calls the shared BearingEncoder twice with shared weights on twin inputs.
  - ContrastiveLoss:
      L(e1, e2, y) = 0.5 * y * D^2 + 0.5 * (1 - y) * max(0, margin - D)^2
      where margin = 1.0, attracting matching pairs (y=1) and separating others (y=0).
  - BaselineClassifier:
      Same encoder backbone with a 3-class Linear(32, 3) output head trained with Cross-Entropy loss.
"""

import sys
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass


class BearingEncoder(nn.Module):
    """Convolutional encoder mapping (B, 1, 128, 128) STFT maps to unit-length 32-D embeddings."""

    def __init__(self, in_channels: int = 1, embedding_dim: int = 32):
        super().__init__()
        self.embedding_dim = embedding_dim

        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 8))
        self.fc = nn.Linear(64 * 8, embedding_dim)

    def forward(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        out = self.block1(x)
        out = self.block2(out)
        out = self.block3(out)
        out = self.gap(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        if normalize:
            out = F.normalize(out, p=2, dim=1)
        return out


class SiameseNetwork(nn.Module):
    """Siamese twin network sharing a single BearingEncoder across both input branches."""

    def __init__(self, encoder: Optional[BearingEncoder] = None, embedding_dim: int = 32):
        super().__init__()
        self.encoder = encoder if encoder is not None else BearingEncoder(embedding_dim=embedding_dim)

    def forward_one(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, normalize=True)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.forward_one(x1), self.forward_one(x2)


class ContrastiveLoss(nn.Module):
    """Contrastive loss attracting matching pairs (y=1) and separating non-matching pairs with margin."""

    def __init__(self, margin: float = 1.0, reduction: str = "mean"):
        super().__init__()
        self.margin = margin
        self.reduction = reduction

    def forward(self, emb1: torch.Tensor, emb2: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.view(-1).float()
        dist = F.pairwise_distance(emb1, emb2, p=2)
        pos_loss = target * dist.pow(2)
        neg_loss = (1.0 - target) * F.relu(self.margin - dist).pow(2)
        loss = 0.5 * (pos_loss + neg_loss)

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class BaselineClassifier(nn.Module):
    """Equal-budget baseline: identical BearingEncoder backbone with a 3-class linear classifier."""

    def __init__(
        self,
        encoder: Optional[BearingEncoder] = None,
        num_classes: int = 3,
        embedding_dim: int = 32,
    ):
        super().__init__()
        self.encoder = encoder if encoder is not None else BearingEncoder(embedding_dim=embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.encoder(x, normalize=False)
        return self.classifier(emb)


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_file_size_kb(path: Path) -> float:
    """Return file size in kilobytes (KB)."""
    return path.stat().st_size / 1024.0


if __name__ == "__main__":
    print("Running model architecture self-test...", flush=True)
    enc = BearingEncoder(embedding_dim=32)
    siamese = SiameseNetwork(encoder=enc)
    baseline = BaselineClassifier(encoder=BearingEncoder(embedding_dim=32), num_classes=3)

    x1 = torch.randn(4, 1, 128, 128)
    x2 = torch.randn(4, 1, 128, 128)
    y = torch.tensor([1.0, 0.0, 1.0, 0.0])

    e1, e2 = siamese(x1, x2)
    norms = torch.norm(e1, p=2, dim=1)
    assert e1.shape == (4, 32), f"Unexpected embedding shape: {e1.shape}"
    assert torch.allclose(norms, torch.ones(4), atol=1e-5), f"Non-unit norms: {norms}"

    criterion = ContrastiveLoss(margin=1.0)
    loss = criterion(e1, e2, y)
    assert torch.isfinite(loss), "Contrastive loss is not finite"

    logits = baseline(x1)
    assert logits.shape == (4, 3), f"Unexpected baseline logits shape: {logits.shape}"

    print(f"  Encoder/Siamese parameters: {count_parameters(siamese):,}", flush=True)
    print(f"  Baseline parameters:        {count_parameters(baseline):,}", flush=True)
    print(f"  Embedding shape:            {tuple(e1.shape)}", flush=True)
    print(f"  Unit norms:                 {[round(v, 6) for v in norms.detach().tolist()]}", flush=True)
    print(f"  Sample contrastive loss:    {float(loss.detach()):.4f}", flush=True)
    print("Model self-test passed!", flush=True)
