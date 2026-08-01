"""
Fixed model scaffold.

What is fixed:
- the overall Part A backbone depth,
- the channel sizes,
- the pooling pattern,
- the compact student architecture used for distillation.

What students must implement:
- the depthwise separable block,
- the `SeparableCNN` and `CompactSeparableCNN` paths that use that block.
"""

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn


class StandardCNN(nn.Module):
    """
    Fixed reference CNN for Part A.

    Students should use this implementation as given and compare it against
    their completed separable version under the same architecture budget.
    """

    def __init__(
        self,
        num_classes: int = 10,
        embedding_dim: Optional[int] = None,
        input_channels: int = 1,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        output_dim = embedding_dim or num_classes
        self.head = nn.Linear(128, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.flatten(1)
        return self.head(x)


class DepthwiseSeparableBlock(nn.Module):
    """
    TODO for students:
    implement one depthwise separable block using a depthwise 3x3 convolution
    followed by a pointwise 1x1 convolution.

    Requirements:
    - use `stride=stride` in the depthwise convolution,
    - keep `padding=1` for the 3x3 depthwise convolution,
    - use `groups=in_channels` for the depthwise convolution,
    - keep BatchNorm + ReLU after each convolution stage.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SeparableCNN(nn.Module):
    """
    Fixed scaffold for the Part A separable backbone.

    Students must keep this macro-architecture unchanged and only complete the
    missing separable building block implementation.
    """

    def __init__(
        self,
        num_classes: int = 10,
        embedding_dim: Optional[int] = None,
        input_channels: int = 1,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.features = nn.Sequential(
            DepthwiseSeparableBlock(32, 64, stride=2),
            DepthwiseSeparableBlock(64, 128, stride=2),
            DepthwiseSeparableBlock(128, 128, stride=1),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        output_dim = embedding_dim or num_classes
        self.head = nn.Linear(128, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = x.flatten(1)
        return self.head(x)


class CompactSeparableCNN(nn.Module):
    """
    Fixed smaller student architecture for compression.

    This is not a free-design component. Once `DepthwiseSeparableBlock` is
    implemented, this model should work without further architecture changes.
    """

    def __init__(
        self,
        num_classes: int = 10,
        embedding_dim: Optional[int] = None,
        input_channels: int = 1,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.features = nn.Sequential(
            DepthwiseSeparableBlock(16, 32, stride=2),
            DepthwiseSeparableBlock(32, 64, stride=2),
            DepthwiseSeparableBlock(64, 64, stride=1),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        output_dim = embedding_dim or num_classes
        self.head = nn.Linear(64, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = x.flatten(1)
        return self.head(x)


def build_model(
    name: str,
    num_classes: int = 10,
    embedding_dim: Optional[int] = None,
    input_channels: int = 1,
) -> nn.Module:
    if name == "cnn":
        return StandardCNN(
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            input_channels=input_channels,
        )
    if name == "separable_cnn":
        return SeparableCNN(
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            input_channels=input_channels,
        )
    if name == "compact_separable_cnn":
        return CompactSeparableCNN(
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            input_channels=input_channels,
        )
    raise ValueError(f"Unknown model: {name}")


class EmbeddingHead(nn.Module):
    """
    L2-normalises a backbone's embedding output.

    StandardCNN, SeparableCNN, and CompactSeparableCNN already project into
    embedding space via their own `head` when constructed with
    `embedding_dim` set; none of their `forward()` implementations normalise
    that output, which is what this module adds.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, p=2, dim=1)


class RetrievalModel(nn.Module):
    """
    Wraps a Part A/C backbone (built with `embedding_dim` set, so its own
    `head` already outputs `embedding_dim` rather than `num_classes`) with an
    `EmbeddingHead` that L2-normalises the output.
    """

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.embedding_head = EmbeddingHead()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        return self.embedding_head(x)

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str, model_name: str, embedding_dim: int) -> "RetrievalModel":
        """
        Loads a Part A checkpoint, strips the classifier, and attaches a
        fresh embedding head.

        model_name: one of "cnn", "separable_cnn", "compact_separable_cnn"
        (matches build_model()). The checkpoint's "model_state_dict" is
        loaded with strict=False after discarding any "head." keys, since
        the Part A head shape (num_classes, 128) does not match the new
        embedding head shape (embedding_dim, 128). Only stem/features
        weights transfer; the head is left at its fresh random init.
        """
        backbone = build_model(model_name, embedding_dim=embedding_dim)
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state_dict = checkpoint["model_state_dict"]
        backbone_state_dict = {
            key: value for key, value in state_dict.items() if not key.startswith("head.")
        }
        backbone.load_state_dict(backbone_state_dict, strict=False)
        return cls(backbone)
