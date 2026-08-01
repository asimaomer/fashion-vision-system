"""
Tests for the depthwise-separable block and SeparableCNN scaffold.

Scope (per tech_spec.md section 3.2): only DepthwiseSeparableBlock and
SeparableCNN are exercised here. StandardCNN is used strictly as a
reference/comparison point (shape parity, parameter-count comparison) and is
never itself under test.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
import torch
from torch import nn

from models import DepthwiseSeparableBlock, SeparableCNN, StandardCNN


def _count_trainable_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def _iter_conv2d(module: nn.Module):
    for submodule in module.modules():
        if isinstance(submodule, nn.Conv2d):
            yield submodule


# Real (in_channels, out_channels, stride, H, W) configurations used inside
# SeparableCNN.features, per tech_spec.md section 3.2's shape trace table.
BLOCK_CONFIGS = [
    pytest.param(32, 64, 2, 28, 28, id="block1_stride2"),
    pytest.param(64, 128, 2, 14, 14, id="block2_stride2"),
    pytest.param(128, 128, 1, 7, 7, id="block3_stride1"),
]


class TestDepthwiseSeparableBlockOutputShape:
    @pytest.mark.parametrize("in_channels, out_channels, stride, height, width", BLOCK_CONFIGS)
    def test_output_shape(self, in_channels, out_channels, stride, height, width):
        block = DepthwiseSeparableBlock(in_channels, out_channels, stride=stride)
        x = torch.randn(4, in_channels, height, width)

        out = block(x)

        expected_h = (height + stride - 1) // stride
        expected_w = (width + stride - 1) // stride
        assert out.shape == (4, out_channels, expected_h, expected_w)

    def test_stride1_preserves_spatial_size(self):
        block = DepthwiseSeparableBlock(128, 128, stride=1)
        x = torch.randn(2, 128, 7, 7)

        out = block(x)

        assert out.shape == (2, 128, 7, 7)

    def test_stride2_halves_spatial_size(self):
        block = DepthwiseSeparableBlock(32, 64, stride=2)
        x = torch.randn(2, 32, 28, 28)

        out = block(x)

        assert out.shape == (2, 64, 14, 14)


class TestSeparableCNNOutputShapeMatchesStandardCNN:
    @pytest.mark.parametrize("num_classes", [10])
    @pytest.mark.parametrize("batch_size", [1, 4])
    def test_classification_head_output_shape_matches(self, num_classes, batch_size):
        standard = StandardCNN(num_classes=num_classes)
        separable = SeparableCNN(num_classes=num_classes)
        x = torch.randn(batch_size, 1, 28, 28)

        standard_out = standard(x)
        separable_out = separable(x)

        assert standard_out.shape == separable_out.shape == (batch_size, num_classes)

    def test_embedding_head_output_shape_matches(self):
        embedding_dim = 64
        standard = StandardCNN(embedding_dim=embedding_dim)
        separable = SeparableCNN(embedding_dim=embedding_dim)
        x = torch.randn(3, 1, 28, 28)

        standard_out = standard(x)
        separable_out = separable(x)

        assert standard_out.shape == separable_out.shape == (3, embedding_dim)


class TestSeparableCNNParameterCount:
    def test_separable_cnn_has_fewer_params_than_standard_cnn(self):
        standard = StandardCNN(num_classes=10)
        separable = SeparableCNN(num_classes=10)

        standard_params = _count_trainable_params(standard)
        separable_params = _count_trainable_params(separable)

        assert separable_params < standard_params

    def test_separable_cnn_param_count_matches_derived_formula(self):
        # Exact counts derived in tech_spec.md section 3.2:
        # StandardCNN   = 92,672 + 129 * output_dim -> 93,962 for output_dim=10
        # SeparableCNN  = 30,048 + 129 * output_dim -> 31,338 for output_dim=10
        standard = StandardCNN(num_classes=10)
        separable = SeparableCNN(num_classes=10)

        assert _count_trainable_params(standard) == 93_962
        assert _count_trainable_params(separable) == 31_338


class TestNoStandardConvInsideSeparableBlocks:
    @pytest.mark.parametrize("in_channels, out_channels, stride, height, width", BLOCK_CONFIGS)
    def test_block_contains_no_standard_conv(self, in_channels, out_channels, stride, height, width):
        block = DepthwiseSeparableBlock(in_channels, out_channels, stride=stride)

        convs = list(_iter_conv2d(block))
        assert len(convs) > 0, "expected at least one Conv2d inside the block"

        for conv in convs:
            is_standard_conv = conv.groups == 1 and max(conv.kernel_size) > 1
            assert not is_standard_conv, (
                f"found a standard Conv2d (groups={conv.groups}, "
                f"kernel_size={conv.kernel_size}) inside a depthwise separable block"
            )

    def test_block_contains_exactly_one_depthwise_and_one_pointwise_conv(self):
        block = DepthwiseSeparableBlock(32, 64, stride=2)
        convs = list(_iter_conv2d(block))

        depthwise = [c for c in convs if c.groups == c.in_channels and max(c.kernel_size) > 1]
        pointwise = [c for c in convs if max(c.kernel_size) == 1]

        assert len(depthwise) == 1, "expected exactly one depthwise 3x3 convolution"
        assert len(pointwise) == 1, "expected exactly one pointwise 1x1 convolution"

    def test_separable_cnn_features_contain_no_standard_conv(self):
        separable = SeparableCNN(num_classes=10)

        for conv in _iter_conv2d(separable.features):
            is_standard_conv = conv.groups == 1 and max(conv.kernel_size) > 1
            assert not is_standard_conv, (
                f"found a standard Conv2d (groups={conv.groups}, "
                f"kernel_size={conv.kernel_size}) inside SeparableCNN.features"
            )


class TestNoNaNInForwardPass:
    @pytest.mark.parametrize("in_channels, out_channels, stride, height, width", BLOCK_CONFIGS)
    def test_block_forward_has_no_nan(self, in_channels, out_channels, stride, height, width):
        block = DepthwiseSeparableBlock(in_channels, out_channels, stride=stride)
        x = torch.randn(4, in_channels, height, width)

        out = block(x)

        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_separable_cnn_forward_has_no_nan(self):
        separable = SeparableCNN(num_classes=10)
        x = torch.randn(4, 1, 28, 28)

        out = separable(x)

        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_separable_cnn_forward_has_no_nan_in_eval_mode(self):
        separable = SeparableCNN(num_classes=10)
        separable.eval()
        x = torch.randn(4, 1, 28, 28)

        with torch.no_grad():
            out = separable(x)

        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()
