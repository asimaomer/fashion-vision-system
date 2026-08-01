"""
Tests for prune_partC.py's pruning primitives, using a tiny synthetic model
(not a real Part A/B backbone).

Scope (per tech_spec.md section 11): apply_global_magnitude_pruning,
make_pruning_permanent, and count_nonzero_parameters are exercised directly
against a small 1-conv + 1-linear model, so these tests run in well under a
second and never touch a real checkpoint or FashionMNIST data.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
import torch.nn.utils.prune as prune
from torch import nn

import prune_partC


class _TinyModel(nn.Module):
    """1 conv + 1 linear, no biases so count_nonzero_parameters exactly reflects weight-only sparsity."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 8, kernel_size=3, padding=1, bias=False)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(8, num_classes, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.pool(x)
        x = x.flatten(1)
        return self.fc(x)


class TestApplyGlobalMagnitudePruning:
    def test_reduces_number_of_nonzero_parameters(self):
        model = _TinyModel()
        nonzero_before = prune_partC.count_nonzero_parameters(model)

        prune_partC.apply_global_magnitude_pruning(model, pruning_ratio=0.5)
        nonzero_after = prune_partC.count_nonzero_parameters(model)

        assert nonzero_after < nonzero_before


class TestPruningRatioIsApproximatelyMet:
    @pytest.mark.parametrize("pruning_ratio", [0.2, 0.4, 0.6])
    def test_observed_sparsity_within_5_percent_of_target(self, pruning_ratio):
        model = _TinyModel()
        nonzero_before = prune_partC.count_nonzero_parameters(model)

        prune_partC.apply_global_magnitude_pruning(model, pruning_ratio=pruning_ratio)
        nonzero_after = prune_partC.count_nonzero_parameters(model)

        observed_ratio = 1.0 - (nonzero_after / nonzero_before)
        assert abs(observed_ratio - pruning_ratio) <= 0.05


class TestMakePruningPermanentRemovesHooks:
    def test_is_pruned_returns_false_after_removal(self):
        model = _TinyModel()
        prune_partC.apply_global_magnitude_pruning(model, pruning_ratio=0.3)
        assert prune.is_pruned(model.conv)
        assert prune.is_pruned(model.fc)

        prune_partC.make_pruning_permanent(model)

        assert not prune.is_pruned(model.conv)
        assert not prune.is_pruned(model.fc)

    def test_weight_orig_and_mask_attributes_are_gone(self):
        model = _TinyModel()
        prune_partC.apply_global_magnitude_pruning(model, pruning_ratio=0.3)

        prune_partC.make_pruning_permanent(model)

        assert not hasattr(model.conv, "weight_orig")
        assert not hasattr(model.conv, "weight_mask")
        assert not hasattr(model.fc, "weight_orig")
        assert not hasattr(model.fc, "weight_mask")

    def test_forward_pre_hooks_are_empty(self):
        model = _TinyModel()
        prune_partC.apply_global_magnitude_pruning(model, pruning_ratio=0.3)

        prune_partC.make_pruning_permanent(model)

        assert len(model.conv._forward_pre_hooks) == 0
        assert len(model.fc._forward_pre_hooks) == 0

    def test_weight_is_a_real_parameter_again(self):
        model = _TinyModel()
        prune_partC.apply_global_magnitude_pruning(model, pruning_ratio=0.3)

        prune_partC.make_pruning_permanent(model)

        assert isinstance(model.conv.weight, nn.Parameter)
        assert isinstance(model.fc.weight, nn.Parameter)


class TestCountNonzeroParameters:
    def test_returns_fewer_params_after_pruning_than_before(self):
        model = _TinyModel()
        count_before = prune_partC.count_nonzero_parameters(model)

        prune_partC.apply_global_magnitude_pruning(model, pruning_ratio=0.4)
        count_after = prune_partC.count_nonzero_parameters(model)

        assert count_after < count_before

    def test_count_is_unchanged_by_making_pruning_permanent(self):
        # baking the mask into the weight tensor shouldn't change how many
        # values are nonzero, only how they're stored.
        model = _TinyModel()
        prune_partC.apply_global_magnitude_pruning(model, pruning_ratio=0.4)
        count_after_prune = prune_partC.count_nonzero_parameters(model)

        prune_partC.make_pruning_permanent(model)
        count_after_permanent = prune_partC.count_nonzero_parameters(model)

        assert count_after_permanent == count_after_prune


class TestPrunedModelOutputShape:
    @pytest.mark.parametrize("num_classes", [10])
    @pytest.mark.parametrize("batch_size", [1, 4])
    def test_output_shape_correct_after_pruning_and_permanent(self, num_classes, batch_size):
        model = _TinyModel(num_classes=num_classes)
        x = torch.randn(batch_size, 1, 28, 28)

        prune_partC.apply_global_magnitude_pruning(model, pruning_ratio=0.4)
        out_after_prune = model(x)
        assert out_after_prune.shape == (batch_size, num_classes)

        prune_partC.make_pruning_permanent(model)
        out_after_permanent = model(x)
        assert out_after_permanent.shape == (batch_size, num_classes)
