"""
Tests for src/transforms.py's AddGaussianNoise and get_corruption_transform.

Scope (per tech_spec.md sections 13 and 14): both are exercised directly
against synthetic (1,28,28) tensors — no real model, checkpoint, or
FashionMNIST data is involved.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
import torch

from transforms import CORRUPTION_TYPES, AddGaussianNoise, get_corruption_transform


class TestAddGaussianNoisePreservesShape:
    def test_output_shape_matches_input_shape(self):
        noise = AddGaussianNoise(std=0.1)
        image = torch.rand(1, 28, 28)

        output = noise(image)

        assert output.shape == image.shape


class TestAddGaussianNoiseChangesPixelValues:
    def test_output_differs_from_input(self):
        torch.manual_seed(0)
        noise = AddGaussianNoise(std=0.1)
        image = torch.rand(1, 28, 28)

        output = noise(image)

        assert not torch.equal(output, image)


class TestAddGaussianNoiseClamping:
    def test_output_stays_within_0_and_1_with_extreme_std(self):
        noise = AddGaussianNoise(std=100.0)
        image = torch.rand(1, 28, 28)

        output = noise(image)

        assert output.min().item() >= 0.0
        assert output.max().item() <= 1.0

    def test_output_stays_within_0_and_1_with_extreme_negative_mean(self):
        noise = AddGaussianNoise(mean=-50.0, std=1.0)
        image = torch.rand(1, 28, 28)

        output = noise(image)

        assert output.min().item() >= 0.0
        assert output.max().item() <= 1.0


class TestGetCorruptionTransformReturnsCallable:
    @pytest.mark.parametrize("corruption_type", CORRUPTION_TYPES)
    def test_returns_a_callable(self, corruption_type):
        transform = get_corruption_transform(corruption_type, severity=1)

        assert callable(transform)


class TestCorruptionPreservesShape:
    @pytest.mark.parametrize("corruption_type", CORRUPTION_TYPES)
    @pytest.mark.parametrize("severity", [1, 2, 3])
    def test_output_shape_matches_input_shape(self, corruption_type, severity):
        transform = get_corruption_transform(corruption_type, severity=severity)
        image = torch.rand(1, 28, 28)

        output = transform(image)

        assert output.shape == image.shape


class TestCorruptionChangesImage:
    @pytest.mark.parametrize("corruption_type", CORRUPTION_TYPES)
    def test_changes_image_within_5_attempts(self, corruption_type):
        image = torch.rand(1, 28, 28)
        transform = get_corruption_transform(corruption_type, severity=2)

        changed = False
        for _ in range(5):
            output = transform(image.clone())
            if not torch.equal(output, image):
                changed = True
                break

        assert changed


class TestSeverityScalesCorruptionAmount:
    @staticmethod
    def _make_structured_image() -> torch.Tensor:
        # A uniform-noise image makes a poor probe for rotation specifically:
        # rotating pure noise decorrelates it almost immediately, so the
        # pixel-difference-from-original metric saturates rather than
        # scaling with angle. An off-centre bright patch on a flat
        # background gives every corruption type (including rotation, via
        # increasing angular displacement of the patch) a metric that scales
        # monotonically with severity.
        image = torch.zeros(1, 28, 28)
        image[:, 4:10, 18:24] = 1.0
        return image

    @classmethod
    def _average_pixel_difference(cls, corruption_type: str, severity: int, n_trials: int = 20) -> float:
        image = cls._make_structured_image()
        transform = get_corruption_transform(corruption_type, severity=severity)
        total_difference = 0.0
        for _ in range(n_trials):
            corrupted = transform(image.clone())
            total_difference += (corrupted - image).abs().mean().item()
        return total_difference / n_trials

    @pytest.mark.parametrize("corruption_type", CORRUPTION_TYPES)
    def test_severity_2_more_corrupted_than_severity_1_on_average(self, corruption_type):
        avg_diff_severity_1 = self._average_pixel_difference(corruption_type, severity=1)
        avg_diff_severity_2 = self._average_pixel_difference(corruption_type, severity=2)

        assert avg_diff_severity_2 > avg_diff_severity_1
