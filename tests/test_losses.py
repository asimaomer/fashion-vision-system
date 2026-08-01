"""
Tests for the Part B metric-learning losses.

Scope (per tech_spec.md section 4): only TripletLoss and ContrastiveLoss are
exercised here, using the batch-hard / all-pairs calling convention
(forward(embeddings, labels)) implemented in src/losses.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
import torch
import torch.nn.functional as F

from losses import ContrastiveLoss, TripletLoss


def _make_balanced_batch(n_classes: int, n_samples_per_class: int, dim: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    embeddings = torch.randn(n_classes * n_samples_per_class, dim, generator=generator)
    embeddings = F.normalize(embeddings, p=2, dim=1)
    labels = torch.arange(n_classes).repeat_interleave(n_samples_per_class)
    return embeddings, labels


def _make_well_separated_batch(n_classes: int, n_samples_per_class: int, seed: int, noise_std: float = 0.01):
    # One orthonormal basis direction per class, with a small amount of
    # per-sample noise, so intra-class distances are tiny and inter-class
    # distances are close to sqrt(2) (orthogonal unit vectors).
    generator = torch.Generator().manual_seed(seed)
    labels = torch.arange(n_classes).repeat_interleave(n_samples_per_class)
    class_directions = torch.eye(n_classes)
    base = class_directions[labels]
    noise = torch.randn(base.shape, generator=generator) * noise_std
    embeddings = F.normalize(base + noise, p=2, dim=1)
    return embeddings, labels


class TestTripletLossReturnsScalar:
    def test_loss_is_a_scalar_tensor(self):
        embeddings, labels = _make_balanced_batch(n_classes=10, n_samples_per_class=4, dim=16, seed=0)
        loss_fn = TripletLoss(margin=0.3)

        loss, _ = loss_fn(embeddings, labels)

        assert torch.is_tensor(loss)
        assert loss.dim() == 0
        assert loss.numel() == 1


class TestTripletLossIsNonNegative:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_loss_is_non_negative(self, seed):
        embeddings, labels = _make_balanced_batch(n_classes=10, n_samples_per_class=4, dim=16, seed=seed)
        loss_fn = TripletLoss(margin=0.3)

        loss, _ = loss_fn(embeddings, labels)

        assert loss.item() >= 0.0


class TestTripletLossAuxDict:
    def test_aux_dict_contains_num_valid_triplets(self):
        embeddings, labels = _make_balanced_batch(n_classes=10, n_samples_per_class=4, dim=16, seed=0)
        loss_fn = TripletLoss(margin=0.3)

        _, aux = loss_fn(embeddings, labels)

        assert isinstance(aux, dict)
        assert "num_valid_triplets" in aux
        assert isinstance(aux["num_valid_triplets"], int)
        assert aux["num_valid_triplets"] >= 0

    def test_num_valid_triplets_does_not_exceed_batch_size(self):
        n_classes, n_samples = 10, 4
        embeddings, labels = _make_balanced_batch(n_classes, n_samples, dim=16, seed=0)
        loss_fn = TripletLoss(margin=0.3)

        _, aux = loss_fn(embeddings, labels)

        assert aux["num_valid_triplets"] <= n_classes * n_samples


class TestTripletLossGradientFlow:
    def test_gradient_flows_back_to_embeddings(self):
        n_classes, n_samples, dim = 4, 4, 8
        generator = torch.Generator().manual_seed(0)
        raw = torch.randn(n_classes * n_samples, dim, generator=generator, requires_grad=True)
        labels = torch.arange(n_classes).repeat_interleave(n_samples)
        loss_fn = TripletLoss(margin=0.3)

        embeddings = F.normalize(raw, p=2, dim=1)
        loss, _ = loss_fn(embeddings, labels)
        loss.backward()

        assert raw.grad is not None
        assert raw.grad.shape == raw.shape
        assert torch.any(raw.grad != 0)


class TestTripletLossSeparation:
    def test_loss_is_lower_for_well_separated_embeddings_than_random(self):
        n_classes, n_samples = 10, 4
        loss_fn = TripletLoss(margin=0.3)

        random_embeddings, random_labels = _make_balanced_batch(n_classes, n_samples, dim=n_classes, seed=0)
        separated_embeddings, separated_labels = _make_well_separated_batch(n_classes, n_samples, seed=0)

        random_loss, _ = loss_fn(random_embeddings, random_labels)
        separated_loss, _ = loss_fn(separated_embeddings, separated_labels)

        assert separated_loss.item() < random_loss.item()


class TestContrastiveLossReturnsScalar:
    def test_loss_is_a_scalar_tensor(self):
        embeddings, labels = _make_balanced_batch(n_classes=10, n_samples_per_class=4, dim=16, seed=0)
        loss_fn = ContrastiveLoss(margin=1.0)

        loss = loss_fn(embeddings, labels)

        assert torch.is_tensor(loss)
        assert loss.dim() == 0
        assert loss.numel() == 1


class TestContrastiveLossIsNonNegative:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_loss_is_non_negative(self, seed):
        embeddings, labels = _make_balanced_batch(n_classes=10, n_samples_per_class=4, dim=16, seed=seed)
        loss_fn = ContrastiveLoss(margin=1.0)

        loss = loss_fn(embeddings, labels)

        assert loss.item() >= 0.0


class TestContrastiveLossGradientFlow:
    def test_gradient_flows_back_to_embeddings(self):
        n_classes, n_samples, dim = 4, 4, 8
        generator = torch.Generator().manual_seed(0)
        raw = torch.randn(n_classes * n_samples, dim, generator=generator, requires_grad=True)
        labels = torch.arange(n_classes).repeat_interleave(n_samples)
        loss_fn = ContrastiveLoss(margin=1.0)

        embeddings = F.normalize(raw, p=2, dim=1)
        loss = loss_fn(embeddings, labels)
        loss.backward()

        assert raw.grad is not None
        assert raw.grad.shape == raw.shape
        assert torch.any(raw.grad != 0)
