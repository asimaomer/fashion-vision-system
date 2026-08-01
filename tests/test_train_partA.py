"""
Tests for train_partA.py's standalone functions, without running full
training.

Scope (per tech_spec.md section 5): train_one_epoch, evaluate,
save_checkpoint, count_parameters, and compute_flops are exercised directly
against a tiny throwaway model and a 2-batch loader, so these tests run in
well under a second and never touch the real FashionMNIST dataset or
src/data.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import train_partA


class _TinyModel(nn.Module):
    """Minimal (1,28,28) -> (num_classes,) classifier standing in for a real Part A backbone."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 4, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.pool(x)
        x = x.flatten(1)
        return self.fc(x)


def _make_tiny_loader(num_batches: int = 2, batch_size: int = 4) -> DataLoader:
    num_samples = num_batches * batch_size
    images = torch.randn(num_samples, 1, 28, 28)
    labels = torch.randint(0, 10, (num_samples,))
    return DataLoader(TensorDataset(images, labels), batch_size=batch_size, shuffle=False)


class TestTrainOneEpoch:
    def test_returns_dict_with_loss_and_acc_keys(self):
        model = _TinyModel()
        loader = _make_tiny_loader()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()
        device = torch.device("cpu")

        result = train_partA.train_one_epoch(model, loader, optimizer, criterion, device, epoch=1)

        assert isinstance(result, dict)
        assert "loss" in result
        assert "acc" in result
        assert isinstance(result["loss"], float)
        assert isinstance(result["acc"], float)


class TestEvaluate:
    def test_returns_dict_with_loss_acc_and_macro_f1_keys(self):
        model = _TinyModel()
        loader = _make_tiny_loader()
        device = torch.device("cpu")

        result = train_partA.evaluate(model, loader, device)

        assert isinstance(result, dict)
        assert "loss" in result
        assert "acc" in result
        assert "macro_f1" in result
        assert isinstance(result["loss"], float)
        assert isinstance(result["acc"], float)
        assert isinstance(result["macro_f1"], float)


class TestSaveCheckpoint:
    def test_creates_a_file_at_the_given_path(self, tmp_path):
        model = _TinyModel()
        path = tmp_path / "checkpoints" / "partA_cnn_best.pth"
        state = {
            "epoch": 1,
            "model_name": "cnn",
            "model_state_dict": model.state_dict(),
            "val_acc": 0.5,
        }

        train_partA.save_checkpoint(state, str(path))

        assert path.exists()
        assert path.is_file()

    def test_saved_checkpoint_contains_required_keys(self, tmp_path):
        model = _TinyModel()
        path = tmp_path / "partA_cnn_best.pth"
        state = {
            "epoch": 3,
            "model_name": "cnn",
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": {},
            "val_acc": 0.87,
            "val_f1": 0.85,
        }

        train_partA.save_checkpoint(state, str(path))
        loaded = torch.load(path)

        for required_key in ("epoch", "model_name", "model_state_dict", "val_acc"):
            assert required_key in loaded
        assert loaded["epoch"] == 3
        assert loaded["model_name"] == "cnn"
        assert loaded["val_acc"] == pytest.approx(0.87)
        assert set(loaded["model_state_dict"].keys()) == set(model.state_dict().keys())


class TestCountParameters:
    def test_returns_a_positive_integer(self):
        model = _TinyModel()

        count = train_partA.count_parameters(model)

        assert isinstance(count, int)
        assert count > 0

    def test_matches_manual_sum_of_trainable_params(self):
        model = _TinyModel()
        expected = sum(p.numel() for p in model.parameters() if p.requires_grad)

        assert train_partA.count_parameters(model) == expected


class TestComputeFlops:
    def test_returns_a_positive_float_for_28x28_input(self):
        model = _TinyModel()

        flops = train_partA.compute_flops(model, input_size=(1, 1, 28, 28))

        assert isinstance(flops, float)
        assert flops > 0.0
