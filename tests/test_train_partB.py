"""
Tests for train_partB.py's standalone functions, without running full
training.

Scope (per tech_spec.md section 7): build_retrieval_model,
train_one_epoch_metric, and the checkpoint-saving path are exercised
directly against a minimal Part A checkpoint (compact_separable_cnn, the
smallest registered model) and synthetic tensors, so these tests run in well
under a second and never touch the real FashionMNIST dataset.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import train_partB
from losses import ContrastiveLoss, TripletLoss
from models import RetrievalModel, build_model
from samplers import BalancedBatchSampler


def _write_minimal_part_a_checkpoint(path: Path, model_name: str = "compact_separable_cnn") -> None:
    model = build_model(model_name)
    torch.save({"model_name": model_name, "model_state_dict": model.state_dict()}, path)


def _make_balanced_loader(n_classes: int = 4, n_samples: int = 4, n_per_class_total: int = 20) -> DataLoader:
    labels = torch.arange(n_classes).repeat_interleave(n_per_class_total)
    images = torch.randn(len(labels), 1, 28, 28)
    dataset = TensorDataset(images, labels)
    sampler = BalancedBatchSampler(labels.tolist(), n_classes=n_classes, n_samples=n_samples)
    return DataLoader(dataset, batch_sampler=sampler)


class TestTrainOneEpochMetric:
    def test_returns_dict_with_loss_key_for_triplet_loss(self):
        model = RetrievalModel(build_model("compact_separable_cnn", embedding_dim=16))
        loader = _make_balanced_loader()
        loss_fn = TripletLoss(margin=0.3)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        result = train_partB.train_one_epoch_metric(model, loader, loss_fn, optimizer, torch.device("cpu"))

        assert isinstance(result, dict)
        assert "loss" in result
        assert isinstance(result["loss"], float)

    def test_returns_dict_with_loss_key_for_contrastive_loss(self):
        model = RetrievalModel(build_model("compact_separable_cnn", embedding_dim=16))
        loader = _make_balanced_loader()
        loss_fn = ContrastiveLoss(margin=1.0)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        result = train_partB.train_one_epoch_metric(model, loader, loss_fn, optimizer, torch.device("cpu"))

        assert isinstance(result, dict)
        assert "loss" in result
        assert isinstance(result["loss"], float)


class TestBuildRetrievalModel:
    def test_loads_from_checkpoint_and_returns_retrieval_model(self, tmp_path):
        checkpoint_path = tmp_path / "partA_compact_separable_cnn_best.pth"
        _write_minimal_part_a_checkpoint(checkpoint_path)

        model = train_partB.build_retrieval_model(str(checkpoint_path), embedding_dim=16)

        assert isinstance(model, RetrievalModel)

    @pytest.mark.parametrize("embedding_dim", [8, 16, 64])
    def test_output_shape_is_n_by_embedding_dim(self, tmp_path, embedding_dim):
        checkpoint_path = tmp_path / "partA_compact_separable_cnn_best.pth"
        _write_minimal_part_a_checkpoint(checkpoint_path)

        model = train_partB.build_retrieval_model(str(checkpoint_path), embedding_dim=embedding_dim)
        out = model(torch.randn(5, 1, 28, 28))

        assert out.shape == (5, embedding_dim)


class TestCheckpointContents:
    def test_saved_checkpoint_contains_required_keys(self, tmp_path):
        model = RetrievalModel(build_model("compact_separable_cnn", embedding_dim=16))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        state = train_partB.build_checkpoint_state(
            epoch=2,
            backbone_model_name="compact_separable_cnn",
            loss_type="triplet",
            embedding_dim=16,
            model=model,
            optimizer=optimizer,
            recall_at_1=0.42,
            config_snapshot={},
        )
        checkpoint_path = tmp_path / "partB_triplet_best.pth"
        train_partB.save_checkpoint(state, str(checkpoint_path))
        loaded = torch.load(checkpoint_path)

        for required_key in ("epoch", "loss_type", "model_state_dict", "recall_at_1"):
            assert required_key in loaded
        assert loaded["epoch"] == 2
        assert loaded["loss_type"] == "triplet"
        assert loaded["recall_at_1"] == pytest.approx(0.42)
        assert set(loaded["model_state_dict"].keys()) == set(model.state_dict().keys())
