"""
Tests for the embedding head and retrieval model wrapper.

Scope (per tech_spec.md sections 3.3 and 3.4): only EmbeddingHead and
RetrievalModel are exercised here. StandardCNN/SeparableCNN are used only as
backbones to construct a RetrievalModel around, and StandardCNN's own
save_checkpoint-shaped state dict is used only as fixture data for the
from_checkpoint test.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
import torch

from models import EmbeddingHead, RetrievalModel, SeparableCNN, StandardCNN


EMBEDDING_DIMS = [8, 64, 128]


class TestEmbeddingHeadOutputShape:
    @pytest.mark.parametrize("batch_size, embedding_dim", [(1, 64), (4, 64), (4, 128)])
    def test_output_shape_matches_input_shape(self, batch_size, embedding_dim):
        head = EmbeddingHead()
        x = torch.randn(batch_size, embedding_dim)

        out = head(x)

        assert out.shape == (batch_size, embedding_dim)


class TestEmbeddingHeadIsL2Normalised:
    @pytest.mark.parametrize("embedding_dim", EMBEDDING_DIMS)
    def test_output_norms_are_unit_norm(self, embedding_dim):
        head = EmbeddingHead()
        x = torch.randn(16, embedding_dim) * 10.0  # arbitrary, non-unit-norm input

        out = head(x)
        norms = out.norm(p=2, dim=1)

        assert torch.allclose(norms, torch.ones(16), atol=1e-5)

    def test_zero_input_does_not_produce_nan(self):
        # F.normalize adds eps internally, so an all-zero row must not divide by zero.
        head = EmbeddingHead()
        x = torch.zeros(2, 64)

        out = head(x)

        assert not torch.isnan(out).any()


class TestRetrievalModelOutputShape:
    @pytest.mark.parametrize("backbone_cls", [StandardCNN, SeparableCNN])
    @pytest.mark.parametrize("batch_size, embedding_dim", [(1, 64), (4, 64), (3, 128)])
    def test_output_shape(self, backbone_cls, batch_size, embedding_dim):
        backbone = backbone_cls(embedding_dim=embedding_dim)
        model = RetrievalModel(backbone)
        x = torch.randn(batch_size, 1, 28, 28)

        out = model(x)

        assert out.shape == (batch_size, embedding_dim)


class TestRetrievalModelIsL2Normalised:
    @pytest.mark.parametrize("backbone_cls", [StandardCNN, SeparableCNN])
    def test_output_norms_are_unit_norm(self, backbone_cls):
        backbone = backbone_cls(embedding_dim=64)
        model = RetrievalModel(backbone)
        x = torch.randn(8, 1, 28, 28)

        out = model(x)
        norms = out.norm(p=2, dim=1)

        assert torch.allclose(norms, torch.ones(8), atol=1e-5)

    def test_output_norms_are_unit_norm_in_eval_mode(self):
        backbone = SeparableCNN(embedding_dim=64)
        model = RetrievalModel(backbone)
        model.eval()
        x = torch.randn(8, 1, 28, 28)

        with torch.no_grad():
            out = model(x)
        norms = out.norm(p=2, dim=1)

        assert torch.allclose(norms, torch.ones(8), atol=1e-5)


class TestRetrievalModelFromCheckpoint:
    @staticmethod
    def _write_part_a_checkpoint(path: Path, model_name: str, num_classes: int = 10) -> None:
        # Mirrors the save_checkpoint contract from tech_spec.md section 5:
        # a dict with a "model_state_dict" key holding the classifier's weights.
        backbone_cls = {"cnn": StandardCNN, "separable_cnn": SeparableCNN}[model_name]
        classifier = backbone_cls(num_classes=num_classes)
        checkpoint = {
            "epoch": 1,
            "model_name": model_name,
            "model_state_dict": classifier.state_dict(),
            "optimizer_state_dict": {},
            "val_acc": 0.9,
            "val_f1": 0.9,
            "embedding_dim": None,
            "config": {},
        }
        torch.save(checkpoint, path)

    @pytest.mark.parametrize("model_name", ["cnn", "separable_cnn"])
    def test_loads_without_error_and_produces_correct_output_shape(self, tmp_path, model_name):
        checkpoint_path = tmp_path / f"partA_{model_name}_best.pt"
        self._write_part_a_checkpoint(checkpoint_path, model_name)
        embedding_dim = 64

        model = RetrievalModel.from_checkpoint(str(checkpoint_path), model_name, embedding_dim)
        out = model(torch.randn(4, 1, 28, 28))

        assert isinstance(model, RetrievalModel)
        assert out.shape == (4, embedding_dim)

    def test_loaded_backbone_weights_match_checkpoint_not_random_init(self, tmp_path):
        model_name = "separable_cnn"
        checkpoint_path = tmp_path / "partA_separable_cnn_best.pt"
        self._write_part_a_checkpoint(checkpoint_path, model_name)
        checkpoint_state = torch.load(checkpoint_path, map_location="cpu")["model_state_dict"]

        model = RetrievalModel.from_checkpoint(str(checkpoint_path), model_name, embedding_dim=64)
        loaded_state = model.backbone.state_dict()

        for key, value in checkpoint_state.items():
            if key.startswith("head."):
                continue
            assert torch.equal(loaded_state[key], value), f"{key} was not transferred from the checkpoint"

    def test_head_is_not_loaded_from_checkpoint(self, tmp_path):
        # The Part A head is (num_classes, 128); the new embedding head is
        # (embedding_dim, 128) — shapes differ, so the head must be left at
        # its own fresh random init rather than raising or being copied.
        model_name = "cnn"
        checkpoint_path = tmp_path / "partA_cnn_best.pt"
        self._write_part_a_checkpoint(checkpoint_path, model_name, num_classes=10)

        model = RetrievalModel.from_checkpoint(str(checkpoint_path), model_name, embedding_dim=64)

        assert model.backbone.head.weight.shape == (64, 128)
