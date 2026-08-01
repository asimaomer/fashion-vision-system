"""
Tests for visualize_retrieval.py and visualize_embeddings.py, without a real
model or real FashionMNIST data.

Scope (per tech_spec.md sections 9 and 10): generate_retrieval_figure and
generate_embedding_figure are exercised directly against a minimal synthetic
Part B checkpoint (compact_separable_cnn wrapped in RetrievalModel) and a
monkeypatched get_eval_loader returning synthetic tensors, so these tests run
in well under a second and never touch the real FashionMNIST dataset.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader, TensorDataset

import visualize_embeddings
import visualize_retrieval
from models import RetrievalModel, build_model

PNG_MAGIC_BYTES = b"\x89PNG\r\n\x1a\n"


def _write_synthetic_checkpoint(path: Path, embedding_dim: int = 16, model_name: str = "compact_separable_cnn") -> None:
    backbone = build_model(model_name, embedding_dim=embedding_dim)
    retrieval_model = RetrievalModel(backbone)
    torch.save(
        {"model_name": model_name, "embedding_dim": embedding_dim, "model_state_dict": retrieval_model.state_dict()},
        path,
    )


def _make_synthetic_loader(num_samples: int = 30, n_classes: int = 10, batch_size: int = 8) -> DataLoader:
    images = torch.rand(num_samples, 1, 28, 28)
    labels = torch.randint(0, n_classes, (num_samples,))
    return DataLoader(TensorDataset(images, labels), batch_size=batch_size, shuffle=False)


def _assert_valid_png(path: Path) -> None:
    assert path.exists()
    assert path.stat().st_size > 0
    with open(path, "rb") as image_file:
        header = image_file.read(8)
    assert header == PNG_MAGIC_BYTES


class TestVisualizeRetrieval:
    def test_creates_output_image_file(self, tmp_path, monkeypatch):
        checkpoint_path = tmp_path / "partB_triplet_best.pth"
        _write_synthetic_checkpoint(checkpoint_path)
        loader = _make_synthetic_loader()
        monkeypatch.setattr(visualize_retrieval, "get_eval_loader", lambda batch_size=256: loader)
        output_path = tmp_path / "retrieval.png"

        visualize_retrieval.generate_retrieval_figure(
            str(checkpoint_path), query_index=0, top_k=5, output_path=str(output_path), device=torch.device("cpu")
        )

        _assert_valid_png(output_path)

    def test_does_not_crash_and_output_is_a_valid_image(self, tmp_path, monkeypatch):
        checkpoint_path = tmp_path / "partB_triplet_best.pth"
        _write_synthetic_checkpoint(checkpoint_path)
        loader = _make_synthetic_loader(num_samples=20, batch_size=4)
        monkeypatch.setattr(visualize_retrieval, "get_eval_loader", lambda batch_size=256: loader)
        output_path = tmp_path / "retrieval_2.png"

        visualize_retrieval.generate_retrieval_figure(
            str(checkpoint_path), query_index=3, top_k=3, output_path=str(output_path), device=torch.device("cpu")
        )

        _assert_valid_png(output_path)


class TestVisualizeEmbeddings:
    def test_creates_output_image_file(self, tmp_path, monkeypatch):
        checkpoint_path = tmp_path / "partB_triplet_best.pth"
        _write_synthetic_checkpoint(checkpoint_path)
        loader = _make_synthetic_loader(num_samples=30)
        monkeypatch.setattr(visualize_embeddings, "get_eval_loader", lambda batch_size=256: loader)
        output_path = tmp_path / "tsne.png"

        visualize_embeddings.generate_embedding_figure(
            str(checkpoint_path), n_samples=30, output_path=str(output_path), device=torch.device("cpu")
        )

        _assert_valid_png(output_path)

    def test_does_not_crash_with_small_synthetic_sample_count(self, tmp_path, monkeypatch):
        checkpoint_path = tmp_path / "partB_triplet_best.pth"
        _write_synthetic_checkpoint(checkpoint_path)
        loader = _make_synthetic_loader(num_samples=15, batch_size=5)
        monkeypatch.setattr(visualize_embeddings, "get_eval_loader", lambda batch_size=256: loader)
        output_path = tmp_path / "tsne_small.png"

        visualize_embeddings.generate_embedding_figure(
            str(checkpoint_path), n_samples=15, output_path=str(output_path), device=torch.device("cpu")
        )

        _assert_valid_png(output_path)
