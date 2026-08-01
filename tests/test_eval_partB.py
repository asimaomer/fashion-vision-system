"""
Tests for eval_partB.py's recall_at_k and build_gallery functions.

Scope (per tech_spec.md section 8): both functions are exercised directly
against synthetic embeddings/labels and a stand-in embedding model — no real
RetrievalModel backbone or FashionMNIST data is involved, so these tests run
in well under a second.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import eval_partB


class _SyntheticEmbeddingModel(nn.Module):
    """Stand-in for RetrievalModel: ignores its input and returns random (N, embedding_dim) L2-normalised embeddings."""

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(torch.randn(x.size(0), self.embedding_dim), p=2, dim=1)


def _make_clustered_embeddings(n_classes: int, n_per_class: int, noise_std: float = 0.01):
    # One orthonormal basis direction per class, small per-sample noise:
    # intra-class distances tiny, inter-class distances close to sqrt(2).
    labels = torch.arange(n_classes).repeat_interleave(n_per_class)
    class_directions = torch.eye(n_classes)
    base = class_directions[labels]
    noise = torch.randn(base.shape) * noise_std
    embeddings = F.normalize(base + noise, p=2, dim=1)
    return embeddings, labels


def _make_random_embeddings(n_samples: int, dim: int, n_classes: int = 10):
    embeddings = F.normalize(torch.randn(n_samples, dim), p=2, dim=1)
    labels = torch.randint(0, n_classes, (n_samples,))
    return embeddings, labels


class TestRecallAtKRange:
    @pytest.mark.parametrize("k", [1, 5])
    def test_output_is_between_0_and_1(self, k):
        embeddings, labels = _make_random_embeddings(n_samples=40, dim=16)

        recall = eval_partB.recall_at_k(embeddings, labels, embeddings, labels, k=k, exclude_self=True)

        assert 0.0 <= recall <= 1.0


class TestRecallAtOneIsAtMostRecallAtFive:
    def test_recall_at_1_le_recall_at_5(self):
        embeddings, labels = _make_random_embeddings(n_samples=50, dim=16)

        recall_1 = eval_partB.recall_at_k(embeddings, labels, embeddings, labels, k=1, exclude_self=True)
        recall_5 = eval_partB.recall_at_k(embeddings, labels, embeddings, labels, k=5, exclude_self=True)

        assert recall_1 <= recall_5


class TestRecallAtKForClusteredEmbeddings:
    def test_high_recall_when_perfectly_clustered_by_class(self):
        embeddings, labels = _make_clustered_embeddings(n_classes=10, n_per_class=5)

        recall_1 = eval_partB.recall_at_k(embeddings, labels, embeddings, labels, k=1, exclude_self=True)

        assert recall_1 > 0.8


class TestRecallAtKForWrongClassNeighbours:
    def test_returns_zero_when_every_nearest_neighbour_is_wrong_class(self):
        # 4 distinct orthonormal query directions; gallery uses the identical
        # directions (so each query's unique nearest neighbour is its own
        # position) but with every pair of gallery labels swapped, so the
        # single nearest match is always mislabelled relative to the query.
        query_embeddings = F.normalize(torch.eye(4), p=2, dim=1)
        query_labels = torch.tensor([0, 1, 2, 3])
        gallery_embeddings = query_embeddings.clone()
        gallery_labels = torch.tensor([1, 0, 3, 2])

        recall_1 = eval_partB.recall_at_k(
            query_embeddings, query_labels, gallery_embeddings, gallery_labels, k=1, exclude_self=False
        )

        assert recall_1 == 0.0


class TestBuildGallery:
    def test_returns_tensors_with_correct_shapes(self):
        embedding_dim = 12
        model = _SyntheticEmbeddingModel(embedding_dim=embedding_dim)
        num_samples = 17
        images = torch.randn(num_samples, 1, 28, 28)
        labels = torch.randint(0, 10, (num_samples,))
        loader = DataLoader(TensorDataset(images, labels), batch_size=5)

        embeddings, out_labels = eval_partB.build_gallery(model, loader, torch.device("cpu"))

        assert embeddings.shape == (num_samples, embedding_dim)
        assert out_labels.shape == (num_samples,)
