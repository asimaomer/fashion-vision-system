"""
Tests for distill_partC.py's distillation loss and the frozen-teacher /
trainable-student training step, using synthetic embeddings and tiny
stand-in models (not a real teacher/student backbone).

Scope (per tech_spec.md section 12): distillation_loss is exercised directly
against synthetic embedding tensors; the frozen-teacher / trainable-student
behaviour is exercised with a single manual training step against tiny
1-conv-layer models, so these tests run in well under a second.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import distill_partC


def _make_embeddings(n_samples: int, dim: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(n_samples, dim, generator=generator), p=2, dim=1)


class _TinyEmbeddingModel(nn.Module):
    """Minimal (1,28,28) -> (embedding_dim,) L2-normalised stand-in for RetrievalModel."""

    def __init__(self, embedding_dim: int = 8) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 4, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(4, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.pool(x)
        x = x.flatten(1)
        return F.normalize(self.fc(x), p=2, dim=1)


class TestDistillationLossReturnsScalar:
    def test_returns_a_scalar_tensor(self):
        student_embeddings = _make_embeddings(16, 8, seed=0)
        teacher_embeddings = _make_embeddings(16, 8, seed=1)

        loss = distill_partC.distillation_loss(student_embeddings, teacher_embeddings, alpha=1.0)

        assert torch.is_tensor(loss)
        assert loss.dim() == 0
        assert loss.numel() == 1


class TestDistillationLossRange:
    def test_random_embeddings_within_0_and_2(self):
        student_embeddings = _make_embeddings(32, 16, seed=0)
        teacher_embeddings = _make_embeddings(32, 16, seed=1)

        loss = distill_partC.distillation_loss(student_embeddings, teacher_embeddings, alpha=1.0)

        assert 0.0 <= loss.item() <= 2.0

    def test_identical_embeddings_give_loss_near_0(self):
        embeddings = _make_embeddings(16, 8, seed=0)

        loss = distill_partC.distillation_loss(embeddings, embeddings.clone(), alpha=1.0)

        assert loss.item() == pytest.approx(0.0, abs=1e-5)

    def test_opposite_embeddings_give_loss_near_2(self):
        embeddings = _make_embeddings(16, 8, seed=0)

        loss = distill_partC.distillation_loss(embeddings, -embeddings, alpha=1.0)

        assert loss.item() == pytest.approx(2.0, abs=1e-5)


class TestFrozenTeacherTrainableStudent:
    @pytest.fixture
    def training_setup(self):
        torch.manual_seed(0)
        teacher = _TinyEmbeddingModel(embedding_dim=8)
        for param in teacher.parameters():
            param.requires_grad_(False)
        teacher.eval()

        student = _TinyEmbeddingModel(embedding_dim=8)
        optimizer = torch.optim.SGD(student.parameters(), lr=0.1)

        images = torch.randn(6, 1, 28, 28)
        return teacher, student, optimizer, images

    def test_teacher_parameters_do_not_change_after_one_step(self, training_setup):
        teacher, student, optimizer, images = training_setup
        teacher_params_before = [p.clone() for p in teacher.parameters()]

        optimizer.zero_grad()
        student_embeddings = student(images)
        with torch.no_grad():
            teacher_embeddings = teacher(images)
        loss = distill_partC.distillation_loss(student_embeddings, teacher_embeddings, alpha=1.0)
        loss.backward()
        optimizer.step()

        for before, after in zip(teacher_params_before, teacher.parameters()):
            assert torch.equal(before, after)

    def test_student_parameters_do_change_after_one_step(self, training_setup):
        teacher, student, optimizer, images = training_setup
        student_params_before = [p.clone() for p in student.parameters()]

        optimizer.zero_grad()
        student_embeddings = student(images)
        with torch.no_grad():
            teacher_embeddings = teacher(images)
        loss = distill_partC.distillation_loss(student_embeddings, teacher_embeddings, alpha=1.0)
        loss.backward()
        optimizer.step()

        changed = any(
            not torch.equal(before, after) for before, after in zip(student_params_before, student.parameters())
        )
        assert changed


class TestGradientFlow:
    def test_gradient_flows_through_student_not_teacher(self):
        torch.manual_seed(0)
        teacher = _TinyEmbeddingModel(embedding_dim=8)
        for param in teacher.parameters():
            param.requires_grad_(False)
        teacher.eval()

        student = _TinyEmbeddingModel(embedding_dim=8)
        images = torch.randn(6, 1, 28, 28)

        student_embeddings = student(images)
        with torch.no_grad():
            teacher_embeddings = teacher(images)
        loss = distill_partC.distillation_loss(student_embeddings, teacher_embeddings, alpha=1.0)
        loss.backward()

        for param in student.parameters():
            assert param.grad is not None
            assert torch.any(param.grad != 0)

        for param in teacher.parameters():
            assert param.grad is None
