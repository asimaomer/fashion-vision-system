"""
Tests for eval_partA.py, without evaluating on the real FashionMNIST test set.

Scope (per tech_spec.md section 6): evaluate_checkpoint and save_results_csv
are exercised directly against a minimal checkpoint (the smallest registered
model, compact_separable_cnn) and a tiny 2-batch synthetic loader, so these
tests run in well under a second and never trigger a FashionMNIST download.
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import eval_partA
from models import build_model  # resolvable once eval_partA's own sys.path insertion has run


def _make_tiny_loader(num_batches: int = 2, batch_size: int = 4) -> DataLoader:
    num_samples = num_batches * batch_size
    images = torch.randn(num_samples, 1, 28, 28)
    labels = torch.randint(0, 10, (num_samples,))
    return DataLoader(TensorDataset(images, labels), batch_size=batch_size, shuffle=False)


def _write_minimal_checkpoint(path: Path, model_name: str = "compact_separable_cnn") -> None:
    model = build_model(model_name)
    torch.save({"model_name": model_name, "model_state_dict": model.state_dict()}, path)


class TestProducesResultsCsv:
    def test_creates_results_partA_results_csv(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        checkpoint_path = tmp_path / "partA_compact_separable_cnn_best.pth"
        _write_minimal_checkpoint(checkpoint_path)
        loader = _make_tiny_loader()
        device = torch.device("cpu")

        row = eval_partA.evaluate_checkpoint(str(checkpoint_path), loader, device)
        eval_partA.save_results_csv([row], eval_partA.DEFAULT_RESULTS_PATH)

        results_path = tmp_path / "results" / "partA_results.csv"
        assert results_path.exists()

    def test_creates_results_directory_if_missing(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert not (tmp_path / "results").exists()
        checkpoint_path = tmp_path / "partA_compact_separable_cnn_best.pth"
        _write_minimal_checkpoint(checkpoint_path)
        loader = _make_tiny_loader()
        device = torch.device("cpu")

        row = eval_partA.evaluate_checkpoint(str(checkpoint_path), loader, device)
        eval_partA.save_results_csv([row], eval_partA.DEFAULT_RESULTS_PATH)

        assert (tmp_path / "results").is_dir()


class TestCsvColumns:
    def test_csv_contains_required_columns(self, tmp_path):
        checkpoint_path = tmp_path / "partA_compact_separable_cnn_best.pth"
        _write_minimal_checkpoint(checkpoint_path)
        loader = _make_tiny_loader()
        device = torch.device("cpu")
        row = eval_partA.evaluate_checkpoint(str(checkpoint_path), loader, device)

        results_path = tmp_path / "results" / "partA_results.csv"
        eval_partA.save_results_csv([row], str(results_path))

        with open(results_path, newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            fieldnames = reader.fieldnames
            rows = list(reader)

        for required_column in ("model", "accuracy", "macro_f1", "param_count", "flops"):
            assert required_column in fieldnames
        assert len(rows) == 1


class TestMetricRanges:
    @pytest.fixture
    def result_row(self, tmp_path):
        checkpoint_path = tmp_path / "partA_compact_separable_cnn_best.pth"
        _write_minimal_checkpoint(checkpoint_path)
        loader = _make_tiny_loader()
        device = torch.device("cpu")
        return eval_partA.evaluate_checkpoint(str(checkpoint_path), loader, device)

    def test_accuracy_is_between_0_and_1(self, result_row):
        assert 0.0 <= result_row["accuracy"] <= 1.0

    def test_macro_f1_is_between_0_and_1(self, result_row):
        assert 0.0 <= result_row["macro_f1"] <= 1.0

    def test_param_count_is_a_positive_integer(self, result_row):
        assert isinstance(result_row["param_count"], int)
        assert result_row["param_count"] > 0

    def test_flops_is_a_positive_number(self, result_row):
        assert isinstance(result_row["flops"], (int, float))
        assert result_row["flops"] > 0
