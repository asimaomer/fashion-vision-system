"""
Tests for eval_partD.py, using a tiny real embedding model (so corruptions
genuinely change its output) and mocked checkpoint loading / data loader —
no real backbone, checkpoint, or FashionMNIST data.

Scope (per tech_spec.md section 14): evaluate_model_across_settings is
exercised directly for the per-function checks; the full main() CSV-writing
path is exercised with load_retrieval_model and get_retrieval_eval_dataloader
monkeypatched to synthetic equivalents.
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import eval_partD
from transforms import CORRUPTION_TYPES


class _TinyRetrievalModel(nn.Module):
    """Small real embedding model — genuinely responds to input changes, unlike a pure lookup/random stand-in."""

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


def _make_eval_loader(num_samples: int = 20, n_classes: int = 10, batch_size: int = 8) -> DataLoader:
    images = torch.rand(num_samples, 1, 28, 28)
    labels = torch.randint(0, n_classes, (num_samples,))
    return DataLoader(TensorDataset(images, labels), batch_size=batch_size, shuffle=False)


class TestEvaluatesExactly6Settings:
    def test_clean_plus_5_corruption_types(self):
        torch.manual_seed(0)
        model = _TinyRetrievalModel()
        loader = _make_eval_loader()

        rows = eval_partD.evaluate_model_across_settings("normal", model, loader, torch.device("cpu"), severity=1)
        non_avg_settings = [row["setting"] for row in rows if row["setting"] != eval_partD.CORRUPTED_AVG_SETTING]

        assert len(non_avg_settings) == 6
        assert set(non_avg_settings) == {"clean"} | set(CORRUPTION_TYPES)


class TestGalleryNeverCorrupted:
    def test_build_gallery_is_called_exactly_once_per_model(self, monkeypatch):
        torch.manual_seed(0)
        model = _TinyRetrievalModel()
        loader = _make_eval_loader()

        real_build_gallery = eval_partD.build_gallery
        call_count = {"count": 0}

        def counting_build_gallery(*args, **kwargs):
            call_count["count"] += 1
            return real_build_gallery(*args, **kwargs)

        monkeypatch.setattr(eval_partD, "build_gallery", counting_build_gallery)

        eval_partD.evaluate_model_across_settings("normal", model, loader, torch.device("cpu"), severity=1)

        # One gallery built for "clean", reused unchanged for every
        # corruption-type setting — never rebuilt from corrupted images.
        assert call_count["count"] == 1


class TestQueryEmbeddingsDifferFromClean:
    @pytest.mark.parametrize("corruption_type", CORRUPTION_TYPES)
    def test_corrupted_query_embeddings_differ_from_clean(self, corruption_type):
        torch.manual_seed(0)
        model = _TinyRetrievalModel()
        loader = _make_eval_loader()
        device = torch.device("cpu")

        clean_embeddings, _ = eval_partD.build_gallery(model, loader, device)
        corrupted_embeddings, _ = eval_partD.build_corrupted_query_embeddings(
            model, loader, corruption_type, severity=2, device=device
        )

        assert not torch.equal(clean_embeddings, corrupted_embeddings)


class TestResultsCsvColumns:
    @pytest.fixture
    def mocked_main_run(self, tmp_path, monkeypatch):
        torch.manual_seed(0)
        normal_model = _TinyRetrievalModel()
        robust_model = _TinyRetrievalModel()
        checkpoint_to_model = {"normal.pth": normal_model, "robust.pth": robust_model}

        monkeypatch.setattr(
            eval_partD, "load_retrieval_model", lambda checkpoint_path, device: checkpoint_to_model[checkpoint_path]
        )
        monkeypatch.setattr(eval_partD, "get_retrieval_eval_dataloader", lambda batch_size=256: _make_eval_loader())

        results_path = tmp_path / "partD_results.csv"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "eval_partD.py",
                "--normal-checkpoint", "normal.pth",
                "--robust-checkpoint", "robust.pth",
                "--results-path", str(results_path),
                "--device", "cpu",
            ],
        )

        eval_partD.main()
        return results_path

    def test_csv_contains_required_columns(self, mocked_main_run):
        with open(mocked_main_run, newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            fieldnames = reader.fieldnames

        for required_column in ("model", "setting", "recall@1", "recall@5"):
            assert required_column in fieldnames

    def test_both_models_appear_in_csv(self, mocked_main_run):
        with open(mocked_main_run, newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            models_present = {row["model"] for row in reader}

        assert models_present == {"normal", "robust"}


class TestCorruptedAvgIsMeanOfCorruptionRowsOnly:
    @pytest.mark.parametrize("recall_column", ["recall@1", "recall@5"])
    def test_avg_matches_mean_of_5_corruption_rows_excluding_clean(self, recall_column):
        torch.manual_seed(0)
        model = _TinyRetrievalModel()
        loader = _make_eval_loader()

        rows = eval_partD.evaluate_model_across_settings("normal", model, loader, torch.device("cpu"), severity=1)
        by_setting = {row["setting"]: row[recall_column] for row in rows}

        corruption_values = [by_setting[corruption_type] for corruption_type in CORRUPTION_TYPES]
        expected_avg = sum(corruption_values) / len(corruption_values)

        assert by_setting[eval_partD.CORRUPTED_AVG_SETTING] == pytest.approx(expected_avg)

        # Including clean's value would give a different (6-way) average —
        # confirms clean is excluded, not just that the 5-way math is right.
        six_way_avg = sum(corruption_values + [by_setting["clean"]]) / 6
        if six_way_avg != expected_avg:
            assert by_setting[eval_partD.CORRUPTED_AVG_SETTING] != pytest.approx(six_way_avg)
