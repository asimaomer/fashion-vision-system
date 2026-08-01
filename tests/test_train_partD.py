"""
Tests for train_partD_robust.py.

Scope (per tech_spec.md section 13): the augmentation stack is inspected
directly; the Part-A-checkpoint-loading behaviour reuses (and is verified
against) train_partB.py's own build_retrieval_model; and a full main() run
is exercised with monkeypatched data sources (synthetic FashionMNIST-shaped
tensors, no real dataset) to confirm the checkpoint-naming/non-overwrite
behaviour end to end.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader, TensorDataset

import train_partB
import train_partD_robust
from models import RetrievalModel, build_model


class TestRobustAugmentationStackComposition:
    def test_contains_at_least_4_different_transform_types(self):
        transform_types = {type(t) for t in train_partD_robust.ROBUST_TRAIN_TRANSFORMS.transforms}

        assert len(transform_types) >= 4


class TestRobustStackDiffersFromStandard:
    def test_robust_output_differs_from_unaugmented_image(self):
        # train_partB.py applies no augmentation at all to training images
        # (data.py only ever applies ToTensor()) — that is the "standard"
        # stack being compared against here.
        torch.manual_seed(0)
        image = torch.rand(1, 28, 28)
        standard_output = image.clone()

        max_difference = 0.0
        for _ in range(5):
            robust_output = train_partD_robust.ROBUST_TRAIN_TRANSFORMS(image.clone())
            max_difference = max(max_difference, (robust_output - standard_output).abs().mean().item())

        assert max_difference > 0.01


class TestLoadsFromPartACheckpoint:
    def test_reuses_train_partB_build_retrieval_model(self):
        # The defining "only difference is the augmentation stack" claim: the
        # exact same Part-A-checkpoint loader as train_partB.py is reused,
        # not a re-implementation.
        assert train_partD_robust.build_retrieval_model is train_partB.build_retrieval_model

    def test_loads_a_part_a_style_checkpoint(self, tmp_path):
        # A Part A checkpoint stores a bare backbone's state dict (classifier
        # head shaped for num_classes, not embedding_dim) and has no
        # "embedding_dim"/"loss_type" keys — unlike a Part B checkpoint.
        model_name = "compact_separable_cnn"
        backbone = build_model(model_name, num_classes=10)
        checkpoint_path = tmp_path / "partA_compact_separable_cnn_best.pth"
        torch.save({"model_name": model_name, "model_state_dict": backbone.state_dict()}, checkpoint_path)

        model = train_partD_robust.build_retrieval_model(str(checkpoint_path), embedding_dim=16)

        assert isinstance(model, RetrievalModel)
        out = model(torch.randn(3, 1, 28, 28))
        assert out.shape == (3, 16)


class TestCheckpointSavedSeparatelyFromPartB:
    def test_saves_partD_robust_best_without_overwriting_existing_partB_checkpoint(self, tmp_path, monkeypatch):
        output_dir = tmp_path / "checkpoints"
        output_dir.mkdir()

        # A pre-existing Part B checkpoint that must survive untouched.
        existing_partb_path = output_dir / "partB_triplet_best.pth"
        torch.save({"marker": "part-b-checkpoint", "model_state_dict": {}}, existing_partb_path)
        original_mtime = existing_partb_path.stat().st_mtime_ns

        # Part-A-style backbone checkpoint to initialise from.
        backbone_checkpoint_path = tmp_path / "partA_compact_separable_cnn_best.pth"
        backbone = build_model("compact_separable_cnn", num_classes=10)
        torch.save(
            {"model_name": "compact_separable_cnn", "model_state_dict": backbone.state_dict()},
            backbone_checkpoint_path,
        )

        # Synthetic metric-learning dataset: 4 classes x 16 samples, so a
        # single balanced batch (--n-classes 4) covers the whole "epoch".
        class _FakeMetricDataset:
            def __init__(self, train: bool = True) -> None:
                self.targets = [label for label in range(4) for _ in range(16)]
                self.base = [(torch.rand(1, 28, 28), label) for label in self.targets]

        monkeypatch.setattr(train_partD_robust, "TripletFashionDataset", _FakeMetricDataset)

        # Synthetic retrieval eval loader, bypassing the real FashionMNIST-based one.
        eval_loader = DataLoader(
            TensorDataset(torch.rand(20, 1, 28, 28), torch.randint(0, 10, (20,))), batch_size=8
        )
        monkeypatch.setattr(train_partD_robust, "get_retrieval_eval_dataloader", lambda batch_size=256: eval_loader)

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "train_partD_robust.py",
                "--backbone-checkpoint", str(backbone_checkpoint_path),
                "--loss", "triplet",
                "--epochs", "1",
                "--embedding-dim", "16",
                "--n-classes", "4",
                "--output-dir", str(output_dir),
                "--device", "cpu",
            ],
        )

        train_partD_robust.main()

        new_checkpoint_path = output_dir / "partD_robust_best.pth"
        assert new_checkpoint_path.exists()

        # Part B's checkpoint must be byte-for-byte untouched.
        assert existing_partb_path.stat().st_mtime_ns == original_mtime
        reloaded_partb = torch.load(existing_partb_path)
        assert reloaded_partb["marker"] == "part-b-checkpoint"
