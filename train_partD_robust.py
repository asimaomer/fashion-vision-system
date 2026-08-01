"""
Part D robust training entry point: identical to train_partB.py's retrieval
training procedure, except training images pass through a stronger
augmentation stack before reaching the model, per tech_spec.md section 13
and design_spec.md section 7.1.

Initialises from the SAME Part A checkpoint used for train_partB.py (Part A
is never retrained here) via the reused build_retrieval_model. Reuses
train_partB.py's train_one_epoch_metric, evaluate_recall_at_1, and
build_checkpoint_state unchanged — the augmentation stack, applied by
wrapping the training dataset (RobustAugmentedDataset) before it reaches the
DataLoader, is the only intended difference from Part B.
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as tv_transforms

from config import (
    CONTRASTIVE_MARGIN,
    EMBEDDING_DIM,
    METRIC_BATCH_SIZE,
    METRIC_TRAIN_SIZE,
    SEED,
    TRIPLET_MARGIN,
)
from data import ContrastiveFashionDataset, TripletFashionDataset, get_retrieval_eval_dataloader
from losses import ContrastiveLoss, TripletLoss
from samplers import BalancedBatchSampler
from train_partA import save_checkpoint
from train_partB import build_checkpoint_state, build_retrieval_model, evaluate_recall_at_1, train_one_epoch_metric
from transforms import AddGaussianNoise

LOSS_CHOICES = ("triplet", "contrastive")

# tech_spec.md section 13's augmentation stack contract. Operates on the
# (1,28,28) [0,1]-range tensors already produced by data.py's ToTensor();
# AddGaussianNoise clamps back to [0,1] so images never leave that range.
ROBUST_TRAIN_TRANSFORMS = tv_transforms.Compose(
    [
        tv_transforms.RandomRotation(degrees=15),
        tv_transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        tv_transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        tv_transforms.ColorJitter(brightness=0.4, contrast=0.4),
        tv_transforms.RandomErasing(p=0.5, scale=(0.02, 0.2)),
        AddGaussianNoise(mean=0.0, std=0.1),
    ]
)


class RobustAugmentedDataset(Dataset):
    """Wraps a base (image, label) dataset, applying `transform` to each image only."""

    def __init__(self, base_dataset: Dataset, transform) -> None:
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int):
        image, label = self.base_dataset[index]
        return self.transform(image), label


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train the Part D robust retrieval model: identical to train_partB.py, initialised from the "
            "same Part A checkpoint, except training images pass through a stronger augmentation stack."
        )
    )
    parser.add_argument("--backbone-checkpoint", type=str, required=True)
    parser.add_argument("--loss", choices=LOSS_CHOICES, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--embedding-dim", type=int, default=EMBEDDING_DIM)
    parser.add_argument("--output-dir", type=str, default="checkpoints")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n-classes", type=int, default=8, help="classes per balanced batch")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device(args.device)

    # Loads directly from the Part A checkpoint — Part A is never retrained here.
    model = build_retrieval_model(args.backbone_checkpoint, args.embedding_dim).to(device)
    backbone_model_name = torch.load(args.backbone_checkpoint, map_location="cpu")["model_name"]

    if args.loss == "triplet":
        loss_fn = TripletLoss(margin=TRIPLET_MARGIN)
        metric_dataset = TripletFashionDataset(train=True)
    else:
        loss_fn = ContrastiveLoss(margin=CONTRASTIVE_MARGIN)
        metric_dataset = ContrastiveFashionDataset(train=True)

    # The only difference from train_partB.py: training images are wrapped
    # with the stronger augmentation stack before batching.
    augmented_base = RobustAugmentedDataset(metric_dataset.base, ROBUST_TRAIN_TRANSFORMS)
    n_samples = METRIC_BATCH_SIZE // args.n_classes
    sampler = BalancedBatchSampler(metric_dataset.targets, n_classes=args.n_classes, n_samples=n_samples, seed=SEED)
    train_loader = DataLoader(augmented_base, batch_sampler=sampler)

    eval_loader = get_retrieval_eval_dataloader()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Fixed filename (not loss-type-parametrized like Part B's), saved
    # separately so it never overwrites checkpoints/partB_{loss_type}_best.pth.
    checkpoint_path = Path(args.output_dir) / "partD_robust_best.pth"
    best_recall_at_1 = -1.0

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch_metric(model, train_loader, loss_fn, optimizer, device)
        recall_at_1 = evaluate_recall_at_1(model, eval_loader, device)

        message = f"epoch {epoch}/{args.epochs} loss={train_metrics['loss']:.4f} recall@1={recall_at_1:.4f}"
        if "num_valid_triplets" in train_metrics:
            message += f" num_valid_triplets={train_metrics['num_valid_triplets']}"
        print(message)

        if recall_at_1 > best_recall_at_1:
            best_recall_at_1 = recall_at_1
            state = build_checkpoint_state(
                epoch=epoch,
                backbone_model_name=backbone_model_name,
                loss_type=args.loss,
                embedding_dim=args.embedding_dim,
                model=model,
                optimizer=optimizer,
                recall_at_1=recall_at_1,
                config_snapshot={
                    "seed": SEED,
                    "metric_train_size": METRIC_TRAIN_SIZE,
                    "args": vars(args),
                },
            )
            save_checkpoint(state, str(checkpoint_path))
            print(f"  -> new best recall@1={best_recall_at_1:.4f}, saved checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    main()
