"""
Part B training entry point: initialises a retrieval (embedding) model from a
selected Part A checkpoint and trains it for metric learning, per
tech_spec.md section 7 and design_spec.md section 5.3.

Training batches are class-balanced (via samplers.BalancedBatchSampler) over
the (image, label) pairs already exposed as TripletFashionDataset.base /
ContrastiveFashionDataset.base in src/data.py, which src/losses.py's
TripletLoss/ContrastiveLoss then mine online within each batch — this is the
"batch_hard"/"all_pairs" calling convention from tech_spec.md section 4, not
data.py's own pre-formed triplet/pair calling convention.

Checkpoint selection is keyed on a per-epoch monitoring Recall@1 computed
against get_retrieval_eval_dataloader() (leave-one-out, cosine similarity —
embeddings are already L2-normalised by RetrievalModel), not training loss.
This is informational monitoring; eval_partB.py computes the final reported
retrieval metrics on the full eval set.
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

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
from models import RetrievalModel
from samplers import BalancedBatchSampler
from train_partA import save_checkpoint

LOSS_CHOICES = ("triplet", "contrastive")


def build_retrieval_model(checkpoint_path: str, embedding_dim: int) -> RetrievalModel:
    """
    Reads model_name from the Part A checkpoint dict, then delegates all
    weight loading to RetrievalModel.from_checkpoint (backbone weights
    transferred, embedding head freshly initialised).
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_name = checkpoint["model_name"]
    return RetrievalModel.from_checkpoint(checkpoint_path, model_name, embedding_dim)


def train_one_epoch_metric(
    model: RetrievalModel,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
) -> dict:
    """
    Returns {"loss": float} for ContrastiveLoss, or
    {"loss": float, "num_valid_triplets": int} for TripletLoss.
    """
    model.train()
    total_loss = 0.0
    total_samples = 0
    total_valid_triplets = 0
    is_triplet_loss = isinstance(loss_fn, TripletLoss)

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        embeddings = model(images)

        if is_triplet_loss:
            loss, aux = loss_fn(embeddings, labels)
            total_valid_triplets += aux["num_valid_triplets"]
        else:
            loss = loss_fn(embeddings, labels)

        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    result = {"loss": total_loss / total_samples}
    if is_triplet_loss:
        result["num_valid_triplets"] = total_valid_triplets
    return result


@torch.no_grad()
def evaluate_recall_at_1(model: RetrievalModel, loader: DataLoader, device: torch.device) -> float:
    """
    Leave-one-out Recall@1: for each item, its nearest other item (by cosine
    similarity — embeddings are L2-normalised) must share its label.
    """
    model.eval()
    embeddings_list = []
    labels_list = []

    for images, labels in loader:
        images = images.to(device)
        embeddings_list.append(model(images).cpu())
        labels_list.append(labels)

    embeddings = torch.cat(embeddings_list, dim=0)
    labels = torch.cat(labels_list, dim=0)

    similarity = embeddings @ embeddings.t()
    similarity.fill_diagonal_(float("-inf"))
    nearest_indices = similarity.argmax(dim=1)
    return (labels[nearest_indices] == labels).float().mean().item()


def build_checkpoint_state(
    epoch: int,
    backbone_model_name: str,
    loss_type: str,
    embedding_dim: int,
    model: RetrievalModel,
    optimizer: Optimizer,
    recall_at_1: float,
    config_snapshot: dict,
) -> dict:
    """
    Assembles the Part B checkpoint dict, saved via train_partA.save_checkpoint.
    Contains at minimum: epoch, model_name, loss_type, model_state_dict, recall_at_1.
    """
    return {
        "epoch": epoch,
        "model_name": backbone_model_name,
        "loss_type": loss_type,
        "embedding_dim": embedding_dim,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "recall_at_1": recall_at_1,
        "config": config_snapshot,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a Part B retrieval (embedding) model, initialised from a Part A checkpoint."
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

    model = build_retrieval_model(args.backbone_checkpoint, args.embedding_dim).to(device)
    backbone_model_name = torch.load(args.backbone_checkpoint, map_location="cpu")["model_name"]

    if args.loss == "triplet":
        loss_fn = TripletLoss(margin=TRIPLET_MARGIN)
        metric_dataset = TripletFashionDataset(train=True)
    else:
        loss_fn = ContrastiveLoss(margin=CONTRASTIVE_MARGIN)
        metric_dataset = ContrastiveFashionDataset(train=True)

    n_samples = METRIC_BATCH_SIZE // args.n_classes
    sampler = BalancedBatchSampler(metric_dataset.targets, n_classes=args.n_classes, n_samples=n_samples, seed=SEED)
    train_loader = DataLoader(metric_dataset.base, batch_sampler=sampler)

    eval_loader = get_retrieval_eval_dataloader()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    checkpoint_path = Path(args.output_dir) / f"partB_{args.loss}_best.pth"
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
