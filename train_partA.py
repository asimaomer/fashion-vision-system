"""
Part A training entry point: trains StandardCNN or SeparableCNN on the shared
FashionMNIST classification protocol, per tech_spec.md section 5 and
design_spec.md section 4.2.

CLI-facing model names are "standard"/"separable" (this module's own
vocabulary; config.py defines neither name). They are mapped to the real
model registry names in config.PART_A_MODELS ("cnn"/"separable_cnn", the
names build_model() and downstream Part B/C/D scripts actually expect) rather
than hardcoding those registry strings here.
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import torch
from sklearn.metrics import f1_score
from thop import profile
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from config import (
    CLASSIFICATION_BATCH_SIZE,
    CLASSIFICATION_TRAIN_SIZE,
    CLASSIFICATION_VAL_SIZE,
    PART_A_MODELS,
    SEED,
)
from data import get_classification_dataloaders
from models import build_model

CLI_MODEL_CHOICES = ("standard", "separable")
MODEL_NAME_BY_CLI_CHOICE = dict(zip(CLI_MODEL_CHOICES, PART_A_MODELS))


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
) -> dict:
    """Returns {"loss": float, "acc": float}"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += batch_size

    return {"loss": total_loss / total, "acc": correct / total}


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """Returns {"loss": float, "acc": float, "macro_f1": float}"""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            predictions = outputs.argmax(dim=1)

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            correct += (predictions == labels).sum().item()
            total += batch_size
            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    macro_f1 = f1_score(all_labels, all_predictions, average="macro")
    return {"loss": total_loss / total, "acc": correct / total, "macro_f1": macro_f1}


def count_parameters(model: nn.Module) -> int:
    """Returns total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_flops(model: nn.Module, input_size: tuple = (1, 1, 28, 28)) -> float:
    """Returns FLOPs (2 * MACs) for one forward pass on a zero input of input_size."""
    device = next(model.parameters()).device
    dummy_input = torch.zeros(input_size, device=device)
    macs, _ = profile(model, inputs=(dummy_input,), verbose=False)
    return 2.0 * macs


def save_checkpoint(state: dict, path: str) -> None:
    """
    state must contain at minimum:
    {
      "epoch": int,
      "model_name": str,        # "cnn" or "separable_cnn"
      "model_state_dict": dict,
      "optimizer_state_dict": dict,
      "val_acc": float,
      "val_f1": float,
      "config": dict,
    }
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a Part A backbone on FashionMNIST classification.")
    parser.add_argument("--model", choices=CLI_MODEL_CHOICES, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=CLASSIFICATION_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output-dir", type=str, default="checkpoints")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device(args.device)
    model_name = MODEL_NAME_BY_CLI_CHOICE[args.model]

    # train_size/val_size/seed are left at their config.py defaults so the
    # classification split stays fixed across students regardless of --seed.
    train_loader, val_loader, test_loader = get_classification_dataloaders(batch_size=args.batch_size)

    model = build_model(model_name).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    checkpoint_path = Path(args.output_dir) / f"partA_{model_name}_best.pth"
    best_val_acc = -1.0

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch)
        val_metrics = evaluate(model, val_loader, device)
        scheduler.step()

        print(
            f"epoch {epoch}/{args.epochs} "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['acc']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["acc"] > best_val_acc:
            best_val_acc = val_metrics["acc"]
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_name": model_name,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_metrics["acc"],
                    "val_f1": val_metrics["macro_f1"],
                    "embedding_dim": None,
                    "config": {
                        "seed": SEED,
                        "classification_train_size": CLASSIFICATION_TRAIN_SIZE,
                        "classification_val_size": CLASSIFICATION_VAL_SIZE,
                        "args": vars(args),
                    },
                },
                str(checkpoint_path),
            )
            print(f"  -> new best val_acc={best_val_acc:.4f}, saved checkpoint to {checkpoint_path}")

    test_metrics = evaluate(model, test_loader, device)
    print(
        f"final test evaluation: test_loss={test_metrics['loss']:.4f} "
        f"test_acc={test_metrics['acc']:.4f} test_macro_f1={test_metrics['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
