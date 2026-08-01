"""
Part C knowledge distillation: distils a frozen Part B retrieval teacher into
a CompactSeparableCNN student trained from scratch, per tech_spec.md
section 12 and design_spec.md section 6.2.

Reuses eval_partB.py's load_retrieval_model (teacher) and
prune_partC.py's evaluate_recall_at_1 (student monitoring) rather than
re-implementing checkpoint loading or retrieval evaluation. The student is a
fresh RetrievalModel(CompactSeparableCNN(embedding_dim=...)) — architecturally
different from the teacher, so it has no compatible pretrained weights to
inherit and is trained entirely from its own random initialisation.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from config import DISTILL_ALPHA
from data import get_metric_dataloader, get_retrieval_eval_dataloader
from eval_partB import load_retrieval_model
from models import RetrievalModel, build_model
from prune_partC import evaluate_recall_at_1
from train_partA import save_checkpoint

RESULTS_FIELDNAMES = ["epoch", "student_recall@1", "distill_loss"]
DEFAULT_RESULTS_PATH = "results/partC_distill_results.csv"
STUDENT_MODEL_NAME = "compact_separable_cnn"


def distillation_loss(
    student_embeddings: torch.Tensor,
    teacher_embeddings: torch.Tensor,
    alpha: float = 1.0,
) -> torch.Tensor:
    """
    Loss = alpha * (1 - cosine_similarity(student, teacher)).mean().
    Ranges [0, 2*alpha]: 0 when embeddings point the same direction, 2*alpha
    when they point in opposite directions.
    """
    return alpha * (1.0 - F.cosine_similarity(student_embeddings, teacher_embeddings, dim=1)).mean()


def _extract_images_from_batch(batch: tuple, loss_type: str) -> torch.Tensor:
    """
    get_metric_dataloader batches carry pairing/tripleting structure this
    script doesn't need — only the raw images are used. Triplet batches
    (anchor, positive, negative) are all images; contrastive batches
    (image_a, image_b, target) have a non-image target as the last element.
    """
    if loss_type == "triplet":
        anchor, positive, negative = batch
        return torch.cat([anchor, positive, negative], dim=0)
    image_a, image_b, _target = batch
    return torch.cat([image_a, image_b], dim=0)


def train_one_epoch_distill(
    student: nn.Module,
    teacher: nn.Module,
    loader: DataLoader,
    optimizer: Optimizer,
    alpha: float,
    loss_type: str,
    device: torch.device,
) -> dict:
    """Returns {"loss": float}"""
    student.train()
    teacher.eval()
    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        images = _extract_images_from_batch(batch, loss_type).to(device)

        optimizer.zero_grad()
        student_embeddings = student(images)
        with torch.no_grad():
            teacher_embeddings = teacher(images)

        loss = distillation_loss(student_embeddings, teacher_embeddings, alpha=alpha)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return {"loss": total_loss / total_samples}


def save_results_csv(rows: list[dict], path: str) -> None:
    """Creates the parent directory if needed; appends to an existing CSV, writing the header only once."""
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path_obj.exists()

    with open(path_obj, "a", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=RESULTS_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Distil a frozen Part B retrieval teacher into a CompactSeparableCNN student."
    )
    parser.add_argument("--teacher-checkpoint", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=DISTILL_ALPHA)
    parser.add_argument("--output-dir", type=str, default="checkpoints")
    parser.add_argument("--results-path", type=str, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    device = torch.device(args.device)

    checkpoint = torch.load(args.teacher_checkpoint, map_location=device)
    loss_type = checkpoint["loss_type"]
    embedding_dim = checkpoint["embedding_dim"]

    teacher = load_retrieval_model(args.teacher_checkpoint, device)
    for param in teacher.parameters():
        param.requires_grad_(False)
    teacher.eval()

    student = RetrievalModel(build_model(STUDENT_MODEL_NAME, embedding_dim=embedding_dim)).to(device)

    train_loader = get_metric_dataloader(loss_name=loss_type)
    eval_loader = get_retrieval_eval_dataloader()
    optimizer = torch.optim.Adam(student.parameters(), lr=args.lr)

    checkpoint_path = Path(args.output_dir) / "partC_student_best.pth"
    best_recall_at_1 = -1.0
    results_rows = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch_distill(student, teacher, train_loader, optimizer, args.alpha, loss_type, device)
        recall_at_1 = evaluate_recall_at_1(student, eval_loader, device)

        print(
            f"epoch {epoch}/{args.epochs} distill_loss={train_metrics['loss']:.4f} "
            f"student_recall@1={recall_at_1:.4f}"
        )
        results_rows.append({"epoch": epoch, "student_recall@1": recall_at_1, "distill_loss": train_metrics["loss"]})

        if recall_at_1 > best_recall_at_1:
            best_recall_at_1 = recall_at_1
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_name": STUDENT_MODEL_NAME,
                    "loss_type": loss_type,
                    "embedding_dim": embedding_dim,
                    "model_state_dict": student.state_dict(),
                    "recall_at_1": recall_at_1,
                },
                str(checkpoint_path),
            )
            print(f"  -> new best student recall@1={best_recall_at_1:.4f}, saved checkpoint to {checkpoint_path}")

    save_results_csv(results_rows, args.results_path)
    print(f"results saved to {args.results_path}")


if __name__ == "__main__":
    main()
