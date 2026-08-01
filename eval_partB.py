"""
Part B evaluation entry point: loads a trained retrieval checkpoint, builds a
gallery of embeddings, and reports Recall@1/Recall@5, per tech_spec.md
section 8.

Loads the *full* state dict of a Part B checkpoint (backbone + trained
embedding head) — unlike RetrievalModel.from_checkpoint, which is for the
partial Part-A-to-Part-B initialisation done in train_partB.py and would
discard the already-trained embedding head here.

data.py only exposes one fixed retrieval eval subset
(get_retrieval_eval_dataloader), not a separate val/test split. To support
--split without modifying src/data.py, that fixed subset is deterministically
halved here: the first half is "val", the second half is "test".
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import torch
from torch.utils.data import DataLoader, Subset

from data import get_retrieval_eval_dataloader
from models import RetrievalModel, build_model

RESULTS_FIELDNAMES = ["checkpoint", "split", "recall@1", "recall@5"]
DEFAULT_RESULTS_PATH = "results/partB_results.csv"
SPLIT_CHOICES = ("val", "test")


def load_retrieval_model(checkpoint_path: str, device: torch.device) -> RetrievalModel:
    """
    Loads a fully-trained Part B checkpoint. Unlike RetrievalModel.from_checkpoint
    (which skips head.* keys for Part-A-to-Part-B initialisation), this loads
    the complete state dict, including the trained embedding head.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    backbone = build_model(checkpoint["model_name"], embedding_dim=checkpoint["embedding_dim"])
    model = RetrievalModel(backbone)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device)


def get_eval_loader_for_split(split: str, batch_size: int = 256) -> DataLoader:
    """
    Deterministically halves the single fixed retrieval eval subset from
    get_retrieval_eval_dataloader() into val/test, without modifying
    src/data.py: indices [0:half) -> "val", [half:end) -> "test".
    """
    full_dataset = get_retrieval_eval_dataloader(batch_size=batch_size).dataset
    half = len(full_dataset) // 2
    indices = range(0, half) if split == "val" else range(half, len(full_dataset))
    return DataLoader(Subset(full_dataset, list(indices)), batch_size=batch_size, shuffle=False)


def build_gallery(
    model: RetrievalModel,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
        embeddings: (N, D)
        labels:     (N,)
    """
    model.eval()
    embeddings_list = []
    labels_list = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            embeddings_list.append(model(images).cpu())
            labels_list.append(labels)

    return torch.cat(embeddings_list, dim=0), torch.cat(labels_list, dim=0)


def recall_at_k(
    query_embeddings: torch.Tensor,
    query_labels: torch.Tensor,
    gallery_embeddings: torch.Tensor,
    gallery_labels: torch.Tensor,
    k: int,
    exclude_self: bool = True,
) -> float:
    """
    Ranks gallery items by cosine similarity (embeddings are L2-normalised,
    so cosine similarity == dot product); excludes the query's own index from
    its own ranking when exclude_self=True (leave-one-out — requires the
    query pool and gallery pool to be the same, index-aligned). Returns the
    fraction of queries for which a gallery item sharing the query's label
    appears in the top-k.
    """
    similarity = query_embeddings @ gallery_embeddings.t()  # (Q, G)

    if exclude_self:
        assert query_embeddings.size(0) == gallery_embeddings.size(0), (
            "exclude_self=True requires the query pool and gallery pool to be the same size"
        )
        self_mask = torch.eye(query_embeddings.size(0), gallery_embeddings.size(0), dtype=torch.bool)
        similarity = similarity.masked_fill(self_mask, float("-inf"))

    top_k_indices = similarity.topk(k, dim=1).indices  # (Q, k)
    top_k_labels = gallery_labels[top_k_indices]  # (Q, k)
    matches = (top_k_labels == query_labels.unsqueeze(1)).any(dim=1)  # (Q,)
    return matches.float().mean().item()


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
    parser = argparse.ArgumentParser(description="Evaluate a Part B retrieval checkpoint's Recall@1/Recall@5.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", choices=SPLIT_CHOICES, default="test")
    parser.add_argument("--results-path", type=str, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    device = torch.device(args.device)

    model = load_retrieval_model(args.checkpoint, device)
    eval_loader = get_eval_loader_for_split(args.split)
    embeddings, labels = build_gallery(model, eval_loader, device)

    recall_1 = recall_at_k(embeddings, labels, embeddings, labels, k=1, exclude_self=True)
    recall_5 = recall_at_k(embeddings, labels, embeddings, labels, k=5, exclude_self=True)

    print(
        f"checkpoint={args.checkpoint} split={args.split} "
        f"recall@1={recall_1:.4f} recall@5={recall_5:.4f}"
    )
    save_results_csv(
        [{"checkpoint": args.checkpoint, "split": args.split, "recall@1": recall_1, "recall@5": recall_5}],
        args.results_path,
    )
    print(f"results saved to {args.results_path}")


if __name__ == "__main__":
    main()
