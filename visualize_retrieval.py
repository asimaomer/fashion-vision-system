"""
Part B qualitative retrieval visualisation: shows a query image alongside its
top-k nearest neighbours in embedding space, per tech_spec.md section 9 and
design_spec.md section 5.5.

Reuses eval_partB.py's load_retrieval_model and build_gallery directly rather
than re-implementing checkpoint loading or embedding extraction.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from data import get_retrieval_eval_dataloader
from eval_partB import build_gallery, load_retrieval_model

FASHION_MNIST_CLASSES = (
    "T-shirt",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)


def get_eval_loader(batch_size: int = 256) -> DataLoader:
    return get_retrieval_eval_dataloader(batch_size=batch_size)


def top_k_neighbour_indices(embeddings: torch.Tensor, query_index: int, k: int) -> torch.Tensor:
    """
    Ranks every gallery item against embeddings[query_index] by cosine
    similarity (embeddings are L2-normalised, so cosine similarity == dot
    product), excluding the query's own index, and returns the top-k indices.
    """
    similarity = embeddings @ embeddings[query_index]
    similarity[query_index] = float("-inf")
    return similarity.topk(k).indices


def plot_retrieval_grid(
    query_image: torch.Tensor,
    query_label: int,
    neighbours: list[tuple[torch.Tensor, int, float]],
    output_path: str,
    show_similarity: bool = True,
) -> None:
    """neighbours: list of (image, label, cosine_similarity), length top_k."""
    num_columns = 1 + len(neighbours)
    fig, axes = plt.subplots(1, num_columns, figsize=(2.2 * num_columns, 2.6))
    if num_columns == 1:
        axes = [axes]

    query_ax = axes[0]
    query_ax.imshow(query_image.squeeze(), cmap="gray")
    query_ax.set_title(f"query\n{FASHION_MNIST_CLASSES[query_label]}", fontsize=9)
    query_ax.set_xticks([])
    query_ax.set_yticks([])

    for ax, (image, label, similarity) in zip(axes[1:], neighbours):
        ax.imshow(image.squeeze(), cmap="gray")
        is_correct = label == query_label
        border_color = "green" if is_correct else "red"
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3)
        ax.set_xticks([])
        ax.set_yticks([])
        title = FASHION_MNIST_CLASSES[label]
        if show_similarity:
            title += f"\nsim={similarity:.2f}"
        ax.set_title(title, fontsize=9)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def generate_retrieval_figure(
    checkpoint_path: str,
    query_index: int,
    top_k: int,
    output_path: str,
    device: torch.device,
    show_similarity: bool = True,
) -> None:
    model = load_retrieval_model(checkpoint_path, device)
    loader = get_eval_loader()
    embeddings, labels = build_gallery(model, loader, device)

    neighbour_indices = top_k_neighbour_indices(embeddings, query_index, top_k)
    similarities = embeddings[neighbour_indices] @ embeddings[query_index]

    dataset = loader.dataset
    query_image, _ = dataset[query_index]
    query_label = int(labels[query_index].item())

    neighbours = [
        (dataset[int(index)][0], int(labels[index].item()), float(similarity))
        for index, similarity in zip(neighbour_indices, similarities)
    ]

    plot_retrieval_grid(query_image, query_label, neighbours, output_path, show_similarity=show_similarity)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualise a query image and its top-k retrieved neighbours.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--query-index", type=int, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--hide-similarity", action="store_true", help="omit the sim=X.XX label, show only the class name")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    device = torch.device(args.device)
    output_path = args.output or f"results/figures/retrieval_{args.query_index}.png"

    generate_retrieval_figure(
        args.checkpoint, args.query_index, args.top_k, output_path, device, show_similarity=not args.hide_similarity
    )
    print(f"saved retrieval figure to {output_path}")


if __name__ == "__main__":
    main()
