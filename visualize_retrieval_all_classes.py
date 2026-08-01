"""
Combined retrieval example grid: one query per FashionMNIST class (10 rows)
and its top-k nearest neighbours, all in a single PNG.

Reuses eval_partB.py's load_retrieval_model/build_gallery and
visualize_retrieval.py's top_k_neighbour_indices/FASHION_MNIST_CLASSES
rather than re-implementing checkpoint loading, embedding extraction, or
neighbour ranking. visualize_retrieval.py itself stays fixed to its
single-query --query-index CLI contract (tech_spec.md section 9); this is a
separate utility for the "all classes at a glance" view.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from eval_partB import build_gallery, load_retrieval_model
from visualize_retrieval import FASHION_MNIST_CLASSES, get_eval_loader, top_k_neighbour_indices


def build_all_classes_grid(
    checkpoint_path: str,
    top_k: int,
    output_path: str,
    device: torch.device,
    show_similarity: bool = True,
    class_indices: list[int] | None = None,
    dpi: int = 150,
) -> None:
    """
    class_indices: which FASHION_MNIST_CLASSES indices to include as rows,
    in order (default: all 10). dpi: output image resolution — higher than
    matplotlib's default so images stay sharp instead of blurry when this
    figure gets scaled up or embedded in a report.
    """
    model = load_retrieval_model(checkpoint_path, device)
    loader = get_eval_loader()
    embeddings, labels = build_gallery(model, loader, device)
    dataset = loader.dataset

    row_classes = class_indices if class_indices is not None else list(range(len(FASHION_MNIST_CLASSES)))
    fig, axes = plt.subplots(
        len(row_classes), top_k + 1, figsize=(2.8 * (top_k + 1), 3.2 * len(row_classes)), squeeze=False
    )

    for row_position, class_index in enumerate(row_classes):
        query_index = int((labels == class_index).nonzero(as_tuple=True)[0][0].item())
        neighbour_indices = top_k_neighbour_indices(embeddings, query_index, top_k)
        similarities = embeddings[neighbour_indices] @ embeddings[query_index]

        row = axes[row_position]
        query_image, _ = dataset[query_index]
        row[0].imshow(query_image.squeeze(), cmap="gray", interpolation="nearest")
        row[0].set_title(f"query\n{FASHION_MNIST_CLASSES[class_index]}", fontsize=11)
        row[0].set_xticks([])
        row[0].set_yticks([])

        for col, (index, similarity) in enumerate(zip(neighbour_indices, similarities), start=1):
            neighbour_label = int(labels[index].item())
            image, _ = dataset[int(index)]

            ax = row[col]
            ax.imshow(image.squeeze(), cmap="gray", interpolation="nearest")
            border_color = "green" if neighbour_label == class_index else "red"
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(4)
            ax.set_xticks([])
            ax.set_yticks([])
            title = FASHION_MNIST_CLASSES[neighbour_label]
            if show_similarity:
                title += f"\nsim={similarity:.2f}"
            ax.set_title(title, fontsize=11)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build one combined retrieval example grid, one query per FashionMNIST class."
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=str, default="results/figures/retrieval_all_classes.png")
    parser.add_argument("--hide-similarity", action="store_true", help="omit the sim=X.XX label, show only the class name")
    parser.add_argument(
        "--classes",
        type=str,
        default=None,
        help="comma-separated subset of FASHION_MNIST_CLASSES names to include as rows, e.g. "
        '"Trouser,Dress,Sneaker,Bag,Pullover" (default: all 10)',
    )
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    device = torch.device(args.device)

    class_indices = None
    if args.classes:
        requested = [name.strip() for name in args.classes.split(",")]
        class_indices = [FASHION_MNIST_CLASSES.index(name) for name in requested]

    build_all_classes_grid(
        args.checkpoint,
        args.top_k,
        args.output,
        device,
        show_similarity=not args.hide_similarity,
        class_indices=class_indices,
        dpi=args.dpi,
    )
    print(f"saved combined retrieval grid to {args.output}")


if __name__ == "__main__":
    main()
