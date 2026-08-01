"""
Part B qualitative embedding-space visualisation: t-SNE scatter plot of the
retrieval embeddings, coloured by class, per tech_spec.md section 10 and
design_spec.md section 5.5. This plot is the primary qualitative evidence for
whether the retrieval model learned meaningful similarity.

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
import numpy as np
import torch
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader

from config import SEED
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


def compute_tsne(embeddings: torch.Tensor, seed: int = SEED) -> np.ndarray:
    """t-SNE to 2 dimensions. Perplexity is clamped below n_samples so this stays valid for small inputs."""
    n_samples = embeddings.shape[0]
    perplexity = max(2, min(30, n_samples - 1))
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=seed)
    return tsne.fit_transform(embeddings.numpy())


def plot_tsne(coords_2d: np.ndarray, labels: np.ndarray, output_path: str) -> None:
    """Scatter plot, one colour per class, legend using FashionMNIST class names."""
    fig, ax = plt.subplots(figsize=(8, 8))
    cmap = plt.get_cmap("tab10")

    for class_index, class_name in enumerate(FASHION_MNIST_CLASSES):
        mask = labels == class_index
        ax.scatter(coords_2d[mask, 0], coords_2d[mask, 1], s=8, color=cmap(class_index), label=class_name)

    ax.set_title("t-SNE of Part B retrieval embeddings")
    ax.legend(loc="best", fontsize="small", markerscale=2)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def generate_embedding_figure(checkpoint_path: str, n_samples: int, output_path: str, device: torch.device) -> None:
    model = load_retrieval_model(checkpoint_path, device)
    loader = get_eval_loader()
    embeddings, labels = build_gallery(model, loader, device)

    embeddings = embeddings[:n_samples]
    labels = labels[:n_samples]

    coords_2d = compute_tsne(embeddings)
    plot_tsne(coords_2d, labels.numpy(), output_path)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualise the Part B embedding space with t-SNE.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--output", type=str, default="results/figures/tsne_embeddings.png")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    device = torch.device(args.device)

    generate_embedding_figure(args.checkpoint, args.n_samples, args.output, device)
    print(f"saved t-SNE figure to {args.output}")


if __name__ == "__main__":
    main()
