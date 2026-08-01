"""
Part D evaluation entry point: compares the normal (Part B) and robust
(Part D) retrieval models on a clean test setting and each corruption type
separately, per tech_spec.md section 14 and design_spec.md section 7.3.

Reuses eval_partB.py's load_retrieval_model/build_gallery/recall_at_k
directly rather than re-implementing checkpoint loading or retrieval
evaluation. Corruptions (src/transforms.py) are applied only to query
images; the gallery is built once per model from clean images and reused,
unmodified, across every setting for that model.

Note on self-exclusion: for a corrupted setting, the query embeddings and
the clean gallery embeddings are numerically different tensors, but they are
still index-aligned (row i in both comes from the same original eval-pool
image). recall_at_k's exclude_self=True masks the diagonal (query i vs
gallery i), which is exactly "skip a query matching itself in the gallery" —
so exclude_self=True is used for every setting, clean or corrupted.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import torch
from torch.utils.data import DataLoader

from config import CORRUPTION_SEVERITY
from data import get_retrieval_eval_dataloader
from eval_partB import build_gallery, load_retrieval_model, recall_at_k
from models import RetrievalModel
from transforms import CORRUPTION_TYPES, get_corruption_transform

RESULTS_FIELDNAMES = ["model", "setting", "recall@1", "recall@5"]
DEFAULT_RESULTS_PATH = "results/partD_results.csv"
CORRUPTED_AVG_SETTING = "corrupted_avg"


@torch.no_grad()
def build_corrupted_query_embeddings(
    model: RetrievalModel,
    loader: DataLoader,
    corruption_type: str,
    severity: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Like build_gallery, but applies get_corruption_transform(corruption_type, severity)
    independently to each image before embedding it (each image gets its own
    random draw, not one shared draw for the whole batch). Returns
    (embeddings, labels) index-aligned with the loader's iteration order, the
    same as build_gallery on the same loader.
    """
    model.eval()
    transform = get_corruption_transform(corruption_type, severity)
    embeddings_list = []
    labels_list = []

    for images, labels in loader:
        corrupted_images = torch.stack([transform(image) for image in images]).to(device)
        embeddings_list.append(model(corrupted_images).cpu())
        labels_list.append(labels)

    return torch.cat(embeddings_list, dim=0), torch.cat(labels_list, dim=0)


def evaluate_model_across_settings(
    model_label: str,
    model: RetrievalModel,
    loader: DataLoader,
    device: torch.device,
    severity: int = CORRUPTION_SEVERITY,
) -> list[dict]:
    """
    Evaluates one model on the clean setting and every corruption type in
    CORRUPTION_TYPES, then appends a corrupted_avg row (mean Recall@1/@5
    across only the corruption-type rows, excluding clean).

    model_label: "normal" or "robust" — the label used in the results table.
    """
    gallery_embeddings, gallery_labels = build_gallery(model, loader, device)

    rows = []
    recall_1_values = []
    recall_5_values = []

    clean_recall_1 = recall_at_k(gallery_embeddings, gallery_labels, gallery_embeddings, gallery_labels, k=1, exclude_self=True)
    clean_recall_5 = recall_at_k(gallery_embeddings, gallery_labels, gallery_embeddings, gallery_labels, k=5, exclude_self=True)
    rows.append({"model": model_label, "setting": "clean", "recall@1": clean_recall_1, "recall@5": clean_recall_5})

    for corruption_type in CORRUPTION_TYPES:
        query_embeddings, query_labels = build_corrupted_query_embeddings(model, loader, corruption_type, severity, device)
        recall_1 = recall_at_k(query_embeddings, query_labels, gallery_embeddings, gallery_labels, k=1, exclude_self=True)
        recall_5 = recall_at_k(query_embeddings, query_labels, gallery_embeddings, gallery_labels, k=5, exclude_self=True)
        rows.append({"model": model_label, "setting": corruption_type, "recall@1": recall_1, "recall@5": recall_5})
        recall_1_values.append(recall_1)
        recall_5_values.append(recall_5)

    rows.append(
        {
            "model": model_label,
            "setting": CORRUPTED_AVG_SETTING,
            "recall@1": sum(recall_1_values) / len(recall_1_values),
            "recall@5": sum(recall_5_values) / len(recall_5_values),
        }
    )
    return rows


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
        description="Evaluate the normal (Part B) and robust (Part D) retrieval models on clean and corrupted queries."
    )
    parser.add_argument("--normal-checkpoint", type=str, required=True)
    parser.add_argument("--robust-checkpoint", type=str, required=True)
    parser.add_argument("--severity", type=int, default=CORRUPTION_SEVERITY)
    parser.add_argument("--results-path", type=str, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    device = torch.device(args.device)

    eval_loader = get_retrieval_eval_dataloader()

    normal_model = load_retrieval_model(args.normal_checkpoint, device)
    robust_model = load_retrieval_model(args.robust_checkpoint, device)

    all_rows = []
    all_rows.extend(evaluate_model_across_settings("normal", normal_model, eval_loader, device, args.severity))
    all_rows.extend(evaluate_model_across_settings("robust", robust_model, eval_loader, device, args.severity))

    for row in all_rows:
        print(f"model={row['model']:<7} setting={row['setting']:<15} recall@1={row['recall@1']:.4f} recall@5={row['recall@5']:.4f}")

    save_results_csv(all_rows, args.results_path)
    print(f"results saved to {args.results_path}")


if __name__ == "__main__":
    main()
