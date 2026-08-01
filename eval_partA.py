"""
Part A evaluation entry point: loads one or more Part A checkpoints, evaluates
each on the shared FashionMNIST test split, and reports accuracy, macro F1,
parameter count, and FLOPs, per tech_spec.md section 6 and design_spec.md
section 4.3.

Reuses train_partA.py's evaluate/count_parameters/compute_flops directly
rather than re-implementing evaluation or FLOPs measurement, and
src/data.py's get_classification_dataloaders directly rather than
re-implementing data loading.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import torch
from torch.utils.data import DataLoader

from data import get_classification_dataloaders
from models import build_model
from train_partA import compute_flops, count_parameters, evaluate

RESULTS_FIELDNAMES = ["model", "accuracy", "macro_f1", "param_count", "flops"]
DEFAULT_RESULTS_PATH = "results/partA_results.csv"


def evaluate_checkpoint(checkpoint_path: str, test_loader: DataLoader, device: torch.device) -> dict:
    """
    Loads a Part A checkpoint, rebuilds the model, evaluates it on the given
    test loader, and returns:
    {"model": str, "accuracy": float, "macro_f1": float, "param_count": int, "flops": float}
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_name = checkpoint["model_name"]

    model = build_model(model_name).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    metrics = evaluate(model, test_loader, device)

    return {
        "model": model_name,
        "accuracy": metrics["acc"],
        "macro_f1": metrics["macro_f1"],
        "param_count": count_parameters(model),
        "flops": compute_flops(model),
    }


def print_results_table(rows: list[dict]) -> None:
    header = f"{'model':<20}{'accuracy':>12}{'macro_f1':>12}{'param_count':>15}{'flops':>15}"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['model']:<20}{row['accuracy']:>12.4f}{row['macro_f1']:>12.4f}"
            f"{row['param_count']:>15,}{row['flops']:>15,.0f}"
        )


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
    parser = argparse.ArgumentParser(description="Evaluate one or more Part A checkpoints on the FashionMNIST test split.")
    parser.add_argument("--checkpoint", nargs="+", required=True, help="path(s) to a partA_{model_name}_best.pth checkpoint")
    parser.add_argument("--results-path", type=str, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    device = torch.device(args.device)

    _, _, test_loader = get_classification_dataloaders()
    rows = [evaluate_checkpoint(checkpoint_path, test_loader, device) for checkpoint_path in args.checkpoint]

    print_results_table(rows)
    save_results_csv(rows, args.results_path)
    print(f"\nresults saved to {args.results_path}")


if __name__ == "__main__":
    main()
