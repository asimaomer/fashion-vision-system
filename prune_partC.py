"""
Part C pruning: applies global L1 magnitude pruning to a trained Part B
retrieval checkpoint, fine-tunes to recover retrieval quality, and reports
Recall@1 before pruning, immediately after pruning, and after fine-tuning,
per tech_spec.md section 11 and design_spec.md section 6.1.

Reuses eval_partB.py's load_retrieval_model/build_gallery/recall_at_k for
evaluation and train_partB.py's train_one_epoch_metric for fine-tuning,
rather than re-implementing checkpoint loading or the training loop.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import torch
import torch.nn.utils.prune as prune
from torch import nn
from torch.utils.data import DataLoader

from config import CONTRASTIVE_MARGIN, METRIC_BATCH_SIZE, SEED, TRIPLET_MARGIN
from data import ContrastiveFashionDataset, TripletFashionDataset, get_retrieval_eval_dataloader
from eval_partB import build_gallery, load_retrieval_model, recall_at_k
from losses import ContrastiveLoss, TripletLoss
from samplers import BalancedBatchSampler
from train_partA import count_parameters, save_checkpoint
from train_partB import train_one_epoch_metric

PRUNABLE_LAYER_TYPES = (nn.Conv2d, nn.Linear)
RESULTS_FIELDNAMES = [
    "pruning_ratio",
    "recall@1_before",
    "recall@1_after_prune",
    "recall@1_after_finetune",
    "param_count",
    "sparsity",
]
DEFAULT_RESULTS_PATH = "results/partC_pruning_results.csv"


def apply_global_magnitude_pruning(model: nn.Module, pruning_ratio: float) -> nn.Module:
    """
    Uses torch.nn.utils.prune.global_unstructured over every Conv2d.weight and
    Linear.weight in the model, pruning_method=prune.L1Unstructured,
    amount=pruning_ratio. Mutates and returns model in-place (weights zeroed,
    masks attached, structure unchanged).
    """
    parameters_to_prune = [
        (module, "weight") for module in model.modules() if isinstance(module, PRUNABLE_LAYER_TYPES)
    ]
    prune.global_unstructured(
        parameters_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=pruning_ratio,
    )
    return model


def make_pruning_permanent(model: nn.Module) -> nn.Module:
    """Calls prune.remove(module, "weight") on every pruned Conv2d/Linear, baking the mask into the weight tensor."""
    for module in model.modules():
        if isinstance(module, PRUNABLE_LAYER_TYPES) and prune.is_pruned(module):
            prune.remove(module, "weight")
    return model


def count_nonzero_parameters(model: nn.Module) -> int:
    """
    Returns the number of nonzero parameter values — actual post-prune
    sparsity.

    A pruned-but-not-yet-permanent module stores its *unmasked* original
    weights in `weight_orig` (what model.parameters() iterates over); the
    masked, effective values only live in the plain `module.weight`
    attribute until make_pruning_permanent bakes them back into a real
    Parameter. A naive sum over model.parameters() would therefore report no
    change immediately after pruning, so pruned modules are counted via
    their effective `weight` instead.
    """
    total = 0
    for module in model.modules():
        is_pruned_weight = hasattr(module, "weight_orig")
        if is_pruned_weight:
            total += (module.weight != 0).sum().item()
        for name, param in module.named_parameters(recurse=False):
            if is_pruned_weight and name == "weight_orig":
                continue
            total += (param != 0).sum().item()
    return total


@torch.no_grad()
def evaluate_recall_at_1(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    embeddings, labels = build_gallery(model, loader, device)
    return recall_at_k(embeddings, labels, embeddings, labels, k=1, exclude_self=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prune a Part B retrieval checkpoint via global L1 magnitude pruning, then fine-tune."
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--pruning-ratio", type=float, required=True)
    parser.add_argument("--finetune-epochs", type=int, default=5)
    parser.add_argument("--output-dir", type=str, default="checkpoints")
    parser.add_argument("--results-path", type=str, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--n-classes", type=int, default=8, help="classes per balanced fine-tuning batch")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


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


def main() -> None:
    args = build_arg_parser().parse_args()
    device = torch.device(args.device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_name = checkpoint["model_name"]
    embedding_dim = checkpoint["embedding_dim"]
    loss_type = checkpoint["loss_type"]

    eval_loader = get_retrieval_eval_dataloader()

    model = load_retrieval_model(args.checkpoint, device)
    recall_before = evaluate_recall_at_1(model, eval_loader, device)

    apply_global_magnitude_pruning(model, args.pruning_ratio)
    recall_after_prune = evaluate_recall_at_1(model, eval_loader, device)

    if args.finetune_epochs > 0:
        if loss_type == "triplet":
            loss_fn = TripletLoss(margin=TRIPLET_MARGIN)
            metric_dataset = TripletFashionDataset(train=True)
        else:
            loss_fn = ContrastiveLoss(margin=CONTRASTIVE_MARGIN)
            metric_dataset = ContrastiveFashionDataset(train=True)

        n_samples = METRIC_BATCH_SIZE // args.n_classes
        sampler = BalancedBatchSampler(metric_dataset.targets, n_classes=args.n_classes, n_samples=n_samples, seed=SEED)
        train_loader = DataLoader(metric_dataset.base, batch_sampler=sampler)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        for _ in range(args.finetune_epochs):
            train_one_epoch_metric(model, train_loader, loss_fn, optimizer, device)

    make_pruning_permanent(model)
    recall_after_finetune = evaluate_recall_at_1(model, eval_loader, device)

    total_params = count_parameters(model)
    nonzero_params = count_nonzero_parameters(model)
    sparsity = 1.0 - (nonzero_params / total_params)

    print(
        f"pruning_ratio={args.pruning_ratio} "
        f"recall@1: before={recall_before:.4f} after_prune={recall_after_prune:.4f} after_finetune={recall_after_finetune:.4f} "
        f"nonzero_params={nonzero_params} sparsity={sparsity:.4f}"
    )

    checkpoint_path = Path(args.output_dir) / f"partC_pruned_{args.pruning_ratio}.pth"
    save_checkpoint(
        {
            "epoch": checkpoint.get("epoch"),
            "model_name": model_name,
            "loss_type": loss_type,
            "embedding_dim": embedding_dim,
            "model_state_dict": model.state_dict(),
            "pruning_ratio": args.pruning_ratio,
            "recall_at_1": recall_after_finetune,
            "sparsity": sparsity,
        },
        str(checkpoint_path),
    )
    print(f"saved pruned checkpoint to {checkpoint_path}")

    save_results_csv(
        [
            {
                "pruning_ratio": args.pruning_ratio,
                "recall@1_before": recall_before,
                "recall@1_after_prune": recall_after_prune,
                "recall@1_after_finetune": recall_after_finetune,
                "param_count": nonzero_params,
                "sparsity": sparsity,
            }
        ],
        args.results_path,
    )
    print(f"results saved to {args.results_path}")


if __name__ == "__main__":
    main()
