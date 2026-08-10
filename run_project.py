"""
Single entry point that runs the entire Fashion Vision System pipeline end
to end: Part A (train both backbones, evaluate, auto-select the better one),
Part B (train + evaluate retrieval), Part C (prune at every ratio + distil),
Part D (robust train + evaluate).

Reuses every existing script's main() directly (by patching sys.argv and
calling it, then reading back the checkpoint/CSV it wrote) rather than
re-implementing any training or evaluation logic — train_partA.py,
eval_partA.py, train_partB.py, eval_partB.py, prune_partC.py,
distill_partC.py, train_partD_robust.py, and eval_partD.py all remain the
single source of truth for their own stage.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import torch

import distill_partC
import eval_partA
import eval_partB
import eval_partD
import prune_partC
import train_partA
import train_partB
import train_partD_robust


def run_cli(module, argv: list[str]) -> None:
    """Runs module.main() as if invoked with `argv` on the command line."""
    original_argv = sys.argv
    sys.argv = [getattr(module, "__file__", module.__name__)] + argv
    try:
        module.main()
    finally:
        sys.argv = original_argv


def select_best_backbone(results_csv_path: str, output_dir: str) -> tuple[str, str]:
    """
    Reads eval_partA's freshly-written results CSV and returns
    (model_name, checkpoint_path) for whichever backbone has the higher
    test accuracy.
    """
    with open(results_csv_path, newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    best_row = max(rows, key=lambda row: float(row["accuracy"]))
    model_name = best_row["model"]
    checkpoint_path = str(Path(output_dir) / f"partA_{model_name}_best.pth")
    return model_name, checkpoint_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the full Fashion Vision System pipeline: Parts A, B, C, D.")
    parser.add_argument("--output-dir", type=str, default="checkpoints_run", help="checkpoint output directory")
    parser.add_argument("--results-dir", type=str, default="results_run", help="results CSV output directory")
    parser.add_argument("--epochs-a", type=int, default=20, help="Part A epochs, per backbone")
    parser.add_argument("--epochs-b", type=int, default=20, help="Part B retrieval training epochs")
    parser.add_argument("--epochs-d", type=int, default=20, help="Part D robust training epochs")
    parser.add_argument("--loss", choices=("triplet", "contrastive"), default="triplet")
    parser.add_argument(
        "--pruning-ratios", type=float, nargs="+", default=[0.2, 0.4, 0.6], help="Part C pruning ratios to sweep"
    )
    parser.add_argument("--finetune-epochs", type=int, default=5, help="Part C post-pruning fine-tune epochs")
    parser.add_argument("--distill-epochs", type=int, default=20, help="Part C distillation epochs")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PART A -- backbone comparison")
    print("=" * 70)
    checkpoint_paths = []
    for cli_choice in train_partA.CLI_MODEL_CHOICES:
        run_cli(
            train_partA,
            ["--model", cli_choice, "--epochs", str(args.epochs_a), "--output-dir", args.output_dir, "--device", args.device],
        )
        model_name = train_partA.MODEL_NAME_BY_CLI_CHOICE[cli_choice]
        checkpoint_paths.append(str(Path(args.output_dir) / f"partA_{model_name}_best.pth"))

    partA_results_path = str(Path(args.results_dir) / "partA_results.csv")
    run_cli(
        eval_partA,
        ["--checkpoint", *checkpoint_paths, "--results-path", partA_results_path, "--device", args.device],
    )

    backbone_model_name, backbone_checkpoint = select_best_backbone(partA_results_path, args.output_dir)
    print(f"\nSelected Part A backbone: {backbone_model_name} ({backbone_checkpoint})\n")

    print("=" * 70)
    print("PART B -- retrieval training")
    print("=" * 70)
    run_cli(
        train_partB,
        [
            "--backbone-checkpoint", backbone_checkpoint,
            "--loss", args.loss,
            "--epochs", str(args.epochs_b),
            "--output-dir", args.output_dir,
            "--device", args.device,
        ],
    )
    partB_checkpoint = str(Path(args.output_dir) / f"partB_{args.loss}_best.pth")
    partB_results_path = str(Path(args.results_dir) / "partB_results.csv")
    run_cli(eval_partB, ["--checkpoint", partB_checkpoint, "--split", "test", "--results-path", partB_results_path, "--device", args.device])
    run_cli(eval_partB, ["--checkpoint", partB_checkpoint, "--split", "val", "--results-path", partB_results_path, "--device", args.device])

    print("=" * 70)
    print("PART C -- compression (pruning + distillation)")
    print("=" * 70)
    pruning_results_path = str(Path(args.results_dir) / "partC_pruning_results.csv")
    for ratio in args.pruning_ratios:
        run_cli(
            prune_partC,
            [
                "--checkpoint", partB_checkpoint,
                "--pruning-ratio", str(ratio),
                "--finetune-epochs", str(args.finetune_epochs),
                "--output-dir", args.output_dir,
                "--results-path", pruning_results_path,
                "--device", args.device,
            ],
        )

    distill_results_path = str(Path(args.results_dir) / "partC_distill_results.csv")
    run_cli(
        distill_partC,
        [
            "--teacher-checkpoint", partB_checkpoint,
            "--epochs", str(args.distill_epochs),
            "--output-dir", args.output_dir,
            "--results-path", distill_results_path,
            "--device", args.device,
        ],
    )

    print("=" * 70)
    print("PART D -- robust retrieval")
    print("=" * 70)
    run_cli(
        train_partD_robust,
        [
            "--backbone-checkpoint", backbone_checkpoint,
            "--loss", args.loss,
            "--epochs", str(args.epochs_d),
            "--output-dir", args.output_dir,
            "--device", args.device,
        ],
    )
    partD_robust_checkpoint = str(Path(args.output_dir) / "partD_robust_best.pth")
    partD_results_path = str(Path(args.results_dir) / "partD_results.csv")
    run_cli(
        eval_partD,
        [
            "--normal-checkpoint", partB_checkpoint,
            "--robust-checkpoint", partD_robust_checkpoint,
            "--results-path", partD_results_path,
            "--device", args.device,
        ],
    )

    print("=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"Selected backbone: {backbone_model_name}")
    print(f"Checkpoints: {args.output_dir}/")
    print(f"Results:     {args.results_dir}/")


if __name__ == "__main__":
    main()
