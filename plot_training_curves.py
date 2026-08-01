"""
Report utility: parses a train_partA.py console log (the
"epoch N/M train_loss=... train_acc=... val_loss=... val_acc=...
val_macro_f1=..." lines it prints per epoch) and plots training loss and
validation metrics as two separate panels in one PNG.
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPOCH_LINE_RE = re.compile(
    r"epoch (\d+)/\d+ train_loss=([\d.]+) train_acc=([\d.]+) "
    r"val_loss=([\d.]+) val_acc=([\d.]+) val_macro_f1=([\d.]+)"
)


def parse_log(log_path: str) -> dict:
    epochs, train_loss, train_acc, val_loss, val_acc, val_macro_f1 = [], [], [], [], [], []
    with open(log_path) as log_file:
        for line in log_file:
            match = EPOCH_LINE_RE.search(line)
            if not match:
                continue
            epoch, tl, ta, vl, va, vf = match.groups()
            epochs.append(int(epoch))
            train_loss.append(float(tl))
            train_acc.append(float(ta))
            val_loss.append(float(vl))
            val_acc.append(float(va))
            val_macro_f1.append(float(vf))

    return {
        "epoch": epochs,
        "train_loss": train_loss,
        "train_acc": train_acc,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "val_macro_f1": val_macro_f1,
    }


def plot_training_curves(data: dict, title: str, output_path: str, dpi: int = 200) -> None:
    """Two separate panels: training loss on the left, validation accuracy/macro F1 on the right."""
    fig, (ax_loss, ax_val) = plt.subplots(1, 2, figsize=(13, 5))

    ax_loss.plot(data["epoch"], data["train_loss"], color="tab:blue", marker="o", markersize=3)
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Training Loss")
    ax_loss.set_title(f"{title}-Training Loss")
    ax_loss.grid(alpha=0.3)

    ax_val.plot(data["epoch"], data["val_acc"], color="tab:green", marker="o", markersize=3, label="val accuracy")
    ax_val.plot(data["epoch"], data["val_macro_f1"], color="tab:orange", marker="s", markersize=3, label="val macro F1")
    ax_val.set_xlabel("Epoch")
    ax_val.set_ylabel("Score")
    ax_val.set_ylim(0, 1)
    ax_val.grid(alpha=0.3)
    ax_val.legend(loc="lower right", fontsize=9)
    ax_val.set_title(f"{title}- Validation Metrics")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot training loss and validation metrics from a train_partA.py log.")
    parser.add_argument("--log-file", type=str, required=True)
    parser.add_argument("--title", type=str, default="")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--dpi", type=int, default=200)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    data = parse_log(args.log_file)
    plot_training_curves(data, args.title, args.output, dpi=args.dpi)
    print(f"parsed {len(data['epoch'])} epochs, saved plot to {args.output}")


if __name__ == "__main__":
    main()
