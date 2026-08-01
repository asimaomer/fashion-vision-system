# Fashion Vision System

A compact computer vision pipeline for a fashion platform, built on
FashionMNIST. It covers four connected stages:

- **Part A — Backbone comparison**: trains and compares a standard CNN
  against a depthwise-separable CNN for clothing classification, and selects
  the better backbone.
- **Part B — Retrieval**: replaces the selected backbone's classifier with
  an embedding head and trains it with metric learning (triplet/contrastive
  loss) so visually similar items can be retrieved by nearest-neighbour
  search in embedding space.
- **Part C — Compression**: compresses the Part B retrieval model via
  magnitude pruning and via knowledge distillation into a smaller student
  network, and compares the resulting retrieval-quality/efficiency tradeoff.
- **Part D — Robustness**: trains a second retrieval model with stronger
  data augmentation and evaluates both models' retrieval performance when
  query images are corrupted (noise, blur, erasing, rotation, brightness).

Each stage's checkpoints, results tables, and qualitative figures are
written to `checkpoints/` and `results/`. See `SESSION_LOG.md` for a full
record of the real experiments run so far (commands, results, and
discussion) and `src/README.md` for the shared data/model protocol.

## Setup

Requires Python 3.11.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

FashionMNIST is downloaded automatically into `data/` the first time any
script runs — no manual download needed.

## Run instructions

Run from the project root. `{selected}` is whichever Part A backbone wins
(`standard` or `separable`) — commands below use `separable` throughout, per
`SESSION_LOG.md`'s selection.

### Part A — train and compare backbones

```bash
python train_partA.py --model standard  --epochs 20 --output-dir checkpoints
python train_partA.py --model separable --epochs 20 --output-dir checkpoints
python eval_partA.py --checkpoint checkpoints/partA_cnn_best.pth checkpoints/partA_separable_cnn_best.pth
```

Results land in `results/partA_results.csv`.

### Part B — train and evaluate the retrieval model

```bash
python train_partB.py --backbone-checkpoint checkpoints/partA_separable_cnn_best.pth --loss triplet --epochs 10 --output-dir checkpoints
python eval_partB.py --checkpoint checkpoints/partB_triplet_best.pth --split test
python eval_partB.py --checkpoint checkpoints/partB_triplet_best.pth --split val
```

Qualitative figures:

```bash
python visualize_retrieval.py --checkpoint checkpoints/partB_triplet_best.pth --query-index 0 --top-k 5 --output results/figures/retrieval_example.png
python visualize_retrieval_all_classes.py --checkpoint checkpoints/partB_triplet_best.pth --top-k 5 --output results/figures/retrieval_all_classes.png
python visualize_embeddings.py --checkpoint checkpoints/partB_triplet_best.pth --n-samples 2000 --output results/figures/tsne_embeddings.png
```

### Part C — compress the retrieval model

```bash
python prune_partC.py --checkpoint checkpoints/partB_triplet_best.pth --pruning-ratio 0.2 --finetune-epochs 3 --output-dir checkpoints
python prune_partC.py --checkpoint checkpoints/partB_triplet_best.pth --pruning-ratio 0.4 --finetune-epochs 3 --output-dir checkpoints
python prune_partC.py --checkpoint checkpoints/partB_triplet_best.pth --pruning-ratio 0.6 --finetune-epochs 3 --output-dir checkpoints
python distill_partC.py --teacher-checkpoint checkpoints/partB_triplet_best.pth --epochs 8 --output-dir checkpoints
```

Results land in `results/partC_pruning_results.csv` and
`results/partC_distill_results.csv`.

### Part D — robust retrieval under query corruption

```bash
python train_partD_robust.py --backbone-checkpoint checkpoints/partA_separable_cnn_best.pth --loss triplet --epochs 10 --output-dir checkpoints
python eval_partD.py --normal-checkpoint checkpoints/partB_triplet_best.pth --robust-checkpoint checkpoints/partD_robust_best.pth
```

Results land in `results/partD_results.csv` (clean + 5 corruption settings,
for both models).

### Tests

```bash
pytest tests/ -v
```

All scripts also accept `--device cuda` if a GPU is available (default:
auto-detected, falls back to CPU).
