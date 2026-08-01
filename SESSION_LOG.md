# Session Log

## Part A backbone selection — 2026-07-26

Trained both Part A backbones for real on FashionMNIST (15 epochs each, Adam
lr=1e-3, CosineAnnealingLR, batch size 64, `config.SEED`-fixed 12000/2000
train/val split):

```
python train_partA.py --model standard  --epochs 15 --output-dir checkpoints
python train_partA.py --model separable --epochs 15 --output-dir checkpoints
python eval_partA.py --checkpoint checkpoints/partA_cnn_best.pth checkpoints/partA_separable_cnn_best.pth
```

Results (`results/partA_results.csv`, evaluated on the best-by-val-accuracy checkpoint of each):

| model | accuracy | macro_f1 | param_count | flops |
|---|---|---|---|---|
| cnn | 0.8023 | 0.7986 | 93,962 | 14,917,632 |
| separable_cnn | 0.8733 | 0.8727 | 31,338 | 4,286,592 |

**Decision: select `separable_cnn`.** It beats `cnn` on accuracy (+7.1pp) and
macro F1 (+7.4pp) while using ~1/3 the parameters and ~3.5x fewer FLOPs — it
wins on both quality and efficiency, so no accuracy-vs-efficiency tradeoff
judgment was needed. `checkpoints/partA_separable_cnn_best.pth` is the sole
input to Part B and Part D per `design_spec.md` §4.4.

15 epochs (not the scripts' default of 20) was chosen to keep this CPU-only
training run practical; both models had clearly plateaued in val accuracy by
epoch ~11-12, so this does not appear to be leaving meaningful accuracy on
the table for either backbone.

## Part A epoch-count sensitivity check (15 vs 20 vs 50) — 2026-07-26

Re-ran Part A training/eval at 20 and 50 epochs to check how sensitive the
backbone decision above is to epoch count, writing to separate
checkpoint dirs and result files so none of the three runs overwrite each
other:

```
python train_partA.py --model standard  --epochs 20 --output-dir checkpoints_20epochs
python train_partA.py --model separable --epochs 20 --output-dir checkpoints_20epochs
python eval_partA.py --checkpoint checkpoints_20epochs/partA_cnn_best.pth checkpoints_20epochs/partA_separable_cnn_best.pth --results-path results/partA_results_20epochs.csv

python train_partA.py --model standard  --epochs 50 --output-dir checkpoints_50epochs
python train_partA.py --model separable --epochs 50 --output-dir checkpoints_50epochs
python eval_partA.py --checkpoint checkpoints_50epochs/partA_cnn_best.pth checkpoints_50epochs/partA_separable_cnn_best.pth --results-path results/partA_results_50epochs.csv
```

| model | 15 epochs | 20 epochs | 50 epochs |
|---|---|---|---|
| cnn — accuracy | 0.8023 | 0.8203 | 0.8647 |
| cnn — macro_f1 | 0.7986 | 0.8171 | 0.8646 |
| separable_cnn — accuracy | 0.8733 | **0.8786** | 0.8700 |
| separable_cnn — macro_f1 | 0.8727 | **0.8783** | 0.8686 |
| gap (separable − cnn) | +7.1pp | +5.8pp | +0.5pp |

(param_count/flops are identical across epoch counts, as expected: 93,962
params / 14,917,632 flops for `cnn`, 31,338 params / 4,286,592 flops for
`separable_cnn`.)

**Findings:**
- `cnn` improves monotonically and substantially with more training (+6.2pp
  accuracy from 15 to 50 epochs) — it is still under-trained at 15 epochs and
  lacks the BatchNorm layers that let `separable_cnn` converge faster.
- `separable_cnn` peaks around **20 epochs** (0.8786, its best result across
  all three runs) and then *regresses slightly* by 50 epochs (0.8700) despite
  training accuracy reaching 99.97-99.98% — i.e. it overfits past roughly
  epoch 15-20, and the "best-by-val-accuracy" checkpoint at 50 epochs is
  landing on a noisy fluctuation rather than genuine improvement.
- The gap between the two backbones narrows sharply as epoch count
  increases: a decisive 7.1pp advantage for `separable_cnn` at 15 epochs
  shrinks to a marginal 0.5pp advantage at 50 epochs, purely because `cnn`
  catches up, not because `separable_cnn` got meaningfully better.

**Decision unchanged:** `separable_cnn` wins at all three epoch counts, so
`checkpoints/partA_separable_cnn_best.pth` (the original 15-epoch run)
remains the input to Part B/Part D. But the *justification* is more robust
at 20 epochs than at 15 or 50 — at 20 epochs `separable_cnn` is both more
accurate *and* far more efficient with its largest margin of the three runs,
whereas at 50 epochs the efficiency advantage (3x fewer params, 3.5x fewer
FLOPs) is doing most of the work since the accuracy gap has nearly closed.
Worth citing 20 epochs, not just 15, in the report's Part A discussion as
evidence the selection isn't an artifact of stopping training too early.

## Part B retrieval training — 2026-07-26

Initialised from `checkpoints/partA_separable_cnn_best.pth` (the Part A
selection above), trained with triplet loss (online batch-hard mining,
`BalancedBatchSampler`, 8 classes x 8 samples per batch) for 10 epochs:

```
python train_partB.py --backbone-checkpoint checkpoints/partA_separable_cnn_best.pth --loss triplet --epochs 10 --output-dir checkpoints
python eval_partB.py --checkpoint checkpoints/partB_triplet_best.pth --split test
python eval_partB.py --checkpoint checkpoints/partB_triplet_best.pth --split val
```

Best checkpoint saved at epoch 5 (monitored recall@1=0.8300 on the eval
pool). Final reported results (`results/partB_results.csv`):

| checkpoint | split | recall@1 | recall@5 |
|---|---|---|---|
| partB_triplet_best.pth | test | 0.8190 | 0.9380 |
| partB_triplet_best.pth | val | 0.8230 | 0.9480 |

Strong retrieval performance starting from an already classification-trained
backbone — recall@1 was already 0.8265 after 1 epoch, then fluctuated in a
narrow 0.81-0.83 band for the rest of training rather than climbing further,
suggesting the embedding head converges fast and 10 epochs was sufficient.

## Part C compression — 2026-07-26

Both pruning and distillation run against `checkpoints/partB_triplet_best.pth`
(recall@1 baseline = 0.8300 on the monitoring eval pool).

**Pruning** (global L1 magnitude pruning, 3 finetune epochs per ratio, each
starting fresh from the unpruned checkpoint):

```
python prune_partC.py --checkpoint checkpoints/partB_triplet_best.pth --pruning-ratio 0.2 --finetune-epochs 3 --output-dir checkpoints
python prune_partC.py --checkpoint checkpoints/partB_triplet_best.pth --pruning-ratio 0.4 --finetune-epochs 3 --output-dir checkpoints
python prune_partC.py --checkpoint checkpoints/partB_triplet_best.pth --pruning-ratio 0.6 --finetune-epochs 3 --output-dir checkpoints
```

Results (`results/partC_pruning_results.csv`):

| pruning_ratio | recall@1_before | recall@1_after_prune | recall@1_after_finetune | param_count | sparsity |
|---|---|---|---|---|---|
| 0.2 | 0.8300 | 0.8210 | 0.8265 | 30,878 | 19.4% |
| 0.4 | 0.8300 | 0.8200 | 0.8265 | 23,454 | 38.8% |
| 0.6 | 0.8300 | 0.7760 | 0.8060 | 16,030 | 58.2% |

Up to 40% sparsity costs almost nothing (0.35pp) after fine-tuning recovery;
60% costs 2.4pp even after recovery — a real, usable pruning budget appears
to sit somewhere around 40%.

**Distillation** (`compact_separable_cnn` student, trained from scratch,
cosine-similarity loss against the frozen teacher, 8 epochs):

```
python distill_partC.py --teacher-checkpoint checkpoints/partB_triplet_best.pth --epochs 8 --output-dir checkpoints
```

Best student checkpoint at epoch 7 (`results/partC_distill_results.csv` has
the full per-epoch curve). Teacher-vs-student comparison (computed directly
from the two checkpoints):

| method | recall@1 | param_count | flops | compression_ratio |
|---|---|---|---|---|
| partB_teacher (separable_cnn) | 0.8300 | 38,304 | 4,300,416 | 1.0x |
| partC_student (compact_separable_cnn) | 0.7295 | 12,528 | 1,347,392 | 3.06x params, 3.19x flops |

Distillation gives the largest real compression (~3x params and FLOPs, vs.
pruning's structure-preserving sparsity which doesn't reduce dense-tensor
FLOPs at all) but at a much bigger quality cost (~10pp recall@1) than any
pruning ratio tested. For this run, pruning at up to 40% looks like the
better deployment tradeoff unless the ~3x FLOPs reduction specifically is
what's needed.

## Part D robust retrieval — 2026-07-26

Robust model initialised from the **same** Part A checkpoint as Part B
(`checkpoints/partA_separable_cnn_best.pth`, not retrained), trained
identically to Part B except training images pass through the stronger
augmentation stack (rotation, affine translation, blur, color jitter,
erasing, Gaussian noise) for 10 epochs:

```
python train_partD_robust.py --backbone-checkpoint checkpoints/partA_separable_cnn_best.pth --loss triplet --epochs 10 --output-dir checkpoints
python eval_partD.py --normal-checkpoint checkpoints/partB_triplet_best.pth --robust-checkpoint checkpoints/partD_robust_best.pth
```

Best robust checkpoint saved at epoch 1 (monitored clean recall@1=0.7645);
the heavy augmentation stack made the monitored clean-eval metric plateau
and drift slightly downward over the remaining 9 epochs rather than
improving — a plausible real regularisation effect (the training signal
itself, `distill`-style triplet loss on heavily corrupted images, is a much
harder task than Part B's clean-image training), not a bug.

Final comparison (`results/partD_results.csv`, 6 settings x 2 models = 12
rows + 2 `corrupted_avg` summary rows = 14 total):

| model | setting | recall@1 | recall@5 |
|---|---|---|---|
| normal | clean | 0.8300 | 0.9405 |
| normal | gaussian_noise | 0.4390 | 0.6450 |
| normal | blur | 0.7720 | 0.9120 |
| normal | erasing | 0.7155 | 0.8945 |
| normal | rotation | 0.7115 | 0.9025 |
| normal | brightness | 0.8155 | 0.9425 |
| normal | corrupted_avg | 0.6907 | 0.8593 |
| robust | clean | 0.7645 | 0.9390 |
| robust | gaussian_noise | 0.5470 | 0.8775 |
| robust | blur | 0.7120 | 0.9175 |
| robust | erasing | 0.7110 | 0.9250 |
| robust | rotation | 0.6380 | 0.8905 |
| robust | brightness | 0.7615 | 0.9320 |
| robust | corrupted_avg | 0.6739 | 0.9085 |

**Discussion notes for the report:**
- `gaussian_noise` is by far the hardest corruption for the normal model
  (0.8300 -> 0.4390, a 39pp drop) — clearly the corruption type that matters
  most for a deployment decision.
- Robust training trades clean recall@1 (-6.6pp: 0.8300 -> 0.7645) for much
  better noise resilience (+10.8pp recall@1 on gaussian_noise: 0.4390 ->
  0.5470) and better corrupted-average recall@5 (0.8593 -> 0.9085).
- Robust training's corrupted-average recall@1 is essentially flat, even
  very slightly worse, than normal (0.6907 -> 0.6739) — so the benefit shows
  up mainly in recall@5 and in the worst-case (noise) setting, not as a
  uniform improvement across every corruption type. `rotation` is actually
  slightly worse for the robust model (0.7115 -> 0.6380) than for normal.
- Net: if corrupted queries at deployment are expected to be dominated by
  sensor/lighting-style noise, the robust model looks like the safer choice
  despite its clean-accuracy cost; if corrupted queries are rare or
  dominated by rotation/erasing, the normal model's much better clean
  performance may make it the better default.

## Part B/C/D re-run on the 20-epoch backbone — 2026-07-26

Following the epoch-count sensitivity check above (20 epochs was
`separable_cnn`'s best Part A result), re-ran Part B, C, and D end to end
using `checkpoints_20epochs/partA_separable_cnn_best.pth` as the backbone
instead of the original 15-epoch checkpoint. Each stage's own epoch count
was kept identical to the original run (B=10, pruning finetune=3, distill=8,
D=10) — only the input backbone changed. Everything was written to
`checkpoints_20epochs/` and `results/*_20epochs.csv`, so none of the
original (15-epoch-backbone) checkpoints or results were touched.

```
python train_partB.py --backbone-checkpoint checkpoints_20epochs/partA_separable_cnn_best.pth --loss triplet --epochs 10 --output-dir checkpoints_20epochs
python eval_partB.py --checkpoint checkpoints_20epochs/partB_triplet_best.pth --split test --results-path results/partB_results_20epochs.csv
python eval_partB.py --checkpoint checkpoints_20epochs/partB_triplet_best.pth --split val  --results-path results/partB_results_20epochs.csv

python prune_partC.py --checkpoint checkpoints_20epochs/partB_triplet_best.pth --pruning-ratio 0.2 --finetune-epochs 3 --output-dir checkpoints_20epochs --results-path results/partC_pruning_results_20epochs.csv
python prune_partC.py --checkpoint checkpoints_20epochs/partB_triplet_best.pth --pruning-ratio 0.4 --finetune-epochs 3 --output-dir checkpoints_20epochs --results-path results/partC_pruning_results_20epochs.csv
python prune_partC.py --checkpoint checkpoints_20epochs/partB_triplet_best.pth --pruning-ratio 0.6 --finetune-epochs 3 --output-dir checkpoints_20epochs --results-path results/partC_pruning_results_20epochs.csv
python distill_partC.py --teacher-checkpoint checkpoints_20epochs/partB_triplet_best.pth --epochs 8 --output-dir checkpoints_20epochs --results-path results/partC_distill_results_20epochs.csv

python train_partD_robust.py --backbone-checkpoint checkpoints_20epochs/partA_separable_cnn_best.pth --loss triplet --epochs 10 --output-dir checkpoints_20epochs
python eval_partD.py --normal-checkpoint checkpoints_20epochs/partB_triplet_best.pth --robust-checkpoint checkpoints_20epochs/partD_robust_best.pth --results-path results/partD_results_20epochs.csv
```

**Part B** — best checkpoint at epoch 3 (monitored recall@1=0.8435, vs.
0.8300 from the 15-epoch backbone). Final results
(`results/partB_results_20epochs.csv`):

| checkpoint | split | recall@1 | recall@5 | vs. 15-epoch backbone |
|---|---|---|---|---|
| partB_triplet_best.pth | test | 0.8370 | 0.9480 | +1.80pp recall@1 |
| partB_triplet_best.pth | val | 0.8310 | 0.9460 | +0.80pp recall@1 |

**Part C pruning** (`results/partC_pruning_results_20epochs.csv`, baseline
recall@1=0.8435):

| pruning_ratio | recall@1_before | recall@1_after_prune | recall@1_after_finetune | param_count | sparsity |
|---|---|---|---|---|---|
| 0.2 | 0.8435 | 0.8300 | 0.8345 | 30,878 | 19.4% |
| 0.4 | 0.8435 | 0.8085 | 0.8340 | 23,454 | 38.8% |
| 0.6 | 0.8435 | 0.7910 | 0.8200 | 16,030 | 58.2% |

Same qualitative pattern as the 15-epoch-backbone run (40% sparsity nearly
free after fine-tuning, 60% costs more), just starting from and recovering
to a slightly higher baseline throughout.

**Part C distillation** (`results/partC_distill_results_20epochs.csv`, 8
epochs) — best student checkpoint at epoch 5, recall@1=**0.7650**, notably
better than the 15-epoch-backbone student's 0.7295 (+3.55pp), despite the
student architecture and training procedure being identical — the better
teacher (0.8435 vs 0.8300 recall@1) transfers into a better student.

**Part D** (`results/partD_results_20epochs.csv`) — best robust checkpoint
again at epoch 1 (recall@1=0.7715), same early-plateau pattern as before:

| model | setting | recall@1 | recall@5 |
|---|---|---|---|
| normal | clean | 0.8435 | 0.9465 |
| normal | gaussian_noise | 0.4295 | 0.6430 |
| normal | blur | 0.7775 | 0.9190 |
| normal | erasing | 0.7140 | 0.9070 |
| normal | rotation | 0.7230 | 0.9055 |
| normal | brightness | 0.8240 | 0.9375 |
| normal | corrupted_avg | 0.6936 | 0.8624 |
| robust | clean | 0.7715 | 0.9345 |
| robust | gaussian_noise | 0.5630 | 0.8810 |
| robust | blur | 0.7140 | 0.9060 |
| robust | erasing | 0.6965 | 0.9200 |
| robust | rotation | 0.6375 | 0.8815 |
| robust | brightness | 0.7625 | 0.9330 |
| robust | corrupted_avg | 0.6747 | 0.9043 |

**Discussion notes:**
- The qualitative Part D story is unchanged from the 15-epoch-backbone run:
  `gaussian_noise` remains by far the hardest corruption for the normal
  model (0.8435 -> 0.4295, a 41pp drop, even slightly worse in absolute
  terms than before); robust training again trades clean recall@1 for noise
  resilience (+13.35pp on gaussian_noise: 0.4295 -> 0.5630) and better
  corrupted-average recall@5 (0.8624 -> 0.9043), while corrupted-average
  recall@1 stays roughly flat between the two models (0.6936 -> 0.6747).
- Every stage's absolute numbers improved modestly (Part B +1.8pp, distilled
  student +3.55pp, Part D normal-clean +1.35pp) when starting from the
  20-epoch backbone instead of the 15-epoch one — consistent with the
  epoch-count sensitivity check's finding that 20 epochs was
  `separable_cnn`'s best Part A checkpoint. None of the *qualitative*
  conclusions (backbone selection, ~40% as a sensible pruning budget,
  distillation's bigger quality cost vs. pruning, the robust-vs-normal
  noise/recall@5-vs-clean-accuracy tradeoff) changed, only the absolute
  numbers shifted upward slightly — a useful robustness check that the
  Part B/C/D conclusions aren't an artifact of an under-trained backbone.

## Qualitative visualisations from the 20-epoch backbone — 2026-08-01

Generated real retrieval and embedding-space visualisations from
`checkpoints_20epochs/partB_triplet_best.pth` (the 20-epoch-backbone Part B
checkpoint), to support the "did retrieval learn meaningful similarity"
report question.

**New script — `visualize_retrieval_all_classes.py`**: combines one query
per FashionMNIST class into a single PNG (`visualize_retrieval.py` itself
stays fixed to its single-query `--query-index` CLI contract per
`tech_spec.md` §9, so this is a separate utility, not a modification of the
spec'd script). Reuses `eval_partB.py`'s `load_retrieval_model`/
`build_gallery` and `visualize_retrieval.py`'s `top_k_neighbour_indices`/
`FASHION_MNIST_CLASSES` rather than re-implementing checkpoint loading,
embedding extraction, or neighbour ranking. Supports:
- `--classes "Name1,Name2,..."` — render only a chosen subset of classes, in
  order (default: all 10)
- `--dpi N` — output resolution (default 150; matplotlib's own default is
  much blurrier at this image size)
- `--hide-similarity` — omit the `sim=X.XX` label, show only the class name
  and the green/red correct-match border

Both this script and `visualize_retrieval.py` also gained `--hide-similarity`
/ `show_similarity` support (additive, default unchanged at `True`).

**Retrieval examples** (`results/figures/Retrieval Examples.png`, final
state — built iteratively, see below): one query per class for **Trouser,
Pullover, Dress, Sneaker, T-shirt, Bag**, top-5 neighbours each, dpi=200,
`interpolation="nearest"` for crisp (non-blurry) pixels:

```
python visualize_retrieval_all_classes.py --checkpoint checkpoints_20epochs/partB_triplet_best.pth --top-k 5 --classes "Trouser,Pullover,Dress,Sneaker,T-shirt,Bag" --dpi 200 --output "results/figures/Retrieval Examples.png"
```

29 of 30 retrieved neighbours are correct (green border); the sole wrong
match is in the T-shirt row (retrieved a "Shirt", sim=0.99) — a plausible,
illustrative confusion rather than a nonsense mismatch, deliberately kept in
to show one real failure case alongside clean successes. Chosen from an
earlier full 10-class grid where **Coat** was the standout failure (0/5
correct, all retrieved as Shirt/Bag) and **Ankle boot** was mostly wrong
(4/5 retrieved as Sandal) — Trouser/Pullover/Dress/Sneaker/Bag were the
classes with clean 5/5-correct rows in that original pass.

Built up over several iterations in one session (5 classes, all correct ->
swapped one class in for a single wrong match -> added a 6th class), each
time overwriting the same file at the user's request rather than
accumulating separate PNGs; renamed from `retrieval_5classes_correct_20epochs.png`
to `Retrieval Examples.png` as the final step.

**t-SNE embedding plot** (`results/figures/T-SNE embeddings.png`, renamed
from `tsne_embeddings_20epochs.png`): all 2,000 eval-pool embeddings,
coloured by class.

```
python visualize_embeddings.py --checkpoint checkpoints_20epochs/partB_triplet_best.pth --n-samples 2000 --output "results/figures/T-SNE embeddings.png"
```

**Discussion notes — consistent with the retrieval grids above:**
- Distinct, well-separated clusters for Trouser, Bag, Dress, and a connected
  but separable Sneaker/Ankle boot region — matches their clean, all-correct
  retrieval rows.
- T-shirt, Shirt, Coat, and Pullover form one large overlapping blob with no
  clean boundaries — exactly the class cluster responsible for Coat's total
  retrieval failure and the T-shirt -> Shirt misretrieval kept in the final
  grid.
- Sandal forms its own tight cluster near Sneaker/Ankle boot with a visible
  gap, consistent with Sandal retrieving perfectly while occasionally
  bordering on Ankle boot's neighbourhood.
- Net: the embedding space clearly learned meaningful, mostly
  class-consistent structure; its errors are concentrated and explainable
  (visually similar upper-body garments, and boot/sandal footwear) rather
  than random — a good, specific answer to "did your retrieval model learn
  meaningful similarity" for the report.

**Housekeeping note**: several intermediate exploration outputs from this
session (`retrieval_20epochs_query0/1/5/10.png`, and an earlier
`retrieval_all_classes_20epochs.png` with all 10 classes and similarity
scores shown) were requested removed/no longer needed. They were generated
by the same shared, reusable functions described above (just called with
different CLI arguments — different `--query-index` values, or no
`--classes`/`--dpi` filter) — there was no disposable code unique to those
specific outputs to delete; `visualize_retrieval.py` itself was explicitly
kept, since it remains a required Part B deliverable (`tech_spec.md` §9)
with its own test coverage (`tests/test_visualize.py`). Final
`results/figures/` contents: `Retrieval Examples.png` and
`T-SNE embeddings.png`.

## Part A training curve plots — 2026-08-01

Generated report figures showing training loss and validation metrics for
both Part A backbones (20-epoch runs), per-epoch, in two separate panels
per model.

**New script — `plot_training_curves.py`**: parses a `train_partA.py`
console log (regex over its `epoch N/M train_loss=... train_acc=...
val_loss=... val_acc=... val_macro_f1=...` lines) and plots two panels in
one PNG — training loss on the left, validation accuracy + macro F1 on the
right (validation loss was plotted too in an earlier iteration, then
dropped at the user's request to keep the validation panel to just the two
score metrics). Reusable for any model by pointing `--log-file` at a
different training log.

Neither `train_partA.py` run had its full per-epoch log saved from earlier
in the session (only the last ~20 `tail`-ed lines were captured, cutting off
the first several epochs for the 20-epoch runs), so both StandardCNN and
SeparableCNN were **re-run at 20 epochs with full stdout captured to a log
file** rather than reconstructed from partial data. Both reproduced their
earlier results exactly (fully deterministic: fixed `config.SEED`, CPU-only,
no shuffling randomness beyond what the seed controls), so the
`checkpoints_20epochs/` checkpoints and `results/partA_results_20epochs.csv`
values already recorded above are unaffected — this was purely to recover
the full training curve, not a new experiment.

```
python train_partA.py --model standard  --epochs 20 --output-dir checkpoints_20epochs > standard_20epochs_log.txt
python train_partA.py --model separable --epochs 20 --output-dir checkpoints_20epochs > separable_20epochs_log.txt

python plot_training_curves.py --log-file standard_20epochs_log.txt   --title "Standard CNN"   --output "results/figures/standardcnn_training_curves_20epochs.png"
python plot_training_curves.py --log-file separable_20epochs_log.txt  --title "Separable CNN"  --output "results/figures/separablecnn_training_curves_20epochs.png"
```

Panel titles: `"{title}-Training Loss"` and `"{title}- Validation Metrics"`
(exact wording/spacing as requested). Legend for the validation panel sits
at `loc="lower right"` — safe once validation loss (which used to dip down
into that corner on a secondary axis) was removed.

**`results/figures/standardcnn_training_curves_20epochs.png`**: training
loss falls smoothly from 1.43 -> 0.46 over 20 epochs, steepest in the first
~5 epochs then a long gradual tail — no instability. Validation
accuracy/macro-F1 track each other closely throughout (0.64/0.65 -> ~0.83),
with a visible jump around epoch 11 (0.78 -> 0.82) after a brief plateau at
epochs 8-10. No train/val divergence visible — consistent with the
epoch-sensitivity finding that StandardCNN was still improving even at 50
epochs (see the "Part A epoch-count sensitivity check" section above).

**`results/figures/separablecnn_training_curves_20epochs.png`**: training
loss falls much faster and much further — 1.14 -> 0.08 — than StandardCNN's,
consistent with SeparableCNN's BatchNorm layers enabling more aggressive
convergence. Validation accuracy/macro-F1 plateau almost immediately (~epoch
5, ~0.87) and stay essentially flat for the remaining 15 epochs while
training loss keeps falling toward zero the whole time. That widening gap
between still-falling train loss and flat validation score is the visual
signature of the overfitting already identified quantitatively in the
epoch-count sensitivity check (train accuracy reaching 99.97-99.98% by
epoch 50 while val accuracy regressed slightly from its 20-epoch peak).

**Report framing**: the two plots side by side make a clean contrast —
StandardCNN's curves show a textbook still-converging model with no
train/val gap; SeparableCNN's show fast early convergence followed by
memorization, directly supporting the "20 epochs is SeparableCNN's sweet
spot, not 50" conclusion from earlier in this log.
