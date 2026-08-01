# Design Specification — Fashion Vision System

## 0. Project Overview

This project builds a compact computer-vision system for a small fashion platform on FashionMNIST. The system must classify clothing items, retrieve visually similar items, and run efficiently on limited hardware. It is one end-to-end pipeline delivered in four stages that each build on the previous stage's output, not four independent experiments.

Dependency chain:

```
Part A (backbone comparison)
   │  selects one backbone checkpoint
   ▼
Part B (metric-learning retrieval, initialised from the Part A checkpoint)
   │
   ├──▶ Part C (compression: pruning + distillation of the Part B model)
   │
   └──▶ Part D (robust retrieval, initialised from the SAME Part A checkpoint as Part B —
                 a second Part B-style run with stronger augmentation, not a new Part A run)
```

Part C branches from Part B's retrieval model. Part D branches from Part A's checkpoint directly (parallel to Part B, using the identical protocol except for augmentation) — it does **not** depend on Part C.

## 1. Repository Layout

```
CNN based Fashion platform/
├── requirements.txt                     [EXISTS]
├── final_project_with_extension.pdf     [EXISTS]
├── design_spec.md                       [EXISTS] (this file)
├── data/                                [TO CREATE] (auto-created by torchvision on first download)
├── src/
│   ├── config.py                        [EXISTS] — do not modify fixed protocol values
│   ├── data.py                          [EXISTS] — do not modify
│   ├── models.py                        [EXISTS, PARTIALLY] — implement DepthwiseSeparableBlock only
│   ├── README.md                        [EXISTS]
│   └── losses.py                        [TO CREATE] — contrastive / triplet / distillation losses
├── train_partA.py                       [TO CREATE]
├── eval_partA.py                        [TO CREATE]
├── train_partB.py                       [TO CREATE]
├── eval_partB.py                        [TO CREATE]
├── visualize_retrieval.py               [TO CREATE]
├── visualize_embeddings.py              [TO CREATE]
├── prune_partC.py                       [TO CREATE]
├── distill_partC.py                     [TO CREATE]
├── train_partD_robust.py                [TO CREATE]
├── corruptions.py                       [TO CREATE] — the 4 query-corruption transforms, shared by Part D scripts
├── eval_partD.py                        [TO CREATE]
├── checkpoints/                         [TO CREATE]
│   ├── partA_cnn_best.pt
│   ├── partA_separable_cnn_best.pt
│   ├── partB_embed_best.pt
│   ├── partC_pruned_{ratio}.pt
│   ├── partC_distilled_student.pt
│   └── partD_robust_embed_best.pt
├── results/                             [TO CREATE]
│   ├── partA_results.csv
│   ├── partB_results.csv
│   ├── partC_results.csv
│   ├── partD_results.csv
│   └── figures/                         (retrieval grids, t-SNE plots)
└── report.md / report.pdf               [TO CREATE] — written report, not code
```

## 2. Environment & Dependencies

- **Python**: 3.11 (matches the project's `.venv`; the `list[int]` builtin-generic type hints already used in `src/data.py` require ≥3.9, so stay on the 3.11 venv already set up).
- **Packages** (from `requirements.txt`, plus additions needed to satisfy the brief):

| Package | Purpose | Status |
|---|---|---|
| `torch>=2.1` | model definition, autograd, training loops, `torch.nn.utils.prune` for Part C | EXISTS |
| `torchvision>=0.16` | FashionMNIST dataset access, transforms (used inside `src/data.py`, and for extra augmentation/corruption transforms in Parts B/D) | EXISTS |
| `scikit-learn>=1.3` | macro F1 (`f1_score`), t-SNE (`sklearn.manifold.TSNE`) for embedding visualisation | EXISTS |
| `numpy>=1.24` | array handling for metrics and embedding gallery | EXISTS |
| `thop` (or `fvcore`) | FLOPs counting for Part A/C efficiency reporting | TO ADD |
| `matplotlib` | retrieval grids, t-SNE scatter plots, results plots | TO ADD |
| `pandas` | building/writing the `results/*.csv` tables | TO ADD |

Add to `requirements.txt`:
```
thop>=0.1.1
matplotlib>=3.7
pandas>=2.0
```

**Reproducibility notes**
- Import `SEED` from `src/config.py` everywhere; never hardcode a different seed.
- At the top of every training/eval script:
  ```python
  import random, numpy as np, torch
  from config import SEED
  random.seed(SEED)
  np.random.seed(SEED)
  torch.manual_seed(SEED)
  torch.cuda.manual_seed_all(SEED)
  torch.backends.cudnn.deterministic = True
  torch.backends.cudnn.benchmark = False
  ```
- `src/data.py`'s subset/pairing/tripleting logic already derives its own generators from `SEED`, so as long as scripts don't pass a different `seed=` override, the data splits stay identical across students.
- Log the exact command-line arguments used for every run (e.g., write them into the checkpoint dict or a sidecar `.json`) so results are traceable back to a configuration.

## 3. Data Pipeline (src/data.py — EXISTS)

**Do not modify this file.** It is the shared, fixed experimental protocol across all students.

It provides:
- `get_classification_dataloaders(batch_size, train_size, val_size, seed)` → `(train_loader, val_loader, test_loader)` for Part A. Train/val are a fixed deterministic subset (`CLASSIFICATION_TRAIN_SIZE=12000`, `CLASSIFICATION_VAL_SIZE=2000`) of FashionMNIST-train; test is the full FashionMNIST test split.
- `ContrastiveFashionDataset` / `TripletFashionDataset` — pair/triplet datasets built from a fixed `METRIC_TRAIN_SIZE=10000` subset, with deterministic same/different-class sampling seeded from `SEED`.
- `get_metric_dataloader(loss_name, batch_size, subset_size, seed)` → single `DataLoader` returning pairs (`loss_name="contrastive"`) or triplets (`loss_name="triplet"`) for Part B/D training.
- `get_retrieval_eval_dataloader(batch_size, eval_size, seed)` → fixed `METRIC_EVAL_SIZE=2000` subset of the FashionMNIST test split, used as the retrieval gallery/query pool for Part B/C/D evaluation.

**Transforms available**: only `transforms.ToTensor()` is applied inside `data.py` — no normalization, no augmentation. This is intentional:
- **Part A** (`get_classification_dataloaders`): plain tensors, no augmentation — isolates the CNN-vs-separable-CNN comparison from any augmentation effect.
- **Part B / Part C** (`get_metric_dataloader`, `get_retrieval_eval_dataloader`): also plain tensors as returned by `data.py`. Any additional light augmentation for Part B must be applied *outside* `data.py` (e.g., wrap the batch in your own transform in `train_partB.py`), not by editing the shared file.
- **Part D**: stronger augmentation is applied in `train_partD_robust.py` on top of the same `data.py` loaders (wrap/transform the tensors returned by `get_metric_dataloader`), and corruption transforms for evaluation are applied in `eval_partD.py` on top of `get_retrieval_eval_dataloader`'s output. `data.py` itself stays untouched in both cases.

## 4. Part A — Backbone Comparison

### 4.1 Models (src/models.py — EXISTS, PARTIALLY)

**`StandardCNN`** (fully implemented, do not change): `Conv(1→32,3x3)-ReLU-MaxPool2 → Conv(32→64,3x3)-ReLU-MaxPool2 → Conv(64→128,3x3)-ReLU → AdaptiveAvgPool(1x1) → Linear(128→out)`. Three conv stages, two poolings, 128-wide classifier input.

**`SeparableCNN`** (scaffold fixed, block body must be implemented): `stem Conv(1→32,3x3)-ReLU → DepthwiseSeparableBlock(32→64,stride2) → DepthwiseSeparableBlock(64→128,stride2) → DepthwiseSeparableBlock(128→128,stride1) → AdaptiveAvgPool(1x1) → Linear(128→out)`.

Exact constraint: 3 separable blocks (matching StandardCNN's 3 conv stages), channel progression 32→64→128→128 (matching 32/64/128), the two stride-2 blocks reproduce StandardCNN's two `MaxPool2d(2)` downsamplings, and the classifier is `Linear(128→out)` — identical width to `StandardCNN.head`. Do not add/remove blocks, change channel counts, or change the classifier input width.

**What "depthwise separable" means**: factorize a standard `k×k` convolution into (1) a *depthwise* `k×k` convolution that applies one filter per input channel independently (`groups=in_channels`, no cross-channel mixing), followed by (2) a *pointwise* `1×1` convolution that mixes channels. This cuts parameters/FLOPs from `O(k²·C_in·C_out)` to `O(k²·C_in + C_in·C_out)`.

Implementation inside `DepthwiseSeparableBlock.__init__`, per the docstring's requirements:
```python
self.block = nn.Sequential(
    nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride,
              padding=1, groups=in_channels, bias=False),
    nn.BatchNorm2d(in_channels),
    nn.ReLU(inplace=True),
    nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
    nn.BatchNorm2d(out_channels),
    nn.ReLU(inplace=True),
)
```
Remove the `self.block = nn.Identity()` placeholder and the `raise NotImplementedError(...)` line. `forward` (`return self.block(x)`) is already correct and needs no change.

**`CompactSeparableCNN`** (role in Part C): a smaller fixed student architecture (stem 1→16, blocks 16→32→64→64, classifier `Linear(64→out)`) that becomes buildable "for free" once `DepthwiseSeparableBlock` is implemented — no separate architecture work is needed for it. It is not used in Part A training/comparison; it is reserved as the **distillation student** in Part C (§6.2), instantiated with `embedding_dim` set to match the Part B embedding size.

### 4.2 Training Script (train_partA.py — TO CREATE)

- **Entry point / CLI args**: `--model {cnn,separable_cnn}` (loop over both, or run one at a time), `--epochs`, `--batch_size` (default `CLASSIFICATION_BATCH_SIZE`), `--lr`, `--device`, `--out_dir checkpoints/`.
- **Data**: `get_classification_dataloaders(batch_size=args.batch_size)` from `src/data.py` — leave `train_size`/`val_size`/`seed` at their defaults.
- **Model**: `build_model(args.model, num_classes=10)` from `src/models.py`.
- **Training loop outline**:
  1. seed everything (§2);
  2. for each epoch: forward batch → `CrossEntropyLoss` → backward → optimizer step;
  3. after each epoch, run validation pass, compute val accuracy;
  4. if val accuracy improves, save a checkpoint;
  5. step LR scheduler.
- **Loss**: `nn.CrossEntropyLoss()`.
- **Optimizer/scheduler**: `Adam(lr=1e-3)` is a reasonable default for both models; a `StepLR` (e.g., decay ×0.1 every ~10 epochs) or `CosineAnnealingLR` over the total epoch budget is sufficient — this is a "free to change" choice per `config.py`, just document whatever is used identically for both models so the comparison stays fair.
- **Checkpoint saving**: save only the best-by-val-accuracy state dict to `checkpoints/partA_{model_name}_best.pt`, including `{"state_dict", "model_name", "val_acc", "epoch", "args"}` so downstream scripts can identify and reload it unambiguously.

### 4.3 Evaluation Script (eval_partA.py — TO CREATE)

- **Metrics**: test-set accuracy, macro F1 (`sklearn.metrics.f1_score(y_true, y_pred, average="macro")`), parameter count (`sum(p.numel() for p in model.parameters())`), FLOPs for one forward pass on a single `1×1×28×28` input.
- **FLOPs measurement**: use `thop.profile(model, inputs=(dummy_input,))` (simplest, already added to requirements) or `fvcore.nn.FlopCountAnalysis` as an alternative. Report MACs×2 as FLOPs if using `thop` (which reports MACs), and state that conversion explicitly in the report.
- **Output**: print a table comparing `cnn` vs `separable_cnn` across {accuracy, macro F1, params, FLOPs}, and write it to `results/partA_results.csv` with columns `model,test_acc,macro_f1,num_params,flops`.

### 4.4 Selection Decision

- Select whichever backbone has the better accuracy/macro-F1 on the held-out test set as the primary criterion; if the two are within noise (e.g., <0.5pp apart), prefer the model with fewer FLOPs/params since the platform must "run efficiently on limited hardware."
- Document in the report: both models' full metric table, the selection rule applied, and a one-paragraph justification referencing the accuracy-vs-efficiency tradeoff (cite Chollet 2017 on why separable convs are expected to be more efficient per parameter). Whichever is selected, record its checkpoint path — this becomes the sole input to Part B and Part D.

## 5. Part B — Retrieval with Metric Learning

### 5.1 Embedding Head (src/models.py addition — TO CREATE)

Do not edit `StandardCNN`/`SeparableCNN` structurally — both already accept an `embedding_dim` constructor argument that, when set, makes `self.head = nn.Linear(feature_dim, embedding_dim)` instead of the classification head. So "replacing the head" means: reinstantiate the selected Part A architecture with `embedding_dim=EMBED_DIM`, then load the Part A backbone weights into everything **except** `head` (the classifier weight shapes won't match the embedding weight shapes, so load with `strict=False` or manually copy only `features`/`stem` submodules).

- **Embedding dimension recommendation**: 64. Large enough to separate 10 FashionMNIST classes with margin, small enough to keep Part C's compression story meaningful.
- **L2-normalisation**: apply `F.normalize(x, p=2, dim=1)` on the head's output before returning it from `forward`, so embeddings live on the unit hypersphere — this makes cosine similarity and squared Euclidean distance rank-equivalent and stabilizes contrastive/triplet margins. Implement this either as a final step in a small `EmbeddingCNN` wrapper module (preferred, keeps `models.py`'s existing classes untouched) or as an explicit `F.normalize(...)` call at the point of use in `train_partB.py`/`eval_partB.py` — pick one place and apply it consistently everywhere embeddings are produced (train, eval, distillation, corruption eval).

### 5.2 Loss Choice

- **Contrastive loss** (Hadsell/Chopra/LeCun 2006): operates on `ContrastiveFashionDataset` pairs `(x_a, x_b, y)` where `y=1` for same-class. `L = y·d² + (1-y)·max(0, margin - d)²` where `d = ||e_a - e_b||₂`. Recommend `margin=1.0` as a starting point (typical for L2-normalized embeddings where max distance is 2).
- **Triplet loss**: operates on `TripletFashionDataset` triplets `(anchor, positive, negative)`. `L = max(0, d(a,p) - d(a,n) + margin)`. Recommend `margin=0.2–0.5` for normalized embeddings. Since `data.py` already fixes one positive/negative per anchor deterministically (no in-batch mining available from the dataset itself), "online hard mining" here means: within each *batch*, additionally mine the hardest negative among other batch samples of a different class (batch-hard mining on top of the fixed anchor/positive), which improves signal without touching `data.py`.
- **Decision**: implement triplet loss as the primary method (`nn.TripletMarginLoss` or a custom version with optional batch-hard mining) behind a `--loss {contrastive,triplet}` CLI flag in `src/losses.py`, with contrastive as the alternative — both are cheap to implement given `data.py` already returns both dataset types, and comparing them briefly strengthens the report's "did the embedding space learn something meaningful" discussion.

### 5.3 Training Script (train_partB.py — TO CREATE)

- **CLI args**: `--backbone {cnn,separable_cnn}` (must match the Part A selection), `--partA_ckpt path`, `--loss {contrastive,triplet}`, `--embedding_dim 64`, `--margin`, `--epochs`, `--lr`, `--out_dir checkpoints/`.
- **Initialisation**: build the selected architecture with `embedding_dim=64`, load Part A checkpoint's backbone weights (`strict=False`, skip `head.*`), leaving only the new embedding head randomly initialized. **Must not train from scratch.**
- **Sampler / data**: `get_metric_dataloader(loss_name=args.loss, batch_size=METRIC_BATCH_SIZE)` from `src/data.py` — no custom sampler needed since pair/triplet construction already happens inside the dataset classes.
- **Training loop outline**: for each batch, forward all items (2 or 3 per sample) through the model with L2-normalisation, compute the selected loss, backward, optimizer step; track running loss; every epoch, run a quick Recall@1 check on a held-out slice of `get_retrieval_eval_dataloader()` to monitor progress (informational, not the final metric).
- **Checkpoint saving**: save best-by-Recall@1 (on the monitoring split) to `checkpoints/partB_embed_best.pt`, storing `{"state_dict","backbone","loss_type","embedding_dim","recall@1","args"}`.

### 5.4 Retrieval Evaluation (eval_partB.py — TO CREATE)

- **Gallery**: run the trained embedding model over `get_retrieval_eval_dataloader()` once (no shuffling — it's already `shuffle=False`), collect `(embedding, label)` for every item → this is both the query pool and the gallery (standard leave-one-out retrieval: for each query, exclude itself from its own gallery when ranking).
- **Distance**: since embeddings are L2-normalized, use cosine similarity (`emb @ gallery.T`) — equivalent to negative squared L2 distance up to a monotonic transform, so ranking is identical either way; document which one is used.
- **Metrics**: for each query, rank gallery items by similarity (excluding self), check whether the top-1 (Recall@1, required) / any of top-5 (Recall@5, recommended) share the query's class label; average over all queries.
- **Output**: print and save `results/partB_results.csv` with columns `loss_type,recall@1,recall@5`.

### 5.5 Visualisation Scripts

- **`visualize_retrieval.py`** (TO CREATE): CLI arg `--query_idx`. Load the Part B checkpoint, embed the full eval pool, take the query at that index, retrieve its top-5 nearest neighbours by cosine similarity, and save a `matplotlib` figure to `results/figures/retrieval_{query_idx}.png` showing the query image on the left and the 5 retrieved images beside it (label each with its class name and similarity score).
- **`visualize_embeddings.py`** (TO CREATE): embed a subset (e.g., 1000–2000 items) of the eval pool, run `sklearn.manifold.TSNE(n_components=2)` on the embeddings, scatter-plot with one colour per FashionMNIST class (10-colour categorical palette + legend), save to `results/figures/tsne_embeddings.png`. This plot is the primary qualitative evidence for "did the retrieval model learn meaningful similarity."

## 6. Part C — Compression

### 6.1 Pruning (prune_partC.py — TO CREATE)

- **Chosen method**: magnitude-based unstructured pruning via `torch.nn.utils.prune.l1_unstructured` (or `global_unstructured` across all `Conv2d`/`Linear` weights). **Justification**: it's the simplest method that directly targets "which parameters matter least" using the weight magnitudes already trained by Part B, requires no architecture change (so the exact same forward pass / embedding dimension is preserved for a clean before/after retrieval comparison), and is well-supported natively in PyTorch without extra dependencies — appropriate given the assignment only requires justifying *a* choice, not benchmarking every pruning method.
- **Ratio schedule**: prune the Part B checkpoint at 20%, 40%, 60% global sparsity (three separate runs), each starting from the same unpruned Part B weights (not iteratively compounding on the previous pruning result), so the three points are directly comparable.
- **Fine-tuning after pruning**: after applying each pruning mask, fine-tune for a handful of epochs (e.g., 3–5) on the same `get_metric_dataloader` used in Part B, with the loss/margin held fixed, to let the surviving weights recover retrieval quality. Use `prune.remove(...)` after fine-tuning to bake the mask into the weights permanently before evaluation/saving.
- **Evaluation**: run `eval_partB.py`'s retrieval logic (import/reuse it) on the Part B checkpoint before pruning and on each fine-tuned pruned checkpoint, recording Recall@1 at each ratio.

### 6.2 Knowledge Distillation (distill_partC.py — TO CREATE)

- **Teacher**: the frozen Part B retrieval model (backbone + embedding head), `eval()` mode, no gradient.
- **Student**: `CompactSeparableCNN(embedding_dim=64)` from `src/models.py` with the same L2-normalisation applied to its output as the teacher (§5.1) — trained from scratch (random init), since it's a smaller, architecturally-different network with no compatible pretrained weights to inherit.
- **Distillation objective**: for each training image, minimise the distance between student and teacher embeddings — recommend cosine-similarity loss `1 - cos(e_student, e_teacher)` (scale-invariant, matches how retrieval similarity is actually measured) as the primary loss, optionally averaged with embedding-space MSE as a secondary term. Optionally add the student's own triplet/contrastive loss (same as Part B) as an auxiliary term so the student also learns directly from labels, not only by mimicking the teacher — document whichever combination is used and its weighting.
- **Training loop outline**: reuse `get_metric_dataloader` (unpaired single images are enough for pure distillation; the fixed pair/triplet loaders work too — the extra pair/triplet items are simply also passed through both networks) → forward the batch through both frozen teacher and trainable student → compute distillation (+ optional supervised) loss → backward on student only → optimizer step.
- **Evaluation**: run the same `eval_partB.py` retrieval logic on the distilled student.

### 6.3 Results & Discussion (results/partC_results.csv — TO CREATE)

Columns: `method,recall@1,flops,num_params,compression_ratio`, with rows for: `partB_baseline` (uncompressed Part B model), `pruned_20`, `pruned_40`, `pruned_60`, `distilled_student`. `compression_ratio` = baseline params (or FLOPs) ÷ this row's params (or FLOPs) — report both a param-based and FLOPs-based ratio if space allows, since unstructured pruning does not reduce dense-tensor FLOPs the way distillation to a smaller architecture does (worth calling out explicitly in the report: pruning here mainly reduces stored non-zero weights / model size, not raw inference FLOPs, unless sparse kernels are used).

## 7. Part D — Robust Metric Learning (Extension)

### 7.1 Robust Training Script (train_partD_robust.py — TO CREATE)

- Structurally a copy of `train_partB.py`'s procedure: same backbone selection, same `--partA_ckpt` loaded from the **same** Part A checkpoint used for Part B (do not re-run `train_partA.py`), same loss function/margin, same embedding dim, same optimizer/epochs — the only intended difference is data augmentation applied to the training images before they reach the model.
- **Stronger augmentation list** (applied on top of the tensors returned by `get_metric_dataloader`, e.g., via a `torchvision.transforms` pipeline wrapped around each batch — `data.py` itself is untouched):
  - `transforms.RandomRotation(degrees=15)` (random rotation / small affine translation — `RandomAffine` covers both in one call if preferred),
  - additive Gaussian noise (custom transform: `x + torch.randn_like(x) * sigma`, e.g. `sigma=0.05–0.1`),
  - `transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))`,
  - `transforms.RandomErasing(p=0.5)` (random erasing / occlusion),
  - `transforms.ColorJitter(brightness=0.3, contrast=0.3)` (brightness/contrast changes).
- **Checkpoint**: save separately to `checkpoints/partD_robust_embed_best.pt`, structurally identical metadata to the Part B checkpoint so `eval_partD.py` can load both interchangeably.

### 7.2 Corruption Test Sets

Implement in `corruptions.py` as four separate, independently-selectable transforms (each a callable taking a tensor batch/image and returning a corrupted version), matching four of the brief's suggested types:
1. **Gaussian noise** — additive noise at a fixed eval-time severity (e.g. `sigma=0.15`, higher than the training-time noise so it's a genuine held-out corruption).
2. **Blur** — `GaussianBlur` with a fixed kernel/sigma at eval time.
3. **Random erasing / occlusion** — deterministic occlusion (fixed-size box or `RandomErasing` with a fixed seed per image so results are reproducible run-to-run).
4. **Rotation** — fixed-angle rotation (e.g. 25°) rather than the random small-angle range used in training augmentation, so it probes generalisation beyond what robust training saw.

Each corruption is applied **only to query images**; the gallery embeddings are always computed from clean images — implement this as two separate embedding passes (one clean pass for the gallery/reference, one per-corruption pass for queries) inside `eval_partD.py`, not by corrupting the whole eval set.

### 7.3 Evaluation Script (eval_partD.py — TO CREATE)

- Load both checkpoints: `partB_embed_best.pt` (normal) and `partD_robust_embed_best.pt` (robust).
- For each model, build one clean gallery from `get_retrieval_eval_dataloader()`.
- Evaluate 5 settings per model: `clean`, `noise`, `blur`, `erasing`, `rotation` — for `clean`, queries = gallery images themselves (leave-one-out as in Part B); for each corrupted setting, queries = the same eval pool passed through that one corruption transform, ranked against the untouched clean gallery.
- **Report per model × setting**: Recall@1, Recall@5. Then, per model, compute **average corrupted Recall@1** and **average corrupted Recall@5** across the 4 corruption types (excluding clean from the average).
- **Output**: `results/partD_results.csv` with columns `model,setting,recall@1,recall@5` (10 rows: 2 models × 5 settings, i.e., clean + 4 corruptions — plus 2 extra summary rows per model for the corrupted averages, e.g. `setting="corrupted_avg"`). Do not collapse the 4 corruption types into a single mixed number anywhere except that explicit average row.

## 8. Configuration (src/config.py — EXISTS)

Existing values (all fixed protocol unless noted):
- `DATA_ROOT = "./data"` — download/cache location, safe to leave as-is.
- `SEED = 42` — **fixed**, must not change.
- `PART_A_MODELS = ("cnn", "separable_cnn")` — **fixed**, the exact two backbones Part A must compare.
- `COMPRESSION_STUDENT_MODEL = "compact_separable_cnn"` — **fixed**, the exact Part C distillation student.
- `CLASSIFICATION_BATCH_SIZE = 64` — changeable.
- `CLASSIFICATION_TRAIN_SIZE = 12000`, `CLASSIFICATION_VAL_SIZE = 2000` — **fixed**.
- `METRIC_BATCH_SIZE = 64` — changeable.
- `METRIC_TRAIN_SIZE = 10000`, `METRIC_EVAL_SIZE = 2000` — **fixed**.

New config keys to add (own training-script args or a small local config, not by editing the values above — but new *additive* constants can live in `src/config.py` if desired, e.g. as a bottom section clearly marked "student-added, non-protocol"):
- `EMBEDDING_DIM = 64` — Part B/C/D embedding size.
- `LOSS_TYPE = "triplet"` — default metric-learning loss selection.
- `TRIPLET_MARGIN = 0.3`, `CONTRASTIVE_MARGIN = 1.0`.
- `PRUNING_RATIOS = (0.2, 0.4, 0.6)` — Part C pruning schedule.
- `CORRUPTION_TYPES = ("noise", "blur", "erasing", "rotation")` — Part D corruption list.
- `ROBUST_AUGMENTATION = {...}` — Part D augmentation severities (rotation degrees, noise sigma, blur kernel/sigma, erasing prob, jitter strength).

## 9. Results Directory Layout

```
results/
├── partA_results.csv        # model,test_acc,macro_f1,num_params,flops
├── partB_results.csv        # loss_type,recall@1,recall@5
├── partC_results.csv        # method,recall@1,flops,num_params,compression_ratio
├── partD_results.csv        # model,setting,recall@1,recall@5 (+ corrupted_avg rows)
└── figures/
    ├── retrieval_<idx>.png       # one or more query+top-5 grids
    └── tsne_embeddings.png
```

## 10. Checkpoint Strategy

| Checkpoint | Location | Produced by | Consumed by |
|---|---|---|---|
| Part A best (per backbone) | `checkpoints/partA_{cnn,separable_cnn}_best.pt` | `train_partA.py` | `eval_partA.py`; selected one feeds `train_partB.py` and `train_partD_robust.py` |
| Part B embedding model | `checkpoints/partB_embed_best.pt` | `train_partB.py` (init'd from selected Part A ckpt) | `eval_partB.py`, `visualize_retrieval.py`, `visualize_embeddings.py`, `prune_partC.py`, `distill_partC.py` (teacher), `eval_partD.py` |
| Part C pruned | `checkpoints/partC_pruned_{20,40,60}.pt` | `prune_partC.py` (from Part B ckpt) | `results/partC_results.csv` evaluation |
| Part C distilled student | `checkpoints/partC_distilled_student.pt` | `distill_partC.py` (student trained against Part B teacher) | `results/partC_results.csv` evaluation |
| Part D robust embedding model | `checkpoints/partD_robust_embed_best.pt` | `train_partD_robust.py` (init'd from **same** Part A ckpt as Part B) | `eval_partD.py` |

Each checkpoint file should be a dict with at minimum `{"state_dict", "model_name"/"backbone", "embedding_dim" (if applicable), key metric at save time, "args"}` so any script can sanity-check compatibility before loading.

## 11. Run Instructions

```bash
# 0. Setup
pip install -r requirements.txt

# 1. Part A — train both backbones, evaluate, select one
python train_partA.py --model cnn --epochs 15
python train_partA.py --model separable_cnn --epochs 15
python eval_partA.py --checkpoints checkpoints/partA_cnn_best.pt checkpoints/partA_separable_cnn_best.pt
# -> inspect results/partA_results.csv, record the selected backbone name, e.g. SELECTED=separable_cnn

# 2. Part B — retrieval, initialised from the selected Part A checkpoint
python train_partB.py --backbone $SELECTED --partA_ckpt checkpoints/partA_${SELECTED}_best.pt --loss triplet --epochs 20
python eval_partB.py --checkpoint checkpoints/partB_embed_best.pt
python visualize_retrieval.py --checkpoint checkpoints/partB_embed_best.pt --query_idx 0
python visualize_embeddings.py --checkpoint checkpoints/partB_embed_best.pt

# 3. Part C — compression of the Part B model
python prune_partC.py --checkpoint checkpoints/partB_embed_best.pt --ratios 0.2 0.4 0.6 --finetune_epochs 5
python distill_partC.py --teacher_checkpoint checkpoints/partB_embed_best.pt --epochs 20
# -> results/partC_results.csv

# 4. Part D — robust retrieval extension, initialised from the SAME Part A checkpoint as step 2
python train_partD_robust.py --backbone $SELECTED --partA_ckpt checkpoints/partA_${SELECTED}_best.pt --loss triplet --epochs 20
python eval_partD.py --normal_checkpoint checkpoints/partB_embed_best.pt --robust_checkpoint checkpoints/partD_robust_embed_best.pt
# -> results/partD_results.csv
```

## 12. Report Checklist

| Report question (from the brief) | Part | Where the answer comes from |
|---|---|---|
| Which backbone would you keep after comparing CNN and separable CNN, and why? | A | `results/partA_results.csv` (accuracy, macro F1, params, FLOPs) + §4.4 selection rule |
| Did your retrieval model learn meaningful similarity? | B | `results/partB_results.csv` (Recall@1/5) + `visualize_retrieval.py` and `visualize_embeddings.py` qualitative evidence |
| How much performance was preserved after pruning and distillation? | C | `results/partC_results.csv` — Recall@1 at each pruning ratio and for the distilled student, vs. Part B baseline |
| What final model would you deploy, and why? | C (+ A/B) | Tradeoff discussion combining Recall@1, FLOPs, and param count across all Part C rows, referencing platform's "limited hardware" constraint |
| Did robust metric-learning training improve retrieval under corrupted queries, and did it change your deployment recommendation? | D | `results/partD_results.csv` — normal vs. robust model on clean + each corruption type + corrupted averages |
| (Implicit, required by brief) Whether robust training reduced clean retrieval performance | D | `results/partD_results.csv` clean row, normal vs. robust |
| (Implicit, required by brief) Which corruption types were most difficult | D | Per-corruption Recall@1/5 comparison within `results/partD_results.csv` |

Also required in the written report regardless of the Q&A list above: full results tables for all four parts, and clear run instructions (§11) sufficient to reproduce every checkpoint and CSV from scratch.
