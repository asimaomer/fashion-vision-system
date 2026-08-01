# Technical Specification — Fashion Vision System

This document translates `design_spec.md` into implementable contracts: exact signatures, tensor shapes, config keys, and file-by-file responsibilities. Every value below (channel sizes, feature dims, model-name strings, config defaults) is read directly from `src/config.py` and `src/models.py` as they currently exist — nothing is invented that contradicts those files. Where a convenience name in a naive template (e.g. `"standard"`/`"separable"` model names, `.pth` extensions) would conflict with what `src/models.py`'s `build_model()` and `config.PART_A_MODELS` actually use, this spec uses the real names and flags the correction inline.

## 0. Conventions Used in This Document

- **Type annotations**: Python 3.10+ style (`int | None`, `tuple[float, ...]`, builtin generics).
- **Tensor shape notation**: `(N, C, H, W)` for image batches, `(N, D)` for embedding batches, `(N,)` for label vectors. FashionMNIST images are single-channel: `C=1`, `H=W=28`.
- **Must** = hard requirement from the brief / `design_spec.md`. **Should** = recommended default. **May** = optional enhancement.
- **[EXISTS]** — file/symbol already implemented in the repo; do not change.
- **[EXISTS — IMPLEMENT INTERNALS]** — scaffold/class already defined; specific internals are `NotImplementedError`/TODO and must be written.
- **[TO CREATE]** — file/symbol does not exist yet.
- Model registry names are exactly `"cnn"`, `"separable_cnn"`, `"compact_separable_cnn"` (from `config.PART_A_MODELS` and `config.COMPRESSION_STUDENT_MODEL`, consumed by `build_model(name, ...)` in `src/models.py`). All CLI `--model`/`--backbone` flags in this document use these three strings, not generic names like `standard`/`separable`.
- Checkpoint files use the `.pt` extension, matching the convention already established in `design_spec.md` §10.

---

## 1. src/config.py — Configuration Contract [EXISTS]

### 1.1 Existing fields (read verbatim from the file)

| Name | Type | Default | Used by |
|---|---|---|---|
| `DATA_ROOT` | `str` | `"./data"` | All parts — passed to `datasets.FashionMNIST(root=...)` inside `data.py` |
| `SEED` | `int` | `42` | All parts — subset selection, DataLoader generators, training seeding |
| `PART_A_MODELS` | `tuple[str, str]` | `("cnn", "separable_cnn")` | Part A — the exact two backbones to train/compare |
| `COMPRESSION_STUDENT_MODEL` | `str` | `"compact_separable_cnn"` | Part C — the fixed distillation student |
| `CLASSIFICATION_BATCH_SIZE` | `int` | `64` | Part A — `get_classification_dataloaders(batch_size=...)` |
| `CLASSIFICATION_TRAIN_SIZE` | `int` | `12000` | Part A — fixed train subset size |
| `CLASSIFICATION_VAL_SIZE` | `int` | `2000` | Part A — fixed val subset size |
| `METRIC_BATCH_SIZE` | `int` | `64` | Part B/C/D — `get_metric_dataloader(batch_size=...)` |
| `METRIC_TRAIN_SIZE` | `int` | `10000` | Part B/C/D — fixed metric-learning train subset size |
| `METRIC_EVAL_SIZE` | `int` | `2000` | Part B/C/D — fixed retrieval eval/gallery subset size |

`SEED`, `PART_A_MODELS`, `COMPRESSION_STUDENT_MODEL`, `CLASSIFICATION_TRAIN_SIZE`, `CLASSIFICATION_VAL_SIZE`, `METRIC_TRAIN_SIZE`, `METRIC_EVAL_SIZE` are fixed protocol values per the file's own docstring — must not be edited. Batch sizes may be changed.

### 1.2 New fields to add (append to `src/config.py`, clearly marked as additive/non-protocol)

```python
# --- Student-added config (not part of the fixed cross-student protocol) ---

EMBEDDING_DIM: int = 64          # Part B/C/D embedding output size; matches design_spec.md §5.1
LOSS_TYPE: str = "triplet"       # "triplet" or "contrastive" — default metric-learning loss
TRIPLET_MARGIN: float = 0.3      # margin for TripletLoss
CONTRASTIVE_MARGIN: float = 1.0  # margin for ContrastiveLoss

PRUNING_RATIOS: tuple[float, ...] = (0.2, 0.4, 0.6)  # Part C pruning sweep, design_spec.md §6.1
DISTILL_ALPHA: float = 1.0       # weight on the teacher-student cosine distillation loss

CORRUPTION_TYPES: tuple[str, ...] = ("gaussian_noise", "blur", "erasing", "rotation")  # required 4, design_spec.md §7.2
CORRUPTION_SEVERITY: int = 1     # 1 (mild) .. 3 (strong) — scales each corruption transform

RECALL_KS: list[int] = [1, 5]    # Recall@K values computed everywhere retrieval is evaluated
```

`EMBEDDING_DIM=64` and the split `TRIPLET_MARGIN`/`CONTRASTIVE_MARGIN` intentionally match `design_spec.md` §5.1–5.2 rather than a generic `128`/single-`MARGIN` default, to keep the two documents consistent. `CORRUPTION_TYPES` lists the 4 required types from `design_spec.md` §7.2; `brightness`/`contrast` (§7 of the brief's suggested list) is a `May`-level 5th type, not required.

---

## 2. src/data.py — Data Pipeline Contract [EXISTS — DO NOT MODIFY]

### 2.1 What the file provides

```python
def get_classification_dataloaders(
    batch_size: int = 64,
    train_size: int = CLASSIFICATION_TRAIN_SIZE,   # 12000
    val_size: int = CLASSIFICATION_VAL_SIZE,        # 2000
    seed: int = SEED,                               # 42
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Returns (train_loader, val_loader, test_loader)."""
```
- **train_loader**: `Subset` of FashionMNIST-train, indices `[0:train_size]` of a fixed `SEED`-permuted index list; batches of `(image: (N,1,28,28) float32 in [0,1], label: (N,) int64)`; `shuffle=True`, generator seeded with `seed`.
- **val_loader**: `Subset` of FashionMNIST-train, indices `[train_size:train_size+val_size]` of the same permutation; `shuffle=False`.
- **test_loader**: the full FashionMNIST test split (10,000 images); `shuffle=False`.
- **Transform**: `transforms.ToTensor()` only — no normalization, no augmentation.

```python
class ContrastiveFashionDataset(Dataset):
    def __init__(self, train: bool = True, subset_size: int = METRIC_TRAIN_SIZE, seed: int = SEED) -> None: ...
    def __len__(self) -> int: ...
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (image_a: (1,28,28), image_b: (1,28,28), target: scalar float32 — 1.0 if same class else 0.0)."""
```
- `train=True`: pairs drawn from a fixed `subset_size`-item (`METRIC_TRAIN_SIZE=10000`) permutation of FashionMNIST-train.
- `train=False`: pairs drawn from the full FashionMNIST test split.
- Pairing is ~50/50 same-class/different-class, deterministic given `seed`.

```python
class TripletFashionDataset(Dataset):
    def __init__(self, train: bool = True, subset_size: int = METRIC_TRAIN_SIZE, seed: int = SEED) -> None: ...
    def __len__(self) -> int: ...
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (anchor: (1,28,28), positive: (1,28,28), negative: (1,28,28)) — all ToTensor, no labels returned."""
```
Same train/test subset logic as `ContrastiveFashionDataset`. Both classes expose `self.targets: list[int]` (length `len(self.base)`) and `self.indices_by_class: dict[int, list[int]]` — public attributes usable by a custom sampler (see §2.3) without modifying the file.

```python
def get_metric_dataloader(
    loss_name: str,                      # "contrastive" or "triplet"
    batch_size: int = 64,
    subset_size: int = METRIC_TRAIN_SIZE,
    seed: int = SEED,
) -> DataLoader:
    """Returns a shuffled DataLoader over ContrastiveFashionDataset or TripletFashionDataset (train=True)."""
```

```python
def get_retrieval_eval_dataloader(
    batch_size: int = 256,
    eval_size: int = METRIC_EVAL_SIZE,   # 2000
    seed: int = SEED,
) -> DataLoader:
    """Returns a shuffle=False DataLoader over a fixed eval_size subset of the FashionMNIST test split; batches of (image: (N,1,28,28), label: (N,))."""
```

### 2.2 Dataset splits and sizes

| Split | Source | Size | Used by |
|---|---|---|---|
| Classification train | FashionMNIST-train subset | 12,000 | Part A training |
| Classification val | FashionMNIST-train subset | 2,000 | Part A model selection (best checkpoint) |
| Classification test | FashionMNIST-test (full) | 10,000 | Part A final evaluation |
| Metric-learning train | FashionMNIST-train subset | 10,000 | Part B/C/D training (pairs/triplets built from this pool) |
| Retrieval eval/gallery | FashionMNIST-test subset | 2,000 | Part B/C/D retrieval evaluation (gallery = query pool) |

Class count: **10** (FashionMNIST classes, indices `0`–`9`).

### 2.3 Pair and Triplet Sampler [TO CREATE — src/samplers.py]

`data.py`'s `get_metric_dataloader` returns pre-shuffled batches with no class-balance guarantee, which limits in-batch hard-negative mining. A class-balanced batch sampler is layered on top **without editing `data.py`**, by constructing `TripletFashionDataset`/`ContrastiveFashionDataset` directly (both are public exports of `data.py`) and passing a custom `batch_sampler` to a plain `torch.utils.data.DataLoader`.

```python
class BalancedBatchSampler(Sampler[list[int]]):
    """
    Yields batches where each batch contains exactly
    n_classes classes and n_samples samples per class.

    Args:
        labels: Sequence[int] — labels for every index in the dataset;
                 pass dataset.targets from ContrastiveFashionDataset/TripletFashionDataset (data.py:115/156)
        n_classes: int — number of distinct classes per batch
        n_samples: int — number of samples per class per batch
        seed: int — for reproducible shuffling within each class's index pool

    __len__ -> int: number of batches per epoch (floor(len(labels) / (n_classes * n_samples)))
    __iter__ -> Iterator[list[int]]: yields index lists of length (n_classes * n_samples)
    """
    def __init__(self, labels: Sequence[int], n_classes: int, n_samples: int, seed: int = SEED) -> None: ...
    def __iter__(self) -> Iterator[list[int]]: ...
    def __len__(self) -> int: ...
```

- **Location**: `src/samplers.py`.
- **Recommended values**: `n_classes=8`, `n_samples=8` → batch size 64, matching `config.METRIC_BATCH_SIZE`. With 10 total classes this samples 8 of 10 classes per batch (acceptable; full 10×~6.4 is not integral at batch size 64).
- **Usage**: `DataLoader(dataset, batch_sampler=BalancedBatchSampler(dataset.targets, 8, 8))` — dataset is `TripletFashionDataset(train=True)` or `ContrastiveFashionDataset(train=True)` constructed directly, bypassing `get_metric_dataloader`'s own `DataLoader` wrapping but reusing its exact dataset classes and `SEED`-driven pairing/tripleting logic.
- This sampler is **optional** infrastructure for the `"batch_hard"` mining mode of `TripletLoss`/`ContrastiveLoss` (§4). `train_partB.py`'s default path can use `get_metric_dataloader` directly with data.py's pre-formed pairs/triplets (§4 `"pretriplet"`/`"prepair"` mode) without this sampler at all.

---

## 3. src/models.py — Model Contract

### 3.1 StandardCNN [EXISTS — DO NOT MODIFY]

```python
class StandardCNN(nn.Module):
    def __init__(self, num_classes: int = 10, embedding_dim: int | None = None, input_channels: int = 1) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...   # x: (N, input_channels, 28, 28)
```

Layer-by-layer (`input_channels=1`):

| Layer | Params shape | Output shape |
|---|---|---|
| `Conv2d(1, 32, k=3, pad=1)` | `(32,1,3,3)+bias(32)` | `(N,32,28,28)` |
| `ReLU` | — | `(N,32,28,28)` |
| `MaxPool2d(2)` | — | `(N,32,14,14)` |
| `Conv2d(32, 64, k=3, pad=1)` | `(64,32,3,3)+bias(64)` | `(N,64,14,14)` |
| `ReLU` | — | `(N,64,14,14)` |
| `MaxPool2d(2)` | — | `(N,64,7,7)` |
| `Conv2d(64, 128, k=3, pad=1)` | `(128,64,3,3)+bias(128)` | `(N,128,7,7)` |
| `ReLU` | — | `(N,128,7,7)` |
| `AdaptiveAvgPool2d((1,1))` | — | `(N,128,1,1)` |
| `flatten(1)` | — | `(N,128)` |
| `Linear(128, output_dim)` where `output_dim = embedding_dim or num_classes` | `(output_dim,128)+bias(output_dim)` | `(N, output_dim)` |

**Parameter count formula**: `320 + 18,496 + 73,856 + 129·output_dim = 92,672 + 129·output_dim`.
For `num_classes=10`: **93,962** params. For `embedding_dim=64` (Part B): **93,248** params.

### 3.2 SeparableCNN [EXISTS SCAFFOLD — IMPLEMENT INTERNALS]

The only missing piece is `DepthwiseSeparableBlock.__init__`/`forward` (`src/models.py:56-75`). Currently:
```python
self.block = nn.Identity()
raise NotImplementedError("Implement DepthwiseSeparableBlock before training SeparableCNN.")
```
Both lines must be **removed and replaced**. `forward` (`return self.block(x)`) is already correct and needs no change. `SeparableCNN.__init__`/`forward` and `CompactSeparableCNN.__init__`/`forward` (the macro-architecture around the block) are already correct and must not change.

```python
class DepthwiseSeparableBlock(nn.Module):
    """
    Replaces a standard Conv2d(in_channels, out_channels, kernel_size=3, padding=1) with:
      1. Depthwise conv: Conv2d(in_channels, in_channels, kernel_size=3, stride=stride,
                                 padding=1, groups=in_channels, bias=False) -> BatchNorm2d -> ReLU
      2. Pointwise conv: Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
                                 -> BatchNorm2d -> ReLU

    Args:
        in_channels: int
        out_channels: int
        stride: int = 1   # applied to the depthwise stage only

    Forward input:  (N, in_channels, H, W)
    Forward output: (N, out_channels, ceil(H/stride), ceil(W/stride))
    """
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
```

Instantiated three times inside `SeparableCNN.features` exactly as already wired in the scaffold — **do not change these call sites**:
`DepthwiseSeparableBlock(32, 64, stride=2)`, `DepthwiseSeparableBlock(64, 128, stride=2)`, `DepthwiseSeparableBlock(128, 128, stride=1)`.

Full `SeparableCNN` shape trace (`input_channels=1`):

| Stage | Output shape |
|---|---|
| `stem`: `Conv2d(1,32,3,pad=1)`+`ReLU` | `(N,32,28,28)` |
| `Block(32→64, stride=2)` | `(N,64,14,14)` |
| `Block(64→128, stride=2)` | `(N,128,7,7)` |
| `Block(128→128, stride=1)` | `(N,128,7,7)` |
| `AdaptiveAvgPool2d((1,1))` + flatten | `(N,128)` |
| `Linear(128, output_dim)` | `(N, output_dim)` |

**Parameter count formula** (per block: `9·in_ch` depthwise + `2·in_ch` BN + `in_ch·out_ch` pointwise + `2·out_ch` BN = `11·in_ch + in_ch·out_ch + 2·out_ch`):
- stem: `320`
- block(32,64): `11·32 + 32·64 + 2·64 = 2,528`
- block(64,128): `11·64 + 64·128 + 2·128 = 9,152`
- block(128,128): `11·128 + 128·128 + 2·128 = 18,048`
- Total: `320 + 2,528 + 9,152 + 18,048 + 129·output_dim = 30,048 + 129·output_dim`.

For `num_classes=10`: **31,338** params — roughly **1/3** of `StandardCNN`'s 93,962, illustrating the expected efficiency gain from depthwise separable convolutions (Chollet 2017).

### 3.3 EmbeddingHead / L2-normalisation [TO CREATE — add to src/models.py]

`StandardCNN`, `SeparableCNN`, and `CompactSeparableCNN` **already** accept `embedding_dim: int | None` and, when set, build `self.head = nn.Linear(feature_dim, embedding_dim)` in place of the classifier (`feature_dim` is `128` for `StandardCNN`/`SeparableCNN`, `64` for `CompactSeparableCNN`). A separate pool→flatten→linear "EmbeddingHead" module would duplicate that existing constructor behaviour and is **not** added. What genuinely does not exist yet is **output L2-normalisation** — none of the three classes normalise their `forward()` output.

```python
class L2Norm(nn.Module):
    """
    Forward input:  (N, D) raw embedding
    Forward output: (N, D) unit-norm embedding, F.normalize(x, p=2, dim=1)
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
```

### 3.4 RetrievalModel [TO CREATE — add to src/models.py]

```python
class RetrievalModel(nn.Module):
    """
    Wraps a Part A/C backbone (built with embedding_dim set, so its own `head`
    already outputs embedding_dim rather than num_classes) with L2Norm.

    Args:
        backbone: nn.Module — StandardCNN, SeparableCNN, or CompactSeparableCNN
                   instance constructed with embedding_dim=<config.EMBEDDING_DIM>

    Forward input:  (N, 1, 28, 28)
    Forward output: (N, embedding_dim) — L2-normalised
    """
    def __init__(self, backbone: nn.Module) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str, model_name: str, embedding_dim: int) -> "RetrievalModel":
        """
        model_name: one of "cnn", "separable_cnn", "compact_separable_cnn" (matches build_model()).
        Builds backbone = build_model(model_name, embedding_dim=embedding_dim), loads the
        checkpoint's state dict with strict=False, skipping keys under "head." (shape mismatch:
        the Part A checkpoint's head is (num_classes,128); the new head is (embedding_dim,128)).
        Only stem/features weights transfer; head is left at its fresh random init.
        """
        ...
```

`from_checkpoint`'s `model_name` argument is required because Part A checkpoints (§5) store `model_name ∈ {"cnn","separable_cnn"}` for reload via `build_model`; it is not inferred from the file.

### 3.5 CompactSeparableCNN [EXISTS — describe role]

```python
class CompactSeparableCNN(nn.Module):
    def __init__(self, num_classes: int = 10, embedding_dim: int | None = None, input_channels: int = 1) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
```

Architecture (`input_channels=1`): `stem Conv2d(1,16,3,pad=1)-ReLU` → `Block(16→32,stride2)` → `Block(32→64,stride2)` → `Block(64→64,stride1)` → `AdaptiveAvgPool2d((1,1))` → flatten → `Linear(64, output_dim)`.

Shape trace: `(N,16,28,28) → (N,32,14,14) → (N,64,7,7) → (N,64,7,7) → (N,64) → (N,output_dim)`.

**Parameter count formula**: stem `160` + block(16,32) `11·16+16·32+2·32=752` + block(32,64) `11·32+32·64+2·64=2,528` + block(64,64) `11·64+64·64+2·64=4,928` + `65·output_dim` = `8,368 + 65·output_dim`. For `embedding_dim=64` (Part C use): **12,528** params.

Requires **no additional architecture work** once `DepthwiseSeparableBlock` (§3.2) is implemented — `build_model("compact_separable_cnn", embedding_dim=config.EMBEDDING_DIM)` already works. Its weights are **not** trained in Part A; it is trained from scratch as the **distillation student** in `distill_partC.py` (§12), with a `RetrievalModel` wrapper (§3.4) applied identically to how the Part B backbone is wrapped.

---

## 4. src/losses.py [TO CREATE]

### 4.1 TripletLoss

```python
class TripletLoss(nn.Module):
    """
    Margin-based triplet loss over L2-normalised embeddings.

    Args:
        margin: float          # from config.TRIPLET_MARGIN (0.3)
        mining: str = "pretriplet"   # "pretriplet" | "batch_hard"

    Two supported calling conventions, selected by which forward overload is invoked:

    forward(anchor: (N,D), positive: (N,D), negative: (N,D)) -> torch.Tensor
        "pretriplet" mode: consumes triplets already formed by
        data.py's TripletFashionDataset / get_metric_dataloader(loss_name="triplet").
        loss = max(0, ||anchor-positive||_2 - ||anchor-negative||_2 + margin), mean over batch.
        This is the default path wired into train_partB.py.

    forward(embeddings: (N,D), labels: (N,)) -> tuple[torch.Tensor, dict]
        "batch_hard" mode: requires a class-balanced batch (see BalancedBatchSampler, §2.3).
        For each anchor: hardest positive = same-class embedding with max distance;
        hardest negative = different-class embedding with min distance.
        Returns (scalar loss, {"num_valid_triplets": int, "mean_pos_dist": float, "mean_neg_dist": float}).
    """
    def __init__(self, margin: float, mining: str = "pretriplet") -> None: ...
    def forward(self, *args) -> torch.Tensor | tuple[torch.Tensor, dict]: ...
```

### 4.2 ContrastiveLoss

```python
class ContrastiveLoss(nn.Module):
    """
    Args:
        margin: float   # from config.CONTRASTIVE_MARGIN (1.0)
        mining: str = "prepair"   # "prepair" | "all_pairs"

    forward(emb_a: (N,D), emb_b: (N,D), target: (N,)) -> torch.Tensor
        "prepair" mode: consumes pairs already formed by data.py's ContrastiveFashionDataset /
        get_metric_dataloader(loss_name="contrastive"). target[i]==1.0 for same-class pairs.
        loss_i = target_i * d_i^2 + (1-target_i) * max(0, margin - d_i)^2, where d_i = ||emb_a_i - emb_b_i||_2.
        Returns mean over batch. This is the default path wired into train_partB.py.

    forward(embeddings: (N,D), labels: (N,)) -> torch.Tensor
        "all_pairs" mode: constructs all N*(N-1)/2 valid pairs within a
        (optionally class-balanced, via BalancedBatchSampler) batch and averages the same loss.
    """
    def __init__(self, margin: float, mining: str = "prepair") -> None: ...
    def forward(self, *args) -> torch.Tensor: ...
```

---

## 5. train_partA.py [TO CREATE]

### CLI Interface
```
python train_partA.py --model {cnn,separable_cnn} --epochs N --lr F --batch-size N --seed N --output-dir checkpoints/
```
`--model` choices are exactly `config.PART_A_MODELS` (`"cnn"`, `"separable_cnn"`), not generic names.

### Function Signatures

```python
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,          # from get_classification_dataloaders()[0]
    optimizer: Optimizer,
    criterion: nn.Module,        # nn.CrossEntropyLoss()
    device: torch.device,
    epoch: int,
) -> dict:
    """Returns {"loss": float, "acc": float}"""

def evaluate(
    model: nn.Module,
    loader: DataLoader,          # val_loader or test_loader
    device: torch.device,
) -> dict:
    """Returns {"loss": float, "acc": float, "macro_f1": float}  # macro_f1 via sklearn.metrics.f1_score(average="macro")"""

def count_parameters(model: nn.Module) -> int:
    """Returns sum(p.numel() for p in model.parameters() if p.requires_grad)."""

def compute_flops(model: nn.Module, input_size: tuple = (1, 1, 28, 28)) -> float:
    """
    Uses thop.profile(model, inputs=(torch.zeros(input_size),)) -> (macs, params);
    returns 2 * macs (FLOPs = 2 * MACs convention, stated explicitly in results output).
    """

def save_checkpoint(state: dict, path: str) -> None:
    """
    state must contain at minimum:
    {
      "epoch": int,
      "model_name": str,          # "cnn" or "separable_cnn" — matches build_model()'s name arg
      "model_state_dict": dict,
      "optimizer_state_dict": dict,
      "val_acc": float,
      "val_f1": float,
      "embedding_dim": None,      # always None for Part A checkpoints (classifier head, not embedding)
      "config": dict,             # snapshot of {SEED, CLASSIFICATION_*, args passed on CLI}
    }
    """
```

### Checkpoint filename convention
```
checkpoints/partA_{model_name}_best.pt        # model_name in {"cnn","separable_cnn"}
checkpoints/partA_{model_name}_epoch{N}.pt    # optional periodic snapshots
```

---

## 6. eval_partA.py [TO CREATE]

### CLI Interface
```
python eval_partA.py --checkpoint path/to/partA_checkpoint.pt
```
May accept multiple `--checkpoint` values to emit a single combined comparison table.

### Output
- Prints a results table to stdout.
- Saves/appends to `results/partA_results.csv` with columns:
  `model, accuracy, macro_f1, param_count, flops, inference_time_ms`
  (`inference_time_ms`: mean wall-clock time of `model(input_size)` over ~100 warm repetitions on `device`, single-image batch, reported for the "efficiency" requirement alongside FLOPs.)

---

## 7. train_partB.py [TO CREATE]

### CLI Interface
```
python train_partB.py --backbone-checkpoint checkpoints/partA_{selected}_best.pt --loss {triplet,contrastive} --epochs N --embedding-dim N --output-dir checkpoints/
```
`{selected}` ∈ `{"cnn","separable_cnn"}`, matching whichever `train_partA.py`/`eval_partA.py` run was selected per `design_spec.md` §4.4. `--embedding-dim` defaults to `config.EMBEDDING_DIM` (64).

### Key Implementation Details

```python
def build_retrieval_model(checkpoint_path: str, embedding_dim: int) -> RetrievalModel:
    """
    Reads model_name from the checkpoint dict (saved by train_partA.py), calls
    RetrievalModel.from_checkpoint(checkpoint_path, model_name, embedding_dim).
    """

def train_one_epoch_metric(
    model: RetrievalModel,
    loader: DataLoader,          # get_metric_dataloader(loss_name=...) OR a BalancedBatchSampler-backed loader
    loss_fn: nn.Module,          # TripletLoss or ContrastiveLoss (§4)
    optimizer: Optimizer,
    device: torch.device,
) -> dict:
    """
    Returns {"loss": float} in "pretriplet"/"prepair" mode, or
    {"loss": float, "num_valid_triplets": int} in "batch_hard" mode.
    """
```

Batches from `get_metric_dataloader(loss_name="triplet")` are `(anchor, positive, negative)` tuples of `(N,1,28,28)` tensors, each passed through `model` separately to produce three `(N,embedding_dim)` embedding tensors before `loss_fn(anchor_emb, positive_emb, negative_emb)`. `"contrastive"` batches are `(image_a, image_b, target)` with `target: (N,)`.

Every epoch, monitor Recall@1 on a validation slice of `get_retrieval_eval_dataloader()` (§8 `recall_at_k`) to select the best checkpoint — this is informational monitoring, not the final reported metric (that is computed by `eval_partB.py` on the full eval set).

### Checkpoint filename convention
```
checkpoints/partB_{loss_type}_best.pt   # loss_type in {"triplet","contrastive"}, keyed on best monitored Recall@1
```
Stored dict adds `{"backbone_model_name": str, "embedding_dim": int, "loss_type": str, "recall@1": float}` on top of the `save_checkpoint` fields from §5.

---

## 8. eval_partB.py [TO CREATE]

### CLI Interface
```
python eval_partB.py --checkpoint checkpoints/partB_triplet_best.pt
```
(No `--split val|test` flag: `get_retrieval_eval_dataloader()` only exposes one fixed eval subset of the FashionMNIST test split — there is no separate labeled retrieval val/test split in `data.py`. Any val/test distinction for retrieval monitoring is internal to `train_partB.py`'s own held-out slice, §7.)

### Core Function Signatures

```python
def build_gallery(
    model: RetrievalModel,
    loader: DataLoader,          # get_retrieval_eval_dataloader()
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
        embeddings: (N, D)   # N = config.METRIC_EVAL_SIZE (2000) by default
        labels:     (N,)
    """

def recall_at_k(
    query_embeddings: torch.Tensor,     # (Q, D)
    query_labels: torch.Tensor,          # (Q,)
    gallery_embeddings: torch.Tensor,    # (G, D)
    gallery_labels: torch.Tensor,        # (G,)
    k: int,
    exclude_self: bool = True,           # True when query pool == gallery pool (Part B/C); set False in Part D query-vs-clean-gallery evaluation
) -> float:
    """
    For each query, ranks gallery items by cosine similarity (embeddings are L2-normalised,
    so cosine similarity == dot product); excludes the query's own index from its own
    ranking when exclude_self=True (leave-one-out). Returns the fraction of queries for
    which a gallery item sharing the query's label appears in the top-k.
    """
```

In Part B/C, `query_embeddings/labels` and `gallery_embeddings/labels` are the **same** tensors (leave-one-out retrieval over the single 2,000-item eval pool) — `exclude_self=True`. In Part D (§14), queries are a **separately corrupted** pass over the same underlying images while the gallery stays clean, so query and gallery embeddings are numerically different tensors and `exclude_self=False` (index-based self-exclusion by original image index is still applied via a shared `orig_index` array, not via embedding equality).

### Output
Saves `results/partB_results.csv` with columns:
`checkpoint, loss_type, recall@1, recall@5` (values for `k` come from `config.RECALL_KS`).

---

## 9. visualize_retrieval.py [TO CREATE]

### CLI Interface
```
python visualize_retrieval.py --checkpoint checkpoints/partB_triplet_best.pt --query-index N --top-k 5 --output results/figures/retrieval_example.png
```

Output: a matplotlib figure grid — query image on the left, top-k nearest neighbours (from `build_gallery` + `recall_at_k`'s underlying ranking, reused as a `top_k_indices` helper) to the right, each labelled with FashionMNIST class name and cosine similarity/distance. Green border = correct class match, red = wrong.

---

## 10. visualize_embeddings.py [TO CREATE]

### CLI Interface
```
python visualize_embeddings.py --checkpoint checkpoints/partB_triplet_best.pt --n-samples 1000 --output results/figures/tsne_embeddings.png
```

Implementation notes:
- Embed `n_samples` items from `get_retrieval_eval_dataloader()` (`n_samples <= config.METRIC_EVAL_SIZE`, i.e. ≤2000).
- `sklearn.manifold.TSNE(n_components=2, perplexity=30, random_state=config.SEED)`.
- Scatter plot, one colour per class (10-colour categorical palette), legend using FashionMNIST class names:
  `T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot` (standard FashionMNIST label order, indices 0–9).

---

## 11. prune_partC.py [TO CREATE]

### CLI Interface
```
python prune_partC.py --checkpoint checkpoints/partB_triplet_best.pt --pruning-ratio 0.4 --finetune-epochs 5 --output-dir checkpoints/
```
`--pruning-ratio` defaults to sweeping all of `config.PRUNING_RATIOS` (`0.2, 0.4, 0.6`) in one run, each starting fresh from the unpruned checkpoint (not compounding), unless a single explicit `--pruning-ratio` value is passed.

### Implementation Contract

```python
def apply_global_magnitude_pruning(model: nn.Module, pruning_ratio: float) -> nn.Module:
    """
    Uses torch.nn.utils.prune.global_unstructured over every Conv2d.weight and
    Linear.weight in the model, pruning_method=prune.L1Unstructured, amount=pruning_ratio.
    Mutates and returns model in-place (weights zeroed, masks attached, structure unchanged).
    """

def make_pruning_permanent(model: nn.Module) -> nn.Module:
    """Calls prune.remove(module, "weight") on every pruned Conv2d/Linear, baking the mask into the weight tensor."""

def count_nonzero_parameters(model: nn.Module) -> int:
    """Returns sum((p != 0).sum().item() for p in model.parameters()) — actual post-prune sparsity."""
```

Evaluation after pruning (reusing `build_gallery`/`recall_at_k` from `eval_partB.py`):
- Report Recall@1 at three points per ratio: before pruning (== the Part B baseline, same for all ratios), immediately after pruning (before fine-tune), and after fine-tuning.
- Fine-tuning: `finetune-epochs` passes over `get_metric_dataloader(loss_name=<same as Part B>)` with the mask-carrying model, same `TripletLoss`/`ContrastiveLoss` and margin as Part B.
- Saves `checkpoints/partC_pruned_{ratio}.pt` per ratio (e.g. `partC_pruned_0.4.pt`).
- Saves `results/partC_pruning_results.csv` with columns:
  `pruning_ratio, stage, recall@1, nonzero_params, total_params` where `stage ∈ {"pre_prune","post_prune","post_finetune"}`.

---

## 12. distill_partC.py [TO CREATE]

### CLI Interface
```
python distill_partC.py --teacher-checkpoint checkpoints/partB_triplet_best.pt --epochs N --alpha 1.0 --output-dir checkpoints/
```
`--alpha` defaults to `config.DISTILL_ALPHA` (1.0).

### Loss Function

```python
def distillation_loss(
    student_embeddings: torch.Tensor,   # (N, D) — from RetrievalModel(build_model("compact_separable_cnn", embedding_dim=D))
    teacher_embeddings: torch.Tensor,   # (N, D) — from frozen RetrievalModel loaded from teacher_checkpoint, model.eval(), no grad
    alpha: float = 1.0,
) -> torch.Tensor:
    """
    Loss = alpha * (1 - F.cosine_similarity(student_embeddings, teacher_embeddings, dim=1)).mean()
    Teacher is frozen (requires_grad_(False), wrapped in torch.no_grad() during forward).
    Student (CompactSeparableCNN + L2Norm, trained from scratch) receives all gradients.
    """
```

`D` (student `embedding_dim`) must equal the teacher's `embedding_dim` (from the loaded checkpoint's `"embedding_dim"` field) so the cosine similarity is well-defined between the two embedding spaces — both use `config.EMBEDDING_DIM` (64) by default.

Training loop reuses `get_metric_dataloader(loss_name=<same as teacher's loss_type>)` batches purely as a source of images (labels/pairing structure not required for pure distillation, though an optional auxiliary `TripletLoss`/`ContrastiveLoss` term on the student's own embeddings may be added and weighted separately from `alpha`).

Saves `checkpoints/partC_student_best.pt` (keyed on best monitored student Recall@1).
Saves `results/partC_distill_results.csv` with columns:
`model, recall@1, param_count, flops, compression_ratio` — one row for `partB_teacher` (baseline) and one for `partC_student`, `compression_ratio = teacher_param_count / student_param_count`.

---

## 13. train_partD_robust.py [TO CREATE]

### CLI Interface
```
python train_partD_robust.py --backbone-checkpoint checkpoints/partA_{selected}_best.pt --loss triplet --epochs N --output-dir checkpoints/
```
`{selected}` **must** be the same checkpoint path used for `train_partB.py` in §7 — enforced by convention, not re-derived (Part A is not re-run for this stage).

### Augmentation Stack Contract

Applied to the `(1,28,28)` `[0,1]`-range tensors already produced by `data.py`'s `ToTensor()` — implemented as a post-hoc transform wrapping each training batch, not by editing `data.py`.

```python
ROBUST_TRAIN_TRANSFORMS = transforms.Compose([
    transforms.RandomRotation(degrees=15),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
    transforms.ColorJitter(brightness=0.4, contrast=0.4),
    transforms.RandomErasing(p=0.5, scale=(0.02, 0.2)),
    AddGaussianNoise(mean=0.0, std=0.1),
])
```
No `Normalize`/re-`ToTensor` step is added — `data.py` never normalizes by mean/std (only `ToTensor()`), so there is no `mean, std` to reuse; images stay in `[0,1]` throughout (each transform above operates on tensors already in that range, and `AddGaussianNoise` clamps back to `[0,1]`).

Define `AddGaussianNoise` in `src/transforms.py` [TO CREATE]:
```python
class AddGaussianNoise:
    """
    __init__(mean: float = 0.0, std: float = 0.1)
    __call__(tensor: torch.Tensor) -> torch.Tensor
        Adds N(mean, std^2) noise elementwise, then torch.clamp(result, 0.0, 1.0).
    """
    def __init__(self, mean: float = 0.0, std: float = 0.1) -> None: ...
    def __call__(self, tensor: torch.Tensor) -> torch.Tensor: ...
```

Otherwise identical training procedure to `train_partB.py`: same `RetrievalModel.from_checkpoint`, same loss/margin, same optimizer/epoch budget — the augmentation stack above is the **only** intended difference.

Saves `checkpoints/partD_robust_best.pt` (same dict shape as `partB_*_best.pt`).

---

## 14. eval_partD.py [TO CREATE]

### CLI Interface
```
python eval_partD.py --normal-checkpoint checkpoints/partB_triplet_best.pt --robust-checkpoint checkpoints/partD_robust_best.pt
```

### Corruption Transforms Contract

Define in `src/transforms.py`:

```python
def get_corruption_transform(corruption_type: str, severity: int = 1) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Returns a transform applied to a single (1,28,28) [0,1] tensor, corrupting query images only.

    corruption_type options (config.CORRUPTION_TYPES, the 4 required types):
      "gaussian_noise"  — AddGaussianNoise(std=0.1 * severity)
      "blur"            — transforms.GaussianBlur(kernel_size=2*severity+1, sigma=(0.1, 1.0*severity))
      "erasing"         — transforms.RandomErasing(p=1.0, scale=(0.05*severity, 0.1*severity))
      "rotation"        — transforms.RandomRotation(degrees=15*severity)

    severity: int = config.CORRUPTION_SEVERITY, 1 (mild) .. 3 (strong).
    Gallery embeddings are always built from uncorrupted images — this function is only ever
    applied to the query-side pass in eval_partD.py, never to the gallery pass.
    """
```

### Evaluation procedure
1. Load `normal-checkpoint` and `robust-checkpoint` via `RetrievalModel.from_checkpoint`.
2. For each model: build one **clean gallery** via `build_gallery(model, get_retrieval_eval_dataloader(), device)` (§8) — reused unchanged across all 5 settings for that model.
3. For `setting="clean"`: queries = the same clean embeddings as the gallery; `recall_at_k(..., exclude_self=True)` (leave-one-out, identical to `eval_partB.py`).
4. For each `setting` in `config.CORRUPTION_TYPES`: re-embed the eval pool's *images* (not the gallery embeddings) after applying `get_corruption_transform(setting, config.CORRUPTION_SEVERITY)` to each image, producing a separate `query_embeddings` tensor; rank against the untouched clean `gallery_embeddings` with `recall_at_k(..., exclude_self=False)`, using the shared original dataset index to skip a query matching itself in the gallery.
5. Compute `corrupted_avg`: mean Recall@1 and mean Recall@5 across the 4 corruption-type rows only (excludes `clean`).

### Output
Saves `results/partD_results.csv` with columns:
`model, setting, recall@1, recall@5`

`model ∈ {"normal","robust"}`; `setting ∈ {"clean", "gaussian_noise", "blur", "erasing", "rotation", "corrupted_avg"}` — 6 rows per model, 12 rows total. Each of the 4 corruption types is always its own row; they are never collapsed into a single mixed-corruption number (only the explicit `corrupted_avg` row aggregates them).

---

## 15. Results Directory — Final Expected Contents

```
results/
├── partA_results.csv
├── partB_results.csv
├── partC_pruning_results.csv
├── partC_distill_results.csv
├── partD_results.csv
└── figures/
    ├── retrieval_example.png       # or retrieval_{query_index}.png per invocation
    └── tsne_embeddings.png
```

---

## 16. Checkpoint Directory — Final Expected Contents

```
checkpoints/
├── partA_cnn_best.pt
├── partA_separable_cnn_best.pt
├── partB_triplet_best.pt          # or partB_contrastive_best.pt, depending on --loss
├── partC_pruned_0.2.pt
├── partC_pruned_0.4.pt
├── partC_pruned_0.6.pt
├── partC_student_best.pt
└── partD_robust_best.pt
```

---

## 17. Full Reproducible Run Order

```bash
# 0. Install dependencies
pip install -r requirements.txt

# 1. Part A — train both backbones
python train_partA.py --model cnn           --epochs 20 --seed 42
python train_partA.py --model separable_cnn --epochs 20 --seed 42

# 2. Part A — evaluate and select backbone
python eval_partA.py --checkpoint checkpoints/partA_cnn_best.pt --checkpoint checkpoints/partA_separable_cnn_best.pt
# -> select one based on results/partA_results.csv (see design_spec.md §4.4); call it $SELECTED in {cnn, separable_cnn}

# 3. Part B — train retrieval model, initialised from the selected Part A checkpoint
python train_partB.py --backbone-checkpoint checkpoints/partA_${SELECTED}_best.pt --loss triplet --epochs 20 --embedding-dim 64

# 4. Part B — evaluate retrieval + visualise
python eval_partB.py           --checkpoint checkpoints/partB_triplet_best.pt
python visualize_retrieval.py  --checkpoint checkpoints/partB_triplet_best.pt --query-index 0
python visualize_embeddings.py --checkpoint checkpoints/partB_triplet_best.pt

# 5. Part C — compress (both pruning and distillation, required)
python prune_partC.py   --checkpoint checkpoints/partB_triplet_best.pt --finetune-epochs 5
python distill_partC.py --teacher-checkpoint checkpoints/partB_triplet_best.pt --epochs 20

# 6. Part D — robust training, initialised from the SAME Part A checkpoint as step 3 + evaluation
python train_partD_robust.py --backbone-checkpoint checkpoints/partA_${SELECTED}_best.pt --loss triplet --epochs 20
python eval_partD.py --normal-checkpoint checkpoints/partB_triplet_best.pt \
                      --robust-checkpoint checkpoints/partD_robust_best.pt
```

---

## 18. Implementation Priority Order

1. `DepthwiseSeparableBlock` inside `src/models.py` (§3.2) — unblocks all of Part A, and (via the fixed macro-architecture) also `CompactSeparableCNN` for later.
2. `train_partA.py` + `eval_partA.py` (§5–6) — run Part A, select backbone.
3. `L2Norm` + `RetrievalModel` in `src/models.py` (§3.3–3.4) — unblocks Part B.
4. `src/losses.py` — `TripletLoss` (`"pretriplet"` mode is enough to start) (§4.1).
5. `src/samplers.py` — `BalancedBatchSampler` (§2.3), only needed once `"batch_hard"` mining is attempted; may be deferred.
6. `train_partB.py` + `eval_partB.py` (§7–8) — run Part B.
7. `visualize_retrieval.py` + `visualize_embeddings.py` (§9–10).
8. `prune_partC.py` + `distill_partC.py` (§11–12) — both required for Part C.
9. `src/transforms.py` — `AddGaussianNoise` + `get_corruption_transform` (§13–14).
10. `train_partD_robust.py` + `eval_partD.py` (§13–14) — Part D, initialised from the Part A checkpoint chosen in step 2, in parallel with (not dependent on) step 8.
