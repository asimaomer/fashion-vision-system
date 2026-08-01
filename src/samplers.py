"""
Class-balanced batch sampler for Part B metric-learning training, per
tech_spec.md section 2.3.

Layered on top of data.py without modifying it: construct
TripletFashionDataset/ContrastiveFashionDataset directly and pass
BalancedBatchSampler(dataset.targets, n_classes, n_samples) as the
`batch_sampler` argument to a plain DataLoader, bypassing
get_metric_dataloader's own DataLoader wrapping.
"""

import random
from collections import defaultdict
from typing import Iterator, Sequence

from torch.utils.data import Sampler

from config import SEED


class BalancedBatchSampler(Sampler[list[int]]):
    """
    Yields batches where each batch contains exactly n_classes classes and
    n_samples samples per class.

    Args:
        labels: Sequence[int] — labels for every index in the dataset;
                 pass dataset.targets from ContrastiveFashionDataset/TripletFashionDataset.
        n_classes: int — number of distinct classes per batch
        n_samples: int — number of samples per class per batch
        seed: int — for reproducible shuffling within each class's index pool

    __len__ -> int: number of batches per epoch (floor(len(labels) / (n_classes * n_samples)))
    __iter__ -> Iterator[list[int]]: yields index lists of length (n_classes * n_samples)
    """

    def __init__(self, labels: Sequence[int], n_classes: int, n_samples: int, seed: int = SEED) -> None:
        self.labels = list(labels)
        self.n_classes = n_classes
        self.n_samples = n_samples
        self.seed = seed

        self.indices_by_class: dict[int, list[int]] = defaultdict(list)
        for index, label in enumerate(self.labels):
            self.indices_by_class[int(label)].append(index)
        self.classes = sorted(self.indices_by_class)

        if n_classes > len(self.classes):
            raise ValueError(
                f"n_classes={n_classes} exceeds the number of distinct classes ({len(self.classes)})"
            )

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed)
        pools = {label: list(indices) for label, indices in self.indices_by_class.items()}
        for indices in pools.values():
            rng.shuffle(indices)
        cursors = {label: 0 for label in self.classes}

        def next_samples(label: int) -> list[int]:
            pool = pools[label]
            cursor = cursors[label]
            collected: list[int] = []
            while len(collected) < self.n_samples:
                if cursor >= len(pool):
                    rng.shuffle(pool)
                    cursor = 0
                take = min(self.n_samples - len(collected), len(pool) - cursor)
                collected.extend(pool[cursor : cursor + take])
                cursor += take
            cursors[label] = cursor
            return collected

        for _ in range(len(self)):
            chosen_classes = rng.sample(self.classes, self.n_classes)
            batch: list[int] = []
            for label in chosen_classes:
                batch.extend(next_samples(label))
            rng.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return len(self.labels) // (self.n_classes * self.n_samples)
