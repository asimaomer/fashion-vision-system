"""
Tests for BalancedBatchSampler.

Scope (per tech_spec.md section 2.3): only BalancedBatchSampler is exercised
here, against synthetic label lists (no dependency on data.py or a real
dataset download).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from collections import Counter

import pytest

from samplers import BalancedBatchSampler


def _make_labels(n_classes: int, n_per_class: int) -> list[int]:
    return [label for label in range(n_classes) for _ in range(n_per_class)]


class TestBatchLength:
    @pytest.mark.parametrize("n_classes, n_samples", [(8, 8), (4, 4), (10, 6)])
    def test_every_batch_has_n_classes_times_n_samples_indices(self, n_classes, n_samples):
        labels = _make_labels(n_classes=10, n_per_class=200)
        sampler = BalancedBatchSampler(labels, n_classes=n_classes, n_samples=n_samples)

        for batch in sampler:
            assert len(batch) == n_classes * n_samples

    def test_len_matches_number_of_yielded_batches(self):
        labels = _make_labels(n_classes=10, n_per_class=200)
        sampler = BalancedBatchSampler(labels, n_classes=8, n_samples=8)

        batches = list(sampler)

        assert len(batches) == len(sampler)


class TestPerClassBalance:
    @pytest.mark.parametrize("n_classes, n_samples", [(8, 8), (4, 4), (10, 6)])
    def test_every_class_in_a_batch_appears_exactly_n_samples_times(self, n_classes, n_samples):
        labels = _make_labels(n_classes=10, n_per_class=200)
        sampler = BalancedBatchSampler(labels, n_classes=n_classes, n_samples=n_samples)

        for batch in sampler:
            batch_labels = [labels[i] for i in batch]
            counts = Counter(batch_labels)

            assert len(counts) == n_classes
            assert all(count == n_samples for count in counts.values())


class TestIndexValidity:
    def test_all_returned_indices_are_within_dataset_range(self):
        n_classes, n_per_class = 10, 200
        labels = _make_labels(n_classes=n_classes, n_per_class=n_per_class)
        dataset_size = len(labels)
        sampler = BalancedBatchSampler(labels, n_classes=8, n_samples=8)

        for batch in sampler:
            for index in batch:
                assert isinstance(index, int)
                assert 0 <= index < dataset_size

    def test_indices_correspond_to_labels_that_were_actually_sampled(self):
        # every yielded index must be a valid position into the original
        # labels sequence, not an out-of-band or class-id value
        labels = _make_labels(n_classes=10, n_per_class=50)
        sampler = BalancedBatchSampler(labels, n_classes=5, n_samples=5)

        batch = next(iter(sampler))

        assert all(0 <= index < len(labels) for index in batch)
        # and every sampled index's label must be one of the dataset's real classes
        assert all(labels[index] in range(10) for index in batch)


class TestReIterable:
    def test_sampler_can_be_iterated_more_than_once(self):
        labels = _make_labels(n_classes=10, n_per_class=200)
        sampler = BalancedBatchSampler(labels, n_classes=8, n_samples=8)

        first_pass = list(sampler)
        second_pass = list(sampler)

        assert len(first_pass) == len(sampler)
        assert len(second_pass) == len(sampler)

    def test_second_pass_batches_are_still_balanced(self):
        n_classes, n_samples = 8, 8
        labels = _make_labels(n_classes=10, n_per_class=200)
        sampler = BalancedBatchSampler(labels, n_classes=n_classes, n_samples=n_samples)

        list(iter(sampler))  # exhaust a first pass

        for batch in iter(sampler):  # second, independent pass
            batch_labels = [labels[i] for i in batch]
            counts = Counter(batch_labels)

            assert len(batch) == n_classes * n_samples
            assert all(count == n_samples for count in counts.values())

    def test_using_sampler_directly_in_a_for_loop_twice(self):
        labels = _make_labels(n_classes=10, n_per_class=200)
        sampler = BalancedBatchSampler(labels, n_classes=8, n_samples=8)

        count_first = sum(1 for _ in sampler)
        count_second = sum(1 for _ in sampler)

        assert count_first == count_second == len(sampler)
