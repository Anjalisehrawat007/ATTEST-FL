"""Tests for Dirichlet non-IID partitioning and dataset loading."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from backend.fl.partition import (
    DATASET_STATS,
    dirichlet_partition,
    label_distribution,
    load_dataset,
)

N_CLASSES = 10
N_SAMPLES = 2_000


def synthetic_labels(
    n_samples: int = N_SAMPLES, n_classes: int = N_CLASSES
) -> npt.NDArray[np.int64]:
    """Balanced label vector, deterministic and independent of any download."""
    return np.repeat(np.arange(n_classes), n_samples // n_classes).astype(np.int64)


class TestPartitionIsATruePartition:
    @pytest.mark.parametrize("alpha", [0.05, 0.1, 0.5, 1.0, 100.0])
    def test_every_index_appears_exactly_once(self, alpha: float) -> None:
        labels = synthetic_labels()
        shards = dirichlet_partition(labels, n_clients=10, alpha=alpha, seed=0)
        combined = np.sort(np.concatenate(shards))
        assert np.array_equal(combined, np.arange(len(labels)))

    @pytest.mark.parametrize("alpha", [0.05, 0.5, 100.0])
    def test_no_index_is_shared_between_clients(self, alpha: float) -> None:
        labels = synthetic_labels()
        shards = dirichlet_partition(labels, n_clients=10, alpha=alpha, seed=3)
        assert len({int(i) for shard in shards for i in shard}) == len(labels)

    def test_sample_counts_sum_to_dataset_size(self) -> None:
        labels = synthetic_labels()
        shards = dirichlet_partition(labels, n_clients=7, alpha=0.3, seed=1)
        assert sum(shard.size for shard in shards) == len(labels)

    def test_returns_one_shard_per_client(self) -> None:
        labels = synthetic_labels()
        assert len(dirichlet_partition(labels, n_clients=13, alpha=0.5, seed=0)) == 13

    def test_shards_are_sorted(self) -> None:
        labels = synthetic_labels()
        for shard in dirichlet_partition(labels, n_clients=5, alpha=0.5, seed=0):
            assert np.array_equal(shard, np.sort(shard))


class TestPartitionEdgeCases:
    def test_zero_clients_rejected(self) -> None:
        with pytest.raises(ValueError, match="n_clients must be positive"):
            dirichlet_partition(synthetic_labels(), n_clients=0, alpha=0.5, seed=0)

    def test_negative_clients_rejected(self) -> None:
        with pytest.raises(ValueError, match="n_clients must be positive"):
            dirichlet_partition(synthetic_labels(), n_clients=-1, alpha=0.5, seed=0)

    def test_single_client_receives_everything(self) -> None:
        labels = synthetic_labels()
        shards = dirichlet_partition(labels, n_clients=1, alpha=0.5, seed=0)
        assert shards[0].size == len(labels)

    def test_zero_alpha_rejected(self) -> None:
        with pytest.raises(ValueError, match="alpha must be positive"):
            dirichlet_partition(synthetic_labels(), n_clients=5, alpha=0.0, seed=0)

    def test_negative_alpha_rejected(self) -> None:
        with pytest.raises(ValueError, match="alpha must be positive"):
            dirichlet_partition(synthetic_labels(), n_clients=5, alpha=-0.5, seed=0)

    def test_negative_seed_rejected(self) -> None:
        with pytest.raises(ValueError, match="seed must be non-negative"):
            dirichlet_partition(synthetic_labels(), n_clients=5, alpha=0.5, seed=-1)

    def test_two_dimensional_labels_rejected(self) -> None:
        with pytest.raises(ValueError, match="labels must be 1-D"):
            dirichlet_partition(
                synthetic_labels().reshape(-1, 1), n_clients=5, alpha=0.5, seed=0
            )

    def test_more_clients_than_samples_still_partitions_exactly(self) -> None:
        labels = np.arange(10, dtype=np.int64)
        shards = dirichlet_partition(labels, n_clients=50, alpha=0.5, seed=0)
        assert len(shards) == 50
        assert sum(s.size for s in shards) == 10

    def test_empty_shards_are_permitted_and_well_formed(self) -> None:
        # A client with no data is a real small-alpha outcome, not an error.
        labels = synthetic_labels()
        shards = dirichlet_partition(labels, n_clients=40, alpha=0.02, seed=7)
        empty = [s for s in shards if s.size == 0]
        assert all(s.dtype == np.int64 and s.ndim == 1 for s in empty)

    def test_single_class_dataset(self) -> None:
        labels = np.zeros(100, dtype=np.int64)
        shards = dirichlet_partition(labels, n_clients=4, alpha=1.0, seed=0)
        assert sum(s.size for s in shards) == 100


class TestPartitionReproducibility:
    def test_same_seed_gives_identical_partition(self) -> None:
        labels = synthetic_labels()
        first = dirichlet_partition(labels, n_clients=10, alpha=0.3, seed=42)
        second = dirichlet_partition(labels, n_clients=10, alpha=0.3, seed=42)
        assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))

    def test_different_seed_gives_different_partition(self) -> None:
        labels = synthetic_labels()
        first = dirichlet_partition(labels, n_clients=10, alpha=0.3, seed=1)
        second = dirichlet_partition(labels, n_clients=10, alpha=0.3, seed=2)
        assert not all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))


class TestAlphaControlsHeterogeneity:
    def _max_class_share(self, alpha: float, seed: int) -> float:
        """Largest fraction any single class occupies within a client's shard."""
        labels = synthetic_labels(n_samples=10_000)
        shards = dirichlet_partition(labels, n_clients=10, alpha=alpha, seed=seed)
        shares = []
        for shard in shards:
            if shard.size == 0:
                continue
            counts = label_distribution(labels, shard, N_CLASSES)
            shares.append(counts.max() / counts.sum())
        return float(np.mean(shares))

    def test_small_alpha_is_more_concentrated_than_large_alpha(self) -> None:
        concentrated = self._max_class_share(alpha=0.05, seed=0)
        uniform = self._max_class_share(alpha=100.0, seed=0)
        assert concentrated > uniform

    def test_large_alpha_approaches_uniform_class_shares(self) -> None:
        # Ten balanced classes: a uniform shard has ~0.1 in each.
        assert self._max_class_share(alpha=100.0, seed=0) < 0.2

    def test_small_alpha_produces_dominated_shards(self) -> None:
        assert self._max_class_share(alpha=0.05, seed=0) > 0.5

    def test_large_alpha_gives_roughly_balanced_shard_sizes(self) -> None:
        labels = synthetic_labels(n_samples=10_000)
        sizes = np.array(
            [s.size for s in dirichlet_partition(labels, 10, alpha=100.0, seed=0)]
        )
        assert sizes.std() / sizes.mean() < 0.15


class TestLabelDistribution:
    def test_counts_match_a_hand_checked_case(self) -> None:
        labels = np.array([0, 1, 1, 2, 2, 2], dtype=np.int64)
        indices = np.array([0, 1, 2, 3], dtype=np.int64)
        assert np.array_equal(
            label_distribution(labels, indices, 3), np.array([1, 2, 1])
        )

    def test_empty_shard_gives_all_zeros(self) -> None:
        labels = synthetic_labels()
        counts = label_distribution(labels, np.empty(0, dtype=np.int64), N_CLASSES)
        assert counts.sum() == 0
        assert counts.shape == (N_CLASSES,)

    def test_counts_sum_to_shard_size(self) -> None:
        labels = synthetic_labels()
        shard = dirichlet_partition(labels, 5, alpha=0.5, seed=0)[0]
        assert label_distribution(labels, shard, N_CLASSES).sum() == shard.size


class TestLoadDataset:
    def test_unknown_dataset_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown dataset"):
            load_dataset("cifar10", root=__import__("pathlib").Path("data"))

    def test_supported_datasets_have_normalisation_constants(self) -> None:
        assert set(DATASET_STATS) == {"mnist", "fashion_mnist"}
        assert all(std > 0 for _, std in DATASET_STATS.values())
