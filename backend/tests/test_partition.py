"""Tests for Dirichlet non-IID partitioning and dataset loading."""

from __future__ import annotations

import itertools

import numpy as np
import numpy.typing as npt
import pytest
from scipy.stats import spearmanr

from backend.fl.partition import (
    DATASET_STATS,
    dirichlet_partition,
    label_distribution,
    load_dataset,
    size_balanced_dirichlet_partition,
)

N_CLASSES = 10
N_SAMPLES = 2_000


def spearman_index_trend(values: npt.NDArray[np.float64]) -> float:
    """Correlation between a value and its position, for order-bias checks."""
    return float(spearmanr(np.arange(values.size), values).statistic)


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


class TestSizeBalancedPartitionIsExactlyEqual:
    """The property the whole Phase 2B redesign exists to obtain."""

    @pytest.mark.parametrize("alpha", [0.05, 0.1, 0.5, 1.0, 100.0])
    def test_every_shard_has_identical_size(self, alpha: float) -> None:
        labels = synthetic_labels(n_samples=5_000)
        shards = size_balanced_dirichlet_partition(labels, 10, alpha, seed=0)
        assert len({int(s.size) for s in shards}) == 1

    def test_shard_size_is_the_floor_quota(self) -> None:
        labels = synthetic_labels(n_samples=5_000)
        shards = size_balanced_dirichlet_partition(labels, 7, 0.5, seed=0)
        assert all(s.size == 5_000 // 7 for s in shards)

    def test_shard_size_has_zero_variance(self) -> None:
        # rho(n_i, anything) is undefined by construction, which is stronger
        # than merely controlling for the confound.
        labels = synthetic_labels(n_samples=5_000)
        sizes = np.array(
            [s.size for s in size_balanced_dirichlet_partition(labels, 10, 0.05, 0)]
        )
        assert sizes.std() == 0.0

    def test_no_index_is_reused_across_clients(self) -> None:
        labels = synthetic_labels(n_samples=5_000)
        shards = size_balanced_dirichlet_partition(labels, 10, 0.1, seed=3)
        combined = np.concatenate(shards)
        assert combined.size == len(set(combined.tolist()))

    def test_assigned_indices_are_valid_and_sorted(self) -> None:
        labels = synthetic_labels(n_samples=5_000)
        for shard in size_balanced_dirichlet_partition(labels, 10, 0.5, seed=0):
            assert np.array_equal(shard, np.sort(shard))
            assert shard.min() >= 0
            assert shard.max() < len(labels)

    def test_leftover_from_integer_division_is_bounded(self) -> None:
        # Exact equality costs at most n_clients - 1 unassigned samples.
        labels = synthetic_labels(n_samples=5_003)
        shards = size_balanced_dirichlet_partition(labels, 10, 0.5, seed=0)
        assert len(labels) - sum(s.size for s in shards) < 10


class TestSizeBalancedSkewStillVaries:
    """Equalising size must not flatten specialisation."""

    def _mean_top_share(self, alpha: float, n_seeds: int = 5) -> float:
        """Mean label concentration, averaged over seeds.

        Averaged deliberately: skew-versus-alpha is a distributional property,
        not a per-seed guarantee. Adjacent alpha values sit within sampling
        noise of one another at a single seed.
        """
        labels = synthetic_labels(n_samples=10_000)
        shares = []
        for seed in range(n_seeds):
            for shard in size_balanced_dirichlet_partition(labels, 10, alpha, seed):
                counts = label_distribution(labels, shard, N_CLASSES)
                shares.append(counts.max() / counts.sum())
        return float(np.mean(shares))

    def test_small_alpha_is_more_specialised_than_large_alpha(self) -> None:
        assert self._mean_top_share(0.05) > self._mean_top_share(100.0)

    def test_large_alpha_approaches_uniform(self) -> None:
        assert self._mean_top_share(100.0) < 0.2

    def test_small_alpha_produces_dominated_shards(self) -> None:
        assert self._mean_top_share(0.05) > 0.4

    def test_skew_is_monotone_across_the_sweep(self) -> None:
        shares = [self._mean_top_share(a) for a in (0.05, 0.1, 0.3, 0.5, 1.0, 100.0)]
        assert all(a >= b for a, b in itertools.pairwise(shares))


class TestSizeBalancedDecouplesSizeFromSpecialisation:
    def test_specialisation_cannot_correlate_with_size(self) -> None:
        # With zero size variance the correlation is undefined; assert the
        # premise directly rather than computing a degenerate statistic.
        labels = synthetic_labels(n_samples=10_000)
        shards = size_balanced_dirichlet_partition(labels, 10, 0.05, seed=0)
        sizes = {int(s.size) for s in shards}
        shares = [
            label_distribution(labels, s, N_CLASSES).max() / s.size for s in shards
        ]
        assert len(sizes) == 1
        assert max(shares) > min(shares)


class TestSizeBalancedFeasibility:
    def test_respects_class_supply(self) -> None:
        labels = synthetic_labels(n_samples=5_000)
        shards = size_balanced_dirichlet_partition(labels, 10, 0.01, seed=0)
        used = np.zeros(N_CLASSES, dtype=np.int64)
        for shard in shards:
            used += label_distribution(labels, shard, N_CLASSES)
        available = np.bincount(labels, minlength=N_CLASSES)
        assert np.all(used <= available)

    def test_extreme_skew_request_is_repaired_not_failed(self) -> None:
        # At tiny alpha many clients draw near-identical one-hot targets that
        # class supply cannot satisfy; the repair must smooth, not crash.
        labels = synthetic_labels(n_samples=5_000)
        shards = size_balanced_dirichlet_partition(labels, 10, 0.001, seed=0)
        assert all(s.size == 500 for s in shards)

    def test_single_class_dataset_still_balances(self) -> None:
        labels = np.zeros(1_000, dtype=np.int64)
        shards = size_balanced_dirichlet_partition(labels, 4, 0.5, seed=0)
        assert all(s.size == 250 for s in shards)

    def test_more_classes_than_clients(self) -> None:
        labels = synthetic_labels(n_samples=1_000, n_classes=10)
        assert all(
            s.size == 333 for s in size_balanced_dirichlet_partition(labels, 3, 0.5, 0)
        )


class TestSizeBalancedDeterminism:
    def test_same_seed_gives_identical_shards(self) -> None:
        labels = synthetic_labels()
        first = size_balanced_dirichlet_partition(labels, 10, 0.3, seed=42)
        second = size_balanced_dirichlet_partition(labels, 10, 0.3, seed=42)
        assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))

    def test_different_seeds_give_different_shards(self) -> None:
        labels = synthetic_labels()
        first = size_balanced_dirichlet_partition(labels, 10, 0.3, seed=1)
        second = size_balanced_dirichlet_partition(labels, 10, 0.3, seed=2)
        assert not all(
            np.array_equal(a, b) for a, b in zip(first, second, strict=True)
        )

    def test_no_client_id_is_systematically_favoured(self) -> None:
        # The repair step orders clients by a seeded permutation, so mean
        # specialisation must not trend with client index.
        labels = synthetic_labels(n_samples=10_000)
        by_client = np.zeros(10)
        for seed in range(12):
            shards = size_balanced_dirichlet_partition(labels, 10, 0.1, seed)
            for i, shard in enumerate(shards):
                counts = label_distribution(labels, shard, N_CLASSES)
                by_client[i] += counts.max() / counts.sum()
        by_client /= 12
        assert abs(spearman_index_trend(by_client)) < 0.6


class TestSizeBalancedValidation:
    @pytest.mark.parametrize("n_clients", [0, -1])
    def test_non_positive_clients_rejected(self, n_clients: int) -> None:
        with pytest.raises(ValueError, match="n_clients must be positive"):
            size_balanced_dirichlet_partition(
                synthetic_labels(), n_clients, 0.5, seed=0
            )

    @pytest.mark.parametrize("alpha", [0.0, -0.5])
    def test_non_positive_alpha_rejected(self, alpha: float) -> None:
        with pytest.raises(ValueError, match="alpha must be positive"):
            size_balanced_dirichlet_partition(synthetic_labels(), 5, alpha, seed=0)

    def test_negative_seed_rejected(self) -> None:
        with pytest.raises(ValueError, match="seed must be non-negative"):
            size_balanced_dirichlet_partition(synthetic_labels(), 5, 0.5, seed=-1)

    def test_two_dimensional_labels_rejected(self) -> None:
        with pytest.raises(ValueError, match="labels must be 1-D"):
            size_balanced_dirichlet_partition(
                synthetic_labels().reshape(-1, 1), 5, 0.5, seed=0
            )

    def test_more_clients_than_samples_rejected(self) -> None:
        with pytest.raises(ValueError, match="sample each"):
            size_balanced_dirichlet_partition(
                np.arange(5, dtype=np.int64), 10, 0.5, seed=0
            )

    def test_single_client_takes_the_whole_pool(self) -> None:
        labels = synthetic_labels(n_samples=1_000)
        assert size_balanced_dirichlet_partition(labels, 1, 0.5, seed=0)[0].size == 1000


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
