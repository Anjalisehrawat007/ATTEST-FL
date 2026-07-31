"""Tests for similarity, random projection, and clustering."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from backend.scoring.cluster import (
    agglomerative_clusters,
    cosine_similarity_matrix,
    projection_error,
    random_projection,
    random_projection_matrix,
)


def updates_from(rows: list[list[float]]) -> torch.Tensor:
    """Build a small update matrix from literal rows."""
    return torch.tensor(rows, dtype=torch.float32)


class TestCosineSimilarityMatrix:
    def test_identical_updates_have_similarity_one(self) -> None:
        sim = cosine_similarity_matrix(updates_from([[1.0, 2.0], [1.0, 2.0]]))
        assert sim[0, 1] == pytest.approx(1.0)

    def test_orthogonal_updates_have_similarity_zero(self) -> None:
        sim = cosine_similarity_matrix(updates_from([[1.0, 0.0], [0.0, 1.0]]))
        assert sim[0, 1] == pytest.approx(0.0)

    def test_antipodal_updates_have_similarity_minus_one(self) -> None:
        sim = cosine_similarity_matrix(updates_from([[1.0, 0.0], [-1.0, 0.0]]))
        assert sim[0, 1] == pytest.approx(-1.0)

    def test_scale_invariance(self) -> None:
        sim = cosine_similarity_matrix(updates_from([[1.0, 1.0], [5.0, 5.0]]))
        assert sim[0, 1] == pytest.approx(1.0)

    def test_zero_norm_update_gives_zero_similarity_not_nan(self) -> None:
        # A client with an empty Dirichlet shard produces Delta_i = 0.
        # This must not become NaN and propagate into rho_i.
        sim = cosine_similarity_matrix(updates_from([[0.0, 0.0], [1.0, 1.0]]))
        assert np.isfinite(sim).all()
        assert sim[0, 1] == pytest.approx(0.0)

    def test_all_zero_updates_are_finite(self) -> None:
        sim = cosine_similarity_matrix(updates_from([[0.0, 0.0], [0.0, 0.0]]))
        assert np.isfinite(sim).all()

    def test_diagonal_is_one(self) -> None:
        sim = cosine_similarity_matrix(torch.randn(5, 12))
        assert np.allclose(np.diag(sim), 1.0)

    def test_matrix_is_symmetric(self) -> None:
        sim = cosine_similarity_matrix(torch.randn(6, 9))
        assert np.allclose(sim, sim.T)

    def test_values_stay_within_bounds(self) -> None:
        sim = cosine_similarity_matrix(torch.randn(8, 40))
        assert sim.min() >= -1.0
        assert sim.max() <= 1.0

    def test_single_client(self) -> None:
        assert cosine_similarity_matrix(updates_from([[1.0, 2.0]])).shape == (1, 1)

    def test_one_dimensional_input_rejected(self) -> None:
        with pytest.raises(ValueError, match="2-D"):
            cosine_similarity_matrix(torch.zeros(5))


class TestRandomProjection:
    def test_matrix_has_requested_shape(self) -> None:
        assert random_projection_matrix(100, 16, seed=0).shape == (100, 16)

    def test_matrix_is_deterministic_for_a_seed(self) -> None:
        first = random_projection_matrix(50, 8, seed=3)
        second = random_projection_matrix(50, 8, seed=3)
        assert np.array_equal(first, second)

    def test_different_seeds_give_different_matrices(self) -> None:
        first = random_projection_matrix(50, 8, seed=1)
        second = random_projection_matrix(50, 8, seed=2)
        assert not np.array_equal(first, second)

    def test_projection_reduces_dimension(self) -> None:
        matrix = random_projection_matrix(64, 8, seed=0)
        assert random_projection(torch.randn(5, 64), matrix).shape == (5, 8)

    def test_projection_approximately_preserves_cosine(self) -> None:
        torch.manual_seed(0)
        updates = torch.randn(10, 4096)
        exact = cosine_similarity_matrix(updates)
        matrix = random_projection_matrix(4096, 256, seed=0)
        approx = cosine_similarity_matrix(random_projection(updates, matrix))
        max_error, _ = projection_error(exact, approx)
        assert max_error < 0.2

    def test_dimension_mismatch_rejected(self) -> None:
        with pytest.raises(ValueError, match="dimension mismatch"):
            random_projection(torch.randn(3, 10), random_projection_matrix(20, 4, 0))

    @pytest.mark.parametrize(
        ("features", "components", "seed"), [(0, 4, 0), (10, 0, 0), (10, 4, -1)]
    )
    def test_invalid_arguments_rejected(
        self, features: int, components: int, seed: int
    ) -> None:
        with pytest.raises(ValueError):
            random_projection_matrix(features, components, seed)


class TestProjectionError:
    def test_identical_matrices_have_zero_error(self) -> None:
        sim = cosine_similarity_matrix(torch.randn(5, 20))
        assert projection_error(sim, sim) == (0.0, 0.0)

    def test_single_element_matrix_has_no_off_diagonal(self) -> None:
        one = np.ones((1, 1))
        assert projection_error(one, one) == (0.0, 0.0)

    def test_shape_mismatch_rejected(self) -> None:
        with pytest.raises(ValueError, match="shape mismatch"):
            projection_error(np.ones((2, 2)), np.ones((3, 3)))


class TestAgglomerativeClusters:
    def test_distinct_updates_stay_singletons(self) -> None:
        sim = cosine_similarity_matrix(
            updates_from([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
        )
        assert len(set(agglomerative_clusters(sim, tau=0.1).tolist())) == 3

    def test_exact_duplicates_merge(self) -> None:
        # The synthetic duplicate check required by decision A7.
        sim = cosine_similarity_matrix(
            updates_from([[1.0, 2.0], [1.0, 2.0], [0.0, -1.0]])
        )
        labels = agglomerative_clusters(sim, tau=0.1)
        assert labels[0] == labels[1]
        assert labels[2] != labels[0]

    def test_scaled_duplicates_merge(self) -> None:
        # Rescaling an update is a free-riding strategy; cosine sees through it.
        sim = cosine_similarity_matrix(updates_from([[1.0, 2.0], [10.0, 20.0]]))
        labels = agglomerative_clusters(sim, tau=0.1)
        assert labels[0] == labels[1]

    def test_large_tau_collapses_everything_into_one_cluster(self) -> None:
        sim = cosine_similarity_matrix(torch.randn(6, 30))
        assert len(set(agglomerative_clusters(sim, tau=3.0).tolist())) == 1

    def test_zero_tau_keeps_everything_separate(self) -> None:
        sim = cosine_similarity_matrix(
            updates_from([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        )
        assert len(set(agglomerative_clusters(sim, tau=0.0).tolist())) == 3

    def test_labels_are_zero_based_and_contiguous(self) -> None:
        sim = cosine_similarity_matrix(torch.randn(5, 20))
        labels = agglomerative_clusters(sim, tau=0.5)
        assert set(labels.tolist()) == set(range(len(set(labels.tolist()))))

    def test_single_client_forms_one_cluster(self) -> None:
        assert agglomerative_clusters(np.ones((1, 1)), tau=0.1).tolist() == [0]

    def test_zero_clients_gives_empty_labels(self) -> None:
        assert agglomerative_clusters(np.empty((0, 0)), tau=0.1).size == 0

    def test_is_deterministic(self) -> None:
        sim = cosine_similarity_matrix(torch.randn(7, 30))
        first = agglomerative_clusters(sim, tau=0.4)
        second = agglomerative_clusters(sim, tau=0.4)
        assert np.array_equal(first, second)

    def test_negative_tau_rejected(self) -> None:
        with pytest.raises(ValueError, match="tau must be non-negative"):
            agglomerative_clusters(np.ones((2, 2)), tau=-0.1)

    def test_non_square_input_rejected(self) -> None:
        with pytest.raises(ValueError, match="square"):
            agglomerative_clusters(np.ones((2, 3)), tau=0.1)
