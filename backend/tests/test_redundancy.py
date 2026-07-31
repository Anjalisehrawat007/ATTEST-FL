"""Tests for the redundancy discount."""

from __future__ import annotations

import numpy as np
import pytest

from backend.scoring.redundancy import DEFAULT_GAMMA, redundancy_discount


def similarity(rows: list[list[float]]) -> np.ndarray:
    """Build a similarity matrix from literal rows."""
    return np.array(rows, dtype=np.float64)


class TestRedundancyDiscount:
    def test_mutually_orthogonal_clients_get_no_discount(self) -> None:
        sim = similarity([[1.0, 0.0], [0.0, 1.0]])
        assert np.allclose(redundancy_discount(sim), 1.0)

    def test_identical_pair_is_discounted_to_one_half(self) -> None:
        # rho = 1 / (1 + 1^gamma) = 0.5 for a single identical peer.
        sim = similarity([[1.0, 1.0], [1.0, 1.0]])
        assert np.allclose(redundancy_discount(sim), 0.5)

    def test_discount_approaches_one_over_n_when_all_identical(self) -> None:
        n = 5
        sim = np.ones((n, n))
        assert np.allclose(redundancy_discount(sim), 1.0 / n)

    def test_discount_is_bounded(self) -> None:
        rng = np.random.default_rng(0)
        raw = rng.uniform(-1, 1, size=(8, 8))
        sim = (raw + raw.T) / 2
        np.fill_diagonal(sim, 1.0)
        rho = redundancy_discount(sim)
        assert np.all(rho > 0.0)
        assert np.all(rho <= 1.0)

    def test_self_similarity_is_excluded(self) -> None:
        # A lone client is similar only to itself; the sum runs over j != i.
        assert redundancy_discount(similarity([[1.0]])) == pytest.approx(1.0)

    def test_negative_similarity_is_clamped_not_rewarded(self) -> None:
        # A negative cosine is not redundancy; clamping keeps rho at 1.0
        # rather than letting it exceed 1 or produce a complex number.
        sim = similarity([[1.0, -1.0], [-1.0, 1.0]])
        assert np.allclose(redundancy_discount(sim), 1.0)

    def test_fractional_gamma_on_negative_similarity_stays_real(self) -> None:
        sim = similarity([[1.0, -0.5], [-0.5, 1.0]])
        rho = redundancy_discount(sim, gamma=0.5)
        assert np.isfinite(rho).all()

    def test_larger_gamma_suppresses_moderate_similarity(self) -> None:
        sim = similarity([[1.0, 0.4], [0.4, 1.0]])
        assert redundancy_discount(sim, gamma=4.0)[0] > redundancy_discount(
            sim, gamma=1.0
        )[0]

    def test_gamma_barely_changes_near_duplicates(self) -> None:
        sim = similarity([[1.0, 0.99], [0.99, 1.0]])
        low = redundancy_discount(sim, gamma=1.0)[0]
        high = redundancy_discount(sim, gamma=4.0)[0]
        assert abs(low - high) < 0.02

    def test_gamma_zero_counts_every_peer_equally(self) -> None:
        # x^0 == 1 for every clamped similarity, so rho = 1/(1+(n-1)).
        sim = similarity([[1.0, 0.1, 0.9], [0.1, 1.0, 0.2], [0.9, 0.2, 1.0]])
        assert np.allclose(redundancy_discount(sim, gamma=0.0), 1.0 / 3.0)

    def test_default_gamma_is_two(self) -> None:
        assert DEFAULT_GAMMA == 2.0

    def test_zero_clients_gives_empty_result(self) -> None:
        assert redundancy_discount(np.empty((0, 0))).size == 0

    def test_result_is_finite_for_zero_similarity_rows(self) -> None:
        # The zero-shard client's row is all zeros by construction.
        sim = similarity([[1.0, 0.0, 0.0], [0.0, 1.0, 0.8], [0.0, 0.8, 1.0]])
        assert np.isfinite(redundancy_discount(sim)).all()

    def test_negative_gamma_rejected(self) -> None:
        with pytest.raises(ValueError, match="gamma must be non-negative"):
            redundancy_discount(np.ones((2, 2)), gamma=-1.0)

    def test_non_square_input_rejected(self) -> None:
        with pytest.raises(ValueError, match="square"):
            redundancy_discount(np.ones((2, 3)))
