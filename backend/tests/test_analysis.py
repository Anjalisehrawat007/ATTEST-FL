"""Tests for the RQ1/N1 statistical protocol."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from scipy.stats import spearmanr

from experiments.analysis.r1_correlation import (
    analyse_alpha,
    fisher_z_mean,
    partial_spearman,
    value_weighting_factor,
    vwel_ratio_curve,
)


class TestFisherZMean:
    def test_single_value_round_trips(self) -> None:
        assert fisher_z_mean(np.array([0.5])) == pytest.approx(0.5)

    def test_symmetric_values_average_to_zero(self) -> None:
        assert fisher_z_mean(np.array([0.5, -0.5])) == pytest.approx(0.0)

    def test_ignores_nan_entries(self) -> None:
        assert fisher_z_mean(np.array([0.5, np.nan])) == pytest.approx(0.5)

    def test_all_nan_gives_nan(self) -> None:
        assert np.isnan(fisher_z_mean(np.array([np.nan, np.nan])))

    def test_empty_input_gives_nan(self) -> None:
        assert np.isnan(fisher_z_mean(np.empty(0)))

    def test_extreme_correlations_stay_finite(self) -> None:
        # arctanh(1) is infinite; clipping must keep the mean usable.
        assert np.isfinite(fisher_z_mean(np.array([1.0, 0.5])))

    def test_exceeds_arithmetic_mean_for_positive_correlations(self) -> None:
        values = np.array([0.2, 0.9])
        assert fisher_z_mean(values) > values.mean()


class TestPartialSpearman:
    def test_shrinks_a_confounded_association(self) -> None:
        # Risk R3: both variables are largely driven by shard size. The raw
        # correlation is strong; controlling for the confound must shrink it
        # substantially.
        rng = np.random.default_rng(0)
        control = rng.normal(size=60)
        x = control + 0.15 * rng.normal(size=60)
        y = control + 0.15 * rng.normal(size=60)
        raw = float(spearmanr(x, y).statistic)
        partial = partial_spearman(x, y, control)
        assert raw > 0.8
        assert abs(partial) < 0.4

    def test_perfect_collinearity_gives_nan(self) -> None:
        # When x and y are both exact functions of the control there is no
        # residual variation left to correlate: the partial correlation is
        # 0/0, genuinely undefined rather than zero.
        control = np.arange(10, dtype=np.float64)
        assert np.isnan(partial_spearman(control * 2.0, control * 3.0, control))

    def test_preserves_association_independent_of_the_control(self) -> None:
        rng = np.random.default_rng(0)
        control = rng.normal(size=30)
        x = rng.normal(size=30)
        y = x.copy()
        assert partial_spearman(x, y, control) > 0.9

    def test_too_few_points_gives_nan(self) -> None:
        pair = np.array([1.0, 2.0])
        assert np.isnan(partial_spearman(pair, pair, pair))

    def test_constant_input_gives_nan(self) -> None:
        constant = np.ones(10)
        varied = np.arange(10, dtype=np.float64)
        assert np.isnan(partial_spearman(constant, varied, varied))


class TestValueWeightingFactor:
    def test_uniform_flagging_is_value_neutral(self) -> None:
        utilities = np.array([1.0, 2.0, 3.0, 4.0])
        flags = np.array([0.5, 0.5, 0.5, 0.5])
        assert value_weighting_factor(utilities, flags) == pytest.approx(1.0)

    def test_exceeds_one_when_valuable_clients_are_flagged(self) -> None:
        utilities = np.array([1.0, 2.0, 3.0, 4.0])
        flags = np.array([0.0, 0.0, 0.5, 1.0])
        assert value_weighting_factor(utilities, flags) > 1.0

    def test_falls_below_one_when_low_value_clients_are_flagged(self) -> None:
        utilities = np.array([1.0, 2.0, 3.0, 4.0])
        flags = np.array([1.0, 0.5, 0.0, 0.0])
        assert value_weighting_factor(utilities, flags) < 1.0

    def test_no_flags_gives_nan(self) -> None:
        # A detector that never fires has no false positives to weight.
        assert np.isnan(
            value_weighting_factor(np.array([1.0, 2.0]), np.zeros(2))
        )

    def test_zero_mean_utility_gives_nan(self) -> None:
        assert np.isnan(
            value_weighting_factor(np.array([-1.0, 1.0]), np.array([0.5, 0.5]))
        )

    def test_is_scale_free_in_utility(self) -> None:
        utilities = np.array([1.0, 2.0, 3.0])
        flags = np.array([0.1, 0.2, 0.7])
        assert value_weighting_factor(utilities, flags) == pytest.approx(
            value_weighting_factor(utilities * 10.0, flags)
        )


class TestVwelRatioCurve:
    def test_scales_linearly_with_the_ratio(self) -> None:
        utilities = np.array([1.0, 2.0])
        flags = np.array([0.5, 0.5])
        ratios = np.array([1.0, 2.0, 4.0])
        curve = vwel_ratio_curve(utilities, flags, ratios)
        assert curve[1] == pytest.approx(2 * curve[0])
        assert curve[2] == pytest.approx(4 * curve[0])

    def test_zero_exposure_gives_zero_curve(self) -> None:
        curve = vwel_ratio_curve(np.array([1.0, 2.0]), np.zeros(2), np.array([1.0, 5.0]))
        assert np.allclose(curve, 0.0)


class TestAnalyseAlpha:
    def _perfect_association(
        self, n_seeds: int = 5, n_clients: int = 10
    ) -> tuple[
        list[npt.NDArray[np.float64]],
        list[npt.NDArray[np.float64]],
        list[npt.NDArray[np.float64]],
        list[int],
    ]:
        """Runs in which utility and flag rate are perfectly rank-aligned."""
        utilities = [np.arange(n_clients, dtype=np.float64) for _ in range(n_seeds)]
        flags = [np.arange(n_clients, dtype=np.float64) / n_clients] * n_seeds
        sizes = [np.full(n_clients, 100.0) for _ in range(n_seeds)]
        return utilities, flags, sizes, list(range(n_seeds))

    def test_detects_a_perfect_positive_association(self) -> None:
        u, p, n, seeds = self._perfect_association()
        result = analyse_alpha(0.5, "test", u, p, n, seeds, n_permutations=200)
        assert result.rho_fisher > 0.99
        assert result.p_permutation < 0.05

    def test_reports_one_correlation_per_seed(self) -> None:
        u, p, n, seeds = self._perfect_association(n_seeds=5)
        result = analyse_alpha(0.5, "test", u, p, n, seeds, n_permutations=50)
        assert len(result.per_run) == 5

    def test_pools_all_client_observations(self) -> None:
        u, p, n, seeds = self._perfect_association(n_seeds=5, n_clients=10)
        result = analyse_alpha(0.5, "test", u, p, n, seeds, n_permutations=50)
        assert result.n_observations == 50

    def test_random_association_is_not_significant(self) -> None:
        rng = np.random.default_rng(0)
        u = [rng.normal(size=10) for _ in range(5)]
        p = [rng.uniform(size=10) for _ in range(5)]
        n = [np.full(10, 100.0) for _ in range(5)]
        result = analyse_alpha(
            0.5, "test", u, p, n, list(range(5)), n_permutations=500
        )
        assert result.p_permutation > 0.05

    def test_permutation_p_value_is_strictly_positive(self) -> None:
        # The add-one correction forbids reporting p = 0 from a finite sample.
        u, p, n, seeds = self._perfect_association()
        result = analyse_alpha(0.5, "test", u, p, n, seeds, n_permutations=100)
        assert result.p_permutation > 0.0

    def test_permutation_p_value_is_reproducible(self) -> None:
        u, p, n, seeds = self._perfect_association()
        first = analyse_alpha(
            0.5, "t", u, p, n, seeds, n_permutations=200, permutation_seed=7
        )
        second = analyse_alpha(
            0.5, "t", u, p, n, seeds, n_permutations=200, permutation_seed=7
        )
        assert first.p_permutation == second.p_permutation

    def test_constant_flag_rates_give_nan_not_a_crash(self) -> None:
        # A detector that flags nobody gives every client p_i = 0.
        u = [np.arange(10, dtype=np.float64) for _ in range(5)]
        p = [np.zeros(10) for _ in range(5)]
        n = [np.full(10, 100.0) for _ in range(5)]
        result = analyse_alpha(0.5, "t", u, p, n, list(range(5)), n_permutations=50)
        assert np.isnan(result.rho_fisher)
        assert np.isnan(result.p_permutation)

    def test_reports_per_seed_dispersion(self) -> None:
        u, p, n, seeds = self._perfect_association()
        result = analyse_alpha(0.5, "t", u, p, n, seeds, n_permutations=50)
        assert result.rho_std == pytest.approx(0.0, abs=1e-9)

    def test_mismatched_input_lengths_rejected(self) -> None:
        with pytest.raises(ValueError, match="differ in length"):
            analyse_alpha(
                0.5,
                "t",
                [np.zeros(3)],
                [np.zeros(3), np.zeros(3)],
                [np.zeros(3)],
                [0],
            )
